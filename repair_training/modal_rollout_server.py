"""HTTP-only vLLM server on Modal, in Halo's own server image. For eval-env runs (modal_eval.py) and smoke checks.

NOT a training rollout server: weight sync cannot cross Modal containers (Halo's NCCL group is IPv4-only, and the
server image cannot share a container with the trainer image). Training uses hf_launch.py or host_launch.py. Because
nothing syncs weights here, the server runs without the weight-transfer engine and without dev-mode routes.

Auth: vLLM's own API key. The endpoint URL is public, and every /v1 route requires `Authorization: Bearer <key>`;
that is what Halo's eval client sends from $VLLM_API_KEY. Create the key once (any long random string):

    modal secret create rollout-api-key VLLM_API_KEY=<long random string>

    modal serve -m repair_training.modal_rollout_server          # temporary URL while the command runs
    VLLM_API_KEY=... python -m repair_training.rollout_server --url <printed URL> --model <model>

Settings (environment variables read at import time, on the machine running `modal`):
    ROLLOUT_MODEL=Qwen/Qwen3-4B-Instruct-2507   ROLLOUT_GPU=H100   ROLLOUT_TP=1   ROLLOUT_TOOL_PARSER=hermes
Billing: a GPU runs while the server is up. `modal serve` stops it with Ctrl-C; `modal app stop` stops a deploy.
"""

from __future__ import annotations

import os
import subprocess

import modal

from repair_training.rollout_server import DEFAULT_PORT, VLLM_IMAGE, ServerSpec, server_env, vllm_serve_args

MODEL = os.environ.get("ROLLOUT_MODEL") or "Qwen/Qwen3-4B-Instruct-2507"  # empty counts as unset
GPU = os.environ.get("ROLLOUT_GPU", "H100")
API_KEY_SECRET = "rollout-api-key"  # Modal Secret holding VLLM_API_KEY
SPEC = ServerSpec(
    model=MODEL,
    tensor_parallel=int(os.environ.get("ROLLOUT_TP", "1")),
    tool_parser=os.environ.get("ROLLOUT_TOOL_PARSER", "hermes"),
    weight_sync=False,
)

app = modal.App("repair-rollout-server")
image = (
    # The vLLM image ships /usr/bin/python3 (3.12, with Modal's deps such as typing_extensions) but no bare `python`,
    # which Modal needs to find. Point `python` at that interpreter. (add_python would add a separate interpreter that
    # cannot see the image's packages: Modal's runtime then fails at startup.)
    modal.Image.from_registry(VLLM_IMAGE, setup_dockerfile_commands=["RUN ln -sf /usr/bin/python3 /usr/bin/python"])
    .entrypoint([])  # the image's ENTRYPOINT is `vllm serve`; we start it ourselves
    # Modal's runtime needs its client's dependencies (grpclib, ...) in the image's Python; the trainer image gets the
    # same install in modal_eval.py. pip keeps vLLM's already-satisfying versions.
    .run_commands("pip install 'modal==1.7.0'")
    # ROLLOUT_MODEL travels into the container so its SPEC (read at import) serves the same model as the local one
    .env({**server_env(SPEC), "HF_HOME": "/mnt/halo/hf", "ROLLOUT_MODEL": MODEL})
    .add_local_python_source("repair_training")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)  # shared HF cache with training


@app.function(
    image=image,
    gpu=f"{GPU}:{SPEC.tensor_parallel}" if SPEC.tensor_parallel > 1 else GPU,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name(API_KEY_SECRET)],
    timeout=24 * 3600,
    scaledown_window=10 * 60,
)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=DEFAULT_PORT, startup_timeout=20 * 60)
def serve() -> None:
    if not os.environ.get("VLLM_API_KEY"):  # never serve an open endpoint
        raise RuntimeError(f"VLLM_API_KEY is empty: set it in the Modal secret {API_KEY_SECRET!r}")
    # vLLM reads the key from VLLM_API_KEY in its environment; it is not put on the command line.
    subprocess.Popen(["vllm", "serve", *vllm_serve_args(SPEC)])


@app.local_entrypoint()
def show() -> None:
    """`modal run -m repair_training.modal_rollout_server` prints the serve line and starts no GPU (Modal may still
    build the image)."""
    print("vllm serve " + " ".join(vllm_serve_args(SPEC)))
    print(f"image={VLLM_IMAGE} gpu={GPU} weight_sync=False (HTTP-only, API-key auth from secret {API_KEY_SECRET!r})")
