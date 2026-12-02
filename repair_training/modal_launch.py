"""Modal launcher for ONE training run (repair-only or cost-aware). Run it twice, with different --run-id values.

    modal run -m repair_training.modal_launch --run-id repair-v1 --reward-mode repair --dry-run
    modal run -m repair_training.modal_launch --run-id repair-v1 --reward-mode repair  \\
        --backend your_pkg.backend:build_backend --rollout-server-url http://<server>:8000

Nothing here deploys or starts a run until you drop --dry-run. GPU settings are environment variables read when
this file is imported, kept apart from the rollout execution backend (``--sandbox-backend``):
    HALO_MODAL_GPU=H100:4          trainer GPUs (B200 / H200 / H100, optionally :N). Picks the pinned Halo image.
    HALO_MODAL_TIMEOUT_HOURS=4
    HALO_GRADER_SECRET=<name>      optional Modal Secret holding the grader's credentials (attached to the trainer)
    HALO_EXTRA_SOURCES=pkg1,pkg2   local python packages to ship (the teammate's backend module)

LIMITATION (why this launcher cannot complete an RL run by itself): environmental GRPO pushes weights to the vLLM
rollout server over an NCCL group that the server joins by dialing the trainer over IPv4 (group port + NCCL bootstrap
ports). The server must run Halo's halo:vllm-0.32.0-1.3.0 image, which is ABI-incompatible with the trainer image, so they
cannot share one Modal container; and Modal's container-to-container network (i6pn) is IPv6, which Halo's weight sync
refuses. Use repair_training/host_launch.py (one GPU host, two containers, host networking) for training. For HTTP-only
use of a served model (eval-env, smoke checks) see repair_training/modal_rollout_server.py.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path

import modal

from repair_training.reward import MODES, RewardConfig
from repair_training.runconfig import (
    DEFAULT_BASE_MODEL,
    RunConfig,
    halo_image_for_gpu,
    prepare_run,
    render_config,
)

GPU = os.environ.get("HALO_MODAL_GPU", "H100:4")
TIMEOUT_HOURS = int(os.environ.get("HALO_MODAL_TIMEOUT_HOURS", "4"))
GRADER_SECRET = os.environ.get("HALO_GRADER_SECRET", "")
EXTRA_SOURCES = [s for s in os.environ.get("HALO_EXTRA_SOURCES", "").split(",") if s]

app = modal.App("repair-training")

image = (
    modal.Image.from_registry(halo_image_for_gpu(GPU))
    .entrypoint([])
    # Cookbook: keep Halo's required versions on legacy Image Builder workspaces; install the whitehalo SDK.
    # `modal` is for Halo's `modal` sandbox backend (rollout execution), unrelated to the GPU running training.
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' modal")
    .env(
        {
            "PYTHONPATH": "/workspace:/root",  # /root is where add_local_python_source places our packages
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_python_source("repair_training", *EXTRA_SOURCES)  # must stay last
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)  # persistent checkpoints
secrets = [modal.Secret.from_name("huggingface-secret")]
if GRADER_SECRET:
    secrets.append(modal.Secret.from_name(GRADER_SECRET))


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=TIMEOUT_HOURS * 3600)
def train(run_json: str) -> int:
    data = json.loads(run_json)
    data["reward"] = RewardConfig(**data["reward"])
    run = RunConfig(**data)

    for directory in (Path("/mnt/halo/hf/datasets"), Path("/mnt/halo/tmp")):
        directory.mkdir(parents=True, exist_ok=True)
    try:
        config_path = prepare_run(run)  # validates data/held-out split, refuses overwrites, writes manifest
    except ValueError as exc:
        raise SystemExit(f"refusing to start: {exc}")

    try:
        # The wrapper pattern from Halo's custom.md: a custom environment is launched through torchrun, not
        # `halo launch`, so that it can be registered first. GPU count comes from the run, NOT from the module
        # global: HALO_MODAL_GPU is only set on the machine that ran `modal run`, not inside the container.
        rc = subprocess.run(
            ["torchrun", f"--nproc_per_node={run.trainer_gpus}", "-m", "repair_training.train_entry",
             str(config_path)],
            cwd="/workspace",
        ).returncode
    finally:
        volume.commit()  # cookbook: always commit before returning, or checkpoints are not persisted
    return rc


@app.local_entrypoint()
def main(
    run_id: str,
    reward_mode: str,
    base_model: str = DEFAULT_BASE_MODEL,
    dataset_path: str = RunConfig.dataset_path,
    backend: str = "",
    sandbox_backend: str = RunConfig.sandbox_backend,
    rollout_server_url: str = RunConfig.rollout_server_url,
    max_steps: int = RunConfig.max_steps,
    max_efficiency_bonus: float = RewardConfig.max_efficiency_bonus,
    cost_budget: float = RewardConfig.cost_budget,
    publish_hub_model_id: str = "",
    heldout_manifest: str = "",
    no_heldout_check: bool = False,
    save_steps: int = RunConfig.save_steps,
    resume: bool = False,
    task: str = "repair",
    ci_dataset_root: str = "",
    dry_run: bool = False,
) -> None:
    if reward_mode not in MODES:
        raise SystemExit(f"--reward-mode must be one of {MODES}")
    run = RunConfig(
        task=task,
        ci_dataset_root=ci_dataset_root,
        run_id=run_id,
        reward_mode=reward_mode,
        base_model=base_model,
        dataset_path=dataset_path,
        backend=backend,
        sandbox_backend=sandbox_backend,
        rollout_server_url=rollout_server_url,
        gpu=GPU,
        max_steps=max_steps,
        publish_hub_model_id=publish_hub_model_id,
        heldout_manifest=heldout_manifest,
        no_heldout_check=no_heldout_check,
        save_steps=save_steps,
        resume=resume,
        reward=RewardConfig(mode=reward_mode, max_efficiency_bonus=max_efficiency_bonus, cost_budget=cost_budget),
    )
    print(render_config(run), end="")
    if dry_run:
        print(f"[dry run] image={halo_image_for_gpu(GPU)} gpu={GPU} output_dir={run.output_dir}; nothing launched")
        return
    if not backend:
        raise SystemExit("--backend is required for a real run (the teammate's TrainingBackend factory)")
    rc = train.remote(json.dumps(asdict(run)))
    if rc != 0:
        raise SystemExit(rc)
