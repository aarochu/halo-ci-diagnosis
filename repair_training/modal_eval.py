"""Plumbing eval on Modal: the base model served by vLLM, played through Halo's own episode loop on the CI diagnosis
cases, with agent commands in Modal sandboxes. Everything training runs except the gradient step and weight sync.

One command, one ephemeral Modal app (the GPU server stops when the command ends):

    modal secret create rollout-api-key VLLM_API_KEY=<long random string>    # once
    modal secret create huggingface-secret HF_TOKEN=<token>                  # once (model download)
    modal run -m repair_training.modal_eval --dataset-path ci_exports/all/diagnosis_cases.jsonl \\
        --ci-dataset-root PATH/TO/ci-dataset-pipeline --num-examples 5

What happens:
1. Locally: stage the code, rows, CI bundle and a Halo config exactly as hf_launch.py does (same validation), then
   upload the stage to the Modal Volume `halo-eval` at /stages/<run-id> (refuses an existing run id).
2. On Modal: the vLLM server (modal_rollout_server.serve, 1x H100, HTTP-only, API-keyed) and a CPU function in Halo's
   trainer image. The CPU function waits for the server, refuses it if it answers without a key, runs the same
   preflight check training runs, then `python -m repair_training.eval_entry` (Halo's eval_env with our
   environments registered) under `--training_config`, so the environment is built from the training config.
3. Results and full trajectories land in the Volume at /results/<run-id>/ (`modal volume get halo-eval results/<id>`).

Evaluating a trained checkpoint (weights in a private HF bucket; copied into the Modal Volume `halo-runs`, never
through the local disk):

    ROLLOUT_MODEL=/mnt/halo/eval-models/diag-v5-checkpoint-100 modal run -m repair_training.modal_eval \\
        --checkpoint hf://buckets/<user>/halo-runs/checkpoints/diag-v5/checkpoint-100 ... --num-samples 4

The judge grader's key (OPENROUTER_API_KEY, else OPENAI_API_KEY) is read from the local environment and attached to
this run only as an ephemeral secret: nothing is stored in the Modal account.

The default grader is the STAND-IN (repair_training.standin_grader): it passes every submission whose citations are
valid and opened, so success means "ran end to end with evidence-backed output", not a correct diagnosis. Pass
--backend/--package for the teammate's grader when it exists.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

from repair_training.modal_rollout_server import API_KEY_SECRET, MODEL, app as server_app, serve
from repair_training.runconfig import halo_image_for_gpu

STANDIN = "repair_training.standin_grader:build"
OPENROUTER_BASE = "https://openrouter.ai/api"  # eval_command appends /v1
EVAL_MODELS = "/mnt/halo/eval-models"  # checkpoints copied for serving, in the server's `halo-runs` volume
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
VOLUME_ROOT = "/vol"
EVAL_TIMEOUT_S = 3 * 3600

# Each concurrent eval needs its own app name: the server's URL label is derived from it, and two apps with one
# label steal it from each other (one run would then grade another run's model).
app = modal.App(os.environ.get("EVAL_APP_NAME") or "repair-eval")
app.include(server_app)
volume = modal.Volume.from_name("halo-eval", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(halo_image_for_gpu("H100"))  # hopper-1.3.0: Halo, its scripts/ at /workspace
    .entrypoint([])  # drop the NGC banner entrypoint (Halo's Modal guide)
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'modal==1.7.0'")
    .env({"HF_HOME": "/tmp/hf"})
    .add_local_python_source("repair_training")
)


model_volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
fetch_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==2.5.0")


@app.function(image=fetch_image, volumes={"/mnt/halo": model_volume}, timeout=3600, cpu=4, memory=8192,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def fetch_checkpoint(source: str, dest: str, fill_from: str = "") -> str:
    """Copy a training checkpoint from an HF bucket to `dest` and make it servable: training state is skipped; weights
    left under a temporary name by an interrupted final upload (Halo writes .tmpXXXX, then renames) become
    model.safetensors once their header accounts for every byte; missing tokenizer files come from `fill_from` (a
    sibling checkpoint: GRPO never trains the tokenizer)."""
    import json as _json
    import struct
    import subprocess as sp

    out = Path(dest)
    # weights: one model.safetensors, or shards listed in model.safetensors.index.json (multi-GPU FSDP saves)
    has_weights = lambda: (out / "model.safetensors").is_file() or (out / "model.safetensors.index.json").is_file()  # noqa: E731
    if has_weights() and all((out / f).is_file() for f in TOKENIZER_FILES):
        return f"{dest}: already present"
    out.mkdir(parents=True, exist_ok=True)
    if source.startswith("hf://") and not source.startswith("hf://buckets/"):  # a Hub model repo, e.g. a released model
        sp.run(["hf", "download", source.removeprefix("hf://"), "--local-dir", dest], check=True)
        model_volume.commit()
        return f"{dest}: downloaded {source}"
    skip = ["*.pt", "*.bin", "trainer_state.json", "README.md"]
    sync = ["hf", "buckets", "sync", source, dest] + [a for p in skip for a in ("--exclude", p)]
    sp.run(sync + ["--exclude", ".tmp*"], check=True)
    if not has_weights():
        sp.run(["hf", "buckets", "sync", source, dest, "--include", ".tmp*"], check=True)
        temps = sorted(out.glob(".tmp*"), key=lambda p: p.stat().st_size)
        if not temps:
            raise RuntimeError(f"{source}: no model.safetensors and no temporary weights file")
        temps[-1].rename(out / "model.safetensors")
    for t in out.glob(".tmp*"):
        t.unlink()
    index = out / "model.safetensors.index.json"
    shards = sorted(set(_json.loads(index.read_text())["weight_map"].values())) if index.is_file() else ["model.safetensors"]
    for shard in shards:
        weights = out / shard
        with weights.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = _json.loads(f.read(n))
        end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        if 8 + n + end != weights.stat().st_size:
            raise RuntimeError(f"{weights}: header expects {8 + n + end} bytes, file has {weights.stat().st_size}")
    for name in TOKENIZER_FILES:
        if not (out / name).is_file():
            if not fill_from:
                raise RuntimeError(f"{source} lacks {name}; pass --tokenizer-from a sibling checkpoint")
            sp.run(["hf", "buckets", "cp", f"{fill_from.rstrip('/')}/{name}", str(out / name)], check=True)
    model_volume.commit()
    return f"{dest}: {len(header) - ('__metadata__' in header)} tensors, {weights.stat().st_size} bytes"


def eval_command(run_id: str, base_url: str, model: str, num_examples: int, max_workers: int,
                 config: dict, num_samples: int = 1) -> list[str]:
    run_dir, results = f"/inputs/runs/{run_id}", f"{VOLUME_ROOT}/results/{run_id}"
    return [
        sys.executable, "-m", "repair_training.eval_entry",
        "--training_config", f"{run_dir}/config.yaml",
        "--dataset", config["dataset"][0], "--prompt_field", config["prompt_field"], "--id_field", "case_id",
        "--context_fields", *config["context_fields"],
        "--base_url", f"{base_url.rstrip('/')}/v1", "--model", model,
        "--num_examples", str(num_examples), "--num_samples", str(num_samples), "--max_workers", str(max_workers),
        "--output_path", f"{results}/results.json", "--save_trajectories", f"{results}/trajectories.jsonl",
    ]


@app.function(image=image, volumes={VOLUME_ROOT: volume}, timeout=EVAL_TIMEOUT_S, cpu=4, memory=16384,
              secrets=[modal.Secret.from_name(API_KEY_SECRET), modal.Secret.from_name("huggingface-secret")])
def evaluate(run_id: str, server_url: str, model: str, num_examples: int, max_workers: int, wait_s: int,
             num_samples: int = 1, external: bool = False) -> str:
    from repair_training.hf_launch import wait_for_server
    from repair_training.rollout_server import auth_headers, check_server, refuses_anonymous

    volume.reload()
    stage = Path(VOLUME_ROOT, "stages", run_id)
    if not stage.is_dir():
        raise RuntimeError(f"no staged run at {stage}")
    os.symlink(stage, "/inputs")  # the config's paths are /inputs/..., as in an HF Jobs run
    config = json.loads(Path("/inputs/runs", run_id, "config.yaml").read_text(encoding="utf-8"))
    if not external:  # our own vLLM server: wait for it and refuse an open or wrong endpoint
        wait_for_server(server_url, wait_s)
        if not refuses_anonymous(server_url):
            raise RuntimeError("the rollout server answered /v1/models without a key: refusing an open endpoint")
        report = check_server(server_url, model, auth_headers())
        print(json.dumps(report, indent=2))
        if not report["ok"]:
            raise RuntimeError(f"rollout server failed preflight: {report['problems']}")
    elif not os.environ.get("EXTERNAL_API_KEY"):
        raise RuntimeError("external model eval needs EXTERNAL_API_KEY (attached by the local entrypoint)")

    results = Path(VOLUME_ROOT, "results", run_id)
    results.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "PYTHONPATH": ":".join(["/inputs/code", "/inputs/pkgs", "/workspace"]),
           "HALO_SANDBOX_BACKEND": "modal", "HALO_SANDBOX_REPL": "1"}
    if external:  # Halo's eval client sends VLLM_API_KEY first: point it at the provider's key for this run only
        env["VLLM_API_KEY"] = env["EXTERNAL_API_KEY"]
    proc = subprocess.run(eval_command(run_id, server_url, model, num_examples, max_workers, config, num_samples),
                          cwd="/workspace", env=env, capture_output=True, text=True)
    log = proc.stdout + proc.stderr
    (results / "eval.log").write_text(log, encoding="utf-8")
    volume.commit()
    tail = "\n".join(log.splitlines()[-80:])
    if proc.returncode:
        raise RuntimeError(f"eval exited {proc.returncode}; full log at results/{run_id}/eval.log\n{tail}")
    return tail


@app.local_entrypoint()
def main(dataset_path: str, ci_dataset_root: str, run_id: str = "diag-eval", backend: str = STANDIN,
         package: str = "", num_examples: int = 5, max_workers: int = 4, wait_s: int = 1800,
         num_samples: int = 1, checkpoint: str = "", tokenizer_from: str = "", max_turns: int = 20,
         rollout_max_tokens: int = 8192, max_observation_chars: int = 16384, temperature: float = 0.7,
         external_model: str = "", external_url: str = OPENROUTER_BASE) -> None:
    from repair_training.hf_launch import build_stage

    if external_model and checkpoint:
        raise SystemExit("--external-model and --checkpoint are exclusive: an external model is not served here")
    model = external_model or MODEL
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp, run_id)
        try:
            _, n_cases, _ = build_stage(
                stage, run_id=run_id, reward_mode="repair", task="ci_diagnosis", dataset_path=dataset_path,
                ci_dataset_root=ci_dataset_root, heldout_manifest="", no_heldout_check=True, backend=backend,
                packages=[package] if package else [], sandbox_backend="modal", base_model=model, trainer_gpus=1,
                max_steps=2, save_steps=2, max_turns=max_turns, rollout_max_tokens=rollout_max_tokens,
                max_observation_chars=max_observation_chars, rollout_temperature=temperature,
                manifest_extra={"platform": "modal-eval", "model": model, "checkpoint": checkpoint,
                                "external_url": external_url if external_model else "",
                                "num_samples": num_samples}, allow_standin=True)
        except ValueError as exc:
            raise SystemExit(f"refusing to prepare: {exc}")
        with volume.batch_upload() as batch:  # refuses to overwrite an existing run id
            batch.put_directory(str(stage), f"/stages/{run_id}")
    if checkpoint:  # serve a trained checkpoint: ROLLOUT_MODEL names where it lands, so the server loads it
        if not MODEL.startswith(EVAL_MODELS + "/"):
            raise SystemExit(f"--checkpoint needs ROLLOUT_MODEL={EVAL_MODELS}/<name> in the environment (got {MODEL})")
        # the bucket is private: use the local HF_TOKEN (attached to this call only), since the account's stored
        # huggingface-secret may hold a read-only token that cannot list buckets
        fetch = fetch_checkpoint
        if os.environ.get("HF_TOKEN"):
            fetch = fetch_checkpoint.with_options(secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})])
        print(fetch.remote(checkpoint, MODEL, tokenizer_from))
    elif MODEL.startswith(EVAL_MODELS + "/"):
        raise SystemExit(f"ROLLOUT_MODEL={MODEL} is a copied checkpoint: pass --checkpoint with its bucket path")
    # Keys attached to this run only (never stored in the Modal account): the judge's, and an external model's.
    keys = {k: os.environ[k] for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY") if os.environ.get(k)}
    if backend != STANDIN and not keys:
        raise SystemExit(f"grader {backend} needs OPENROUTER_API_KEY or OPENAI_API_KEY in the local environment")
    if external_model:
        key = os.environ.get("EXTERNAL_API_KEY") or (os.environ.get("OPENROUTER_API_KEY")
                                                     if external_url == OPENROUTER_BASE else "")
        if not key:
            raise SystemExit("--external-model needs EXTERNAL_API_KEY (or OPENROUTER_API_KEY for OpenRouter)")
        keys["EXTERNAL_API_KEY"] = key
        if os.environ.get("EXTERNAL_API_STYLE"):  # eval_entry: trim the request for a provider's own API
            keys["EXTERNAL_API_STYLE"] = os.environ["EXTERNAL_API_STYLE"]
    run_eval = evaluate
    if keys:
        run_eval = evaluate.with_options(secrets=[modal.Secret.from_name(API_KEY_SECRET),
                                                  modal.Secret.from_name("huggingface-secret"),
                                                  modal.Secret.from_dict(keys)])
    # an external model needs no GPU here: the serve function is never called, so it never starts
    url = external_url if external_model else serve.get_web_url()
    grader = "STAND-IN (citations only; root cause not judged)" if backend == STANDIN else backend
    print(f"# eval {run_id}: {min(num_examples, n_cases) if num_examples else n_cases} of {n_cases} cases, "
          f"model {model}, endpoint {url}, grader {grader}")
    print(run_eval.remote(run_id, url, model, num_examples, max_workers, wait_s, num_samples, bool(external_model)))
    print(f"# results: modal volume get halo-eval results/{run_id} ./eval-{run_id}")
