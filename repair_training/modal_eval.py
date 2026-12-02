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
VOLUME_ROOT = "/vol"
EVAL_TIMEOUT_S = 3 * 3600

app = modal.App("repair-eval")
app.include(server_app)
volume = modal.Volume.from_name("halo-eval", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(halo_image_for_gpu("H100"))  # hopper-1.3.0: Halo, its scripts/ at /workspace
    .entrypoint([])  # drop the NGC banner entrypoint (Halo's Modal guide)
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'modal==1.7.0'")
    .env({"HF_HOME": "/tmp/hf"})
    .add_local_python_source("repair_training")
)


def eval_command(run_id: str, base_url: str, model: str, num_examples: int, max_workers: int,
                 config: dict) -> list[str]:
    run_dir, results = f"/inputs/runs/{run_id}", f"{VOLUME_ROOT}/results/{run_id}"
    return [
        sys.executable, "-m", "repair_training.eval_entry",
        "--training_config", f"{run_dir}/config.yaml",
        "--dataset", config["dataset"][0], "--prompt_field", config["prompt_field"], "--id_field", "case_id",
        "--context_fields", *config["context_fields"],
        "--base_url", f"{base_url.rstrip('/')}/v1", "--model", model,
        "--num_examples", str(num_examples), "--max_workers", str(max_workers),
        "--output_path", f"{results}/results.json", "--save_trajectories", f"{results}/trajectories.jsonl",
    ]


@app.function(image=image, volumes={VOLUME_ROOT: volume}, timeout=EVAL_TIMEOUT_S, cpu=4, memory=16384,
              secrets=[modal.Secret.from_name(API_KEY_SECRET), modal.Secret.from_name("huggingface-secret")])
def evaluate(run_id: str, server_url: str, model: str, num_examples: int, max_workers: int, wait_s: int) -> str:
    from repair_training.hf_launch import wait_for_server
    from repair_training.rollout_server import auth_headers, check_server, refuses_anonymous

    volume.reload()
    stage = Path(VOLUME_ROOT, "stages", run_id)
    if not stage.is_dir():
        raise RuntimeError(f"no staged run at {stage}")
    os.symlink(stage, "/inputs")  # the config's paths are /inputs/..., as in an HF Jobs run
    config = json.loads(Path("/inputs/runs", run_id, "config.yaml").read_text(encoding="utf-8"))
    wait_for_server(server_url, wait_s)
    if not refuses_anonymous(server_url):
        raise RuntimeError("the rollout server answered /v1/models without a key: refusing to use an open endpoint")
    report = check_server(server_url, model, auth_headers())
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise RuntimeError(f"rollout server failed preflight: {report['problems']}")

    results = Path(VOLUME_ROOT, "results", run_id)
    results.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "PYTHONPATH": ":".join(["/inputs/code", "/inputs/pkgs", "/workspace"]),
           "HALO_SANDBOX_BACKEND": "modal", "HALO_SANDBOX_REPL": "1"}
    proc = subprocess.run(eval_command(run_id, server_url, model, num_examples, max_workers, config),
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
         package: str = "", num_examples: int = 5, max_workers: int = 4, wait_s: int = 1800) -> None:
    from repair_training.hf_launch import build_stage

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp, run_id)
        try:
            _, n_cases, _ = build_stage(
                stage, run_id=run_id, reward_mode="repair", task="ci_diagnosis", dataset_path=dataset_path,
                ci_dataset_root=ci_dataset_root, heldout_manifest="", no_heldout_check=True, backend=backend,
                packages=[package] if package else [], sandbox_backend="modal", base_model=MODEL, trainer_gpus=1,
                max_steps=2, save_steps=2, manifest_extra={"platform": "modal-eval"}, allow_standin=True)
        except ValueError as exc:
            raise SystemExit(f"refusing to prepare: {exc}")
        with volume.batch_upload() as batch:  # refuses to overwrite an existing run id
            batch.put_directory(str(stage), f"/stages/{run_id}")
    url = serve.get_web_url()
    grader = "STAND-IN (citations only; root cause not judged)" if backend == STANDIN else backend
    print(f"# eval {run_id}: {min(num_examples, n_cases) if num_examples else n_cases} of {n_cases} cases, "
          f"model {MODEL}, server {url}, grader {grader}")
    print(evaluate.remote(run_id, url, MODEL, num_examples, max_workers, wait_s))
    print(f"# results: modal volume get halo-eval results/{run_id} ./eval-{run_id}")
