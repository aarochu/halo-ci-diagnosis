"""Hugging Face Jobs launcher: the vLLM rollout server and the GRPO trainer as two sibling GPU jobs in one network group.

Halo's documented route for RL on HF Jobs (human-docs/huggingface-jobs.md, "Online GRPO with Network Groups"): the
server job runs halo:vllm-0.32.0-1.3.0 under a network alias, the trainer job runs halo:hopper-1.3.0 in the same group
and reaches it at http://${HF_NETWORK_GROUP_PREFIX}vllm:8000. Weight sync is an NCCL group the trainer binds (port
51216) and the server dials back over IPv4; the group is private to the two jobs. Agent commands run in Modal sandboxes
(Halo's `modal` backend) by default, so the trainer job needs Modal credentials as HF secrets.

This script launches nothing. It builds a local stage directory, uploaded read-only to /inputs by `hf jobs run -v`:

    <stage>/code/repair_training/       snapshot of this package (PYTHONPATH)
    <stage>/pkgs/<name>/                the grader backend package(s) (PYTHONPATH)
    <stage>/data/<dataset>, <heldout>   the training rows and the held-out manifest
    <stage>/ci-dataset/                 the CI bundle (ci_diagnosis only)
    <stage>/runs/<run-id>/config.yaml   Halo config with container paths, plus manifest.json
    <stage>/submit.sh                   the two `hf jobs run` commands (bash), also printed

Checkpoints, the HF cache and a copy of config + manifest go to a private HF Storage Bucket mounted at /outputs.
Before torchrun, the trainer job runs `python -m repair_training.hf_launch preflight`: it refuses to overwrite a run
(or checks a resume matches), waits for the server, and checks it against Halo's preflight contract.

    python -m repair_training.hf_launch --run-id diag-v1 --reward-mode repair --task ci_diagnosis \\
        --bucket <user>/halo-runs --dataset-path ci_exports/all/diagnosis_cases.jsonl \\
        --ci-dataset-root PATH/TO/ci-dataset-pipeline --backend grader_pkg.backend:build --package PATH/TO/grader_pkg \\
        --heldout-manifest PATH/TO/heldout_ids.json --secret OPENAI_API_KEY --max-steps 2 --save-steps 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from .reward import MODES, RewardConfig
from .rollout_server import DEFAULT_PORT, VLLM_IMAGE, ServerSpec, check_server, server_env, vllm_serve_args
from .runconfig import (
    DEFAULT_BASE_MODEL, TASK_DIAGNOSIS, TASKS, RunConfig, _sha256, build_manifest, check_inputs, halo_image_for_gpu,
    render_config, resume_mismatch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUTS, OUTPUTS = "/inputs", "/outputs"
SERVER_ALIAS = "vllm"
SERVER_URL = f"http://${{HF_NETWORK_GROUP_PREFIX}}{SERVER_ALIAS}:{DEFAULT_PORT}"  # expanded by bash in the job
# HF Jobs flavors Halo validates on the hopper image (huggingface-jobs.md). The run config uses sdpa attention, so it
# also runs on A100s (the image's flash-attn is sm_90 only); rtx-pro-6000 is still left out as unvalidated.
FLAVORS = {"h200": 1, "h200x2": 2, "h200x4": 4, "h200x8": 8}
SANDBOX_ENV = {  # what whitehalo's planner sets per hosted rollout backend
    "modal": {"HALO_SANDBOX_BACKEND": "modal", "HALO_SANDBOX_REPL": "1"},
    "baseten": {"HALO_SANDBOX_BACKEND": "baseten"},
}
SANDBOX_SECRETS = {"modal": ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"), "baseten": ("BASETEN_API_KEY",)}
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def stage_inputs(stage: Path, dataset_path: str, heldout_manifest: str, ci_dataset_root: str,
                 packages: list[str]) -> dict[str, str]:
    """Copy everything the trainer reads into ``stage``; returns {name: path inside the container}."""
    if stage.exists() and any(stage.iterdir()):
        raise ValueError(f"stage directory {stage} is not empty: pick a new --stage or remove it")
    (stage / "data").mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "repair_training", stage / "code" / "repair_training", ignore=_IGNORE)
    paths = {}
    dataset = Path(dataset_path)
    shutil.copy2(dataset, stage / "data" / dataset.name)
    paths["dataset"] = f"{INPUTS}/data/{dataset.name}"
    if heldout_manifest:
        heldout = Path(heldout_manifest)
        if heldout.name == dataset.name:
            raise ValueError("dataset and held-out manifest share a file name")
        shutil.copy2(heldout, stage / "data" / heldout.name)
        paths["heldout"] = f"{INPUTS}/data/{heldout.name}"
    if ci_dataset_root:
        shutil.copytree(ci_dataset_root, stage / "ci-dataset", ignore=_IGNORE)
        paths["ci"] = f"{INPUTS}/ci-dataset"
    for package in packages:
        src = Path(package)
        if not src.is_dir():
            raise ValueError(f"--package {package} is not a directory")
        if src.name == "repair_training" or (stage / "pkgs" / src.name).exists():
            raise ValueError(f"--package {src.name} clashes with another staged package")
        shutil.copytree(src, stage / "pkgs" / src.name, ignore=_IGNORE)
    return paths


def _local(stage: Path, container_path: str) -> str:
    return str(stage / Path(container_path).relative_to(INPUTS)) if container_path else ""


def build_stage(stage: Path, *, run_id: str, reward_mode: str, task: str, dataset_path: str, ci_dataset_root: str,
                heldout_manifest: str, no_heldout_check: bool, backend: str, packages: list[str],
                sandbox_backend: str, base_model: str, trainer_gpus: int, max_steps: int, save_steps: int,
                num_generations: int = RunConfig.num_generations, max_turns: int = RunConfig.max_turns,
                rollout_max_tokens: int = RunConfig.rollout_max_tokens,
                max_observation_chars: int = RunConfig.max_observation_chars,
                learning_rate: float = RunConfig.learning_rate, beta: float = RunConfig.beta,
                rollout_temperature: float = RunConfig.rollout_temperature,
                gradient_accumulation_steps: int = RunConfig.gradient_accumulation_steps, seed: int = RunConfig.seed,
                resume: bool = False, publish_hub_model_id: str = "", manifest_extra: dict | None = None,
                allow_standin: bool = False) -> tuple[RunConfig, int, str]:
    """Stage, validate the staged copies, and write runs/<run-id>/{config, manifest}. Raises ValueError on any
    refusal. Returns (the run as the container sees it, case count, config file name). Shared with modal_eval."""
    if (task == TASK_DIAGNOSIS) != bool(ci_dataset_root):
        raise ValueError("--ci-dataset-root is required for --task ci_diagnosis and only valid there")
    top = backend.split(":")[0].split(".")[0]
    if top != "repair_training" and top not in {Path(pkg).name for pkg in packages}:
        raise ValueError(f"backend package {top!r} is not shipped: add --package PATH/TO/{top}")
    paths = stage_inputs(stage, dataset_path, heldout_manifest, ci_dataset_root, packages)
    common = dict(
        run_id=run_id, reward_mode=reward_mode, task=task, base_model=base_model, backend=backend,
        sandbox_backend=sandbox_backend, gpu=f"H200:{trainer_gpus}", max_steps=max_steps, save_steps=save_steps,
        num_generations=num_generations, max_turns=max_turns, rollout_max_tokens=rollout_max_tokens,
        max_observation_chars=max_observation_chars, learning_rate=learning_rate, beta=beta, seed=seed,
        rollout_temperature=rollout_temperature, gradient_accumulation_steps=gradient_accumulation_steps,
        no_heldout_check=no_heldout_check, resume=resume, publish_hub_model_id=publish_hub_model_id,
        reward=RewardConfig(mode=reward_mode),
    )
    container = RunConfig(  # what the job sees; a training job overrides the URL with the group-prefixed alias
        dataset_path=paths["dataset"], ci_dataset_root=paths.get("ci", ""), heldout_manifest=paths.get("heldout", ""),
        checkpoint_root=f"{OUTPUTS}/checkpoints", rollout_server_url=f"http://{SERVER_ALIAS}:{DEFAULT_PORT}", **common)
    local = RunConfig(  # the same run over the staged copies, so validation reads exactly what ships
        dataset_path=_local(stage, container.dataset_path), ci_dataset_root=_local(stage, container.ci_dataset_root),
        heldout_manifest=_local(stage, container.heldout_manifest), **common)
    cases, heldout_sha = check_inputs(local, allow_standin=allow_standin)

    run_dir = stage / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config_name = "config.resume.yaml" if resume else "config.yaml"
    (run_dir / config_name).write_text(render_config(container), encoding="utf-8")
    manifest = build_manifest(container, len(cases), heldout_sha, _sha256(local.dataset_path)) | {
        "code_sha256": _tree_sha256(stage / "code"),
        "images": {"trainer": halo_image_for_gpu(container.gpu), "server": VLLM_IMAGE},
        **(manifest_extra or {}),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return container, len(cases), config_name


SMOKE_MAX_STEPS = 5  # a --smoke run tests plumbing only; its checkpoints are not a model
SMOKE_DEFAULT_STEPS = 3


# HF Jobs: leave NCCL's interface/transport choice to NCCL, as Halo's own network-group recipe does. The single-host
# settings (NCCL_SOCKET_IFNAME=^docker,veth, NCCL_NET=Socket, ...) broke weight sync between HF jobs (run diag-smoke-1:
# "NCCL error: remote process exited or there was a network error" at init_weight_transfer_engine). INFO logs the
# interface and ports NCCL picks on both sides.
HF_NCCL_ENV = {"NCCL_DEBUG": "INFO"}


def hf_server_env(spec: ServerSpec) -> dict[str, str]:
    return {**{k: v for k, v in server_env(spec).items() if not k.startswith("NCCL_")}, **HF_NCCL_ENV}


def trainer_env(sandbox_backend: str, extra_pythonpath: bool) -> dict[str, str]:
    pythonpath = ":".join([f"{INPUTS}/code", *([f"{INPUTS}/pkgs"] if extra_pythonpath else []), "/workspace"])
    return {
        "PYTHONPATH": pythonpath,
        "HF_HOME": f"{OUTPUTS}/hf",
        # Dataset maps stay off the bucket mount and in-process: run diag-v1 lost a map worker ("subprocess has
        # abruptly died") with 17 workers caching under /outputs/hf; our datasets are tens of rows.
        "HF_DATASETS_CACHE": "/tmp/hf-datasets",
        "HALO_DATASET_NUM_PROC": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "DIST_NCCL_TIMEOUT_MINUTES": "60",
        **HF_NCCL_ENV,
        **SANDBOX_ENV.get(sandbox_backend, {}),
    }


def _job(name: str, flavor: str, timeout: str, group: str, env: dict[str, str], secrets: list[str],
         volumes: list[str], image: str, command: list[str], alias: str = "", namespace: str = "") -> str:
    parts = ["hf jobs run --detach"]
    if namespace:  # bill the organization (where org-granted credits live), not the personal account
        parts.append(f"--namespace {shlex.quote(namespace)}")
    parts += [f"--name {shlex.quote(name)}", f"--flavor {flavor}", f"--timeout {timeout}",
              f"--network-group {shlex.quote(group)}"]
    if alias:
        parts.append(f"--network-alias {alias}")
    parts += [f"--secrets {s}" for s in secrets]  # names only; `hf` reads each value from your local environment
    parts += [f"-e {shlex.quote(f'{k}={v}')}" for k, v in env.items()]
    parts += [f"-v {shlex.quote(v)}" for v in volumes]
    parts += [image, "-- " + " ".join(shlex.quote(c) for c in command)]
    return " \\\n  ".join(parts)


def commands(run: RunConfig, spec: ServerSpec, args: argparse.Namespace, stage: Path, config_name: str) -> list[str]:
    group = args.network_group or f"halo-{run.run_id}"
    server = _job(f"{run.run_id}-vllm", args.server_flavor, args.timeout, group, hf_server_env(spec), ["HF_TOKEN"],
                  [], VLLM_IMAGE, ["vllm", "serve", *vllm_serve_args(spec)], alias=SERVER_ALIAS,
                  namespace=args.namespace)
    run_dir = f"{INPUTS}/runs/{run.run_id}"
    preflight_cmd = ["python", "-m", "repair_training.hf_launch", "preflight", "--staged-run-dir", run_dir,
                     "--outputs", OUTPUTS, "--run-id", run.run_id, "--model", spec.model,
                     "--wait", str(args.server_wait)]
    if run.resume:
        preflight_cmd.append("--resume")
    train = ["torchrun", f"--nproc_per_node={run.trainer_gpus}", "-m", "repair_training.train_entry",
             f"{run_dir}/{config_name}", f"--rollout_connection_timeout={args.server_wait}"]
    # SERVER_URL holds ${HF_NETWORK_GROUP_PREFIX}: double-quoted inside the script so bash expands it in the job
    script = (" ".join(shlex.quote(p) for p in preflight_cmd) + f' --server-url "{SERVER_URL}" && exec '
              + " ".join(shlex.quote(p) for p in train) + f' "--rollout_server_url={SERVER_URL}"')
    secrets = ["HF_TOKEN", *SANDBOX_SECRETS.get(run.sandbox_backend, ()), *args.secret]
    # "." is the stage (submit.sh cds there): a relative path, as in Halo's recipes, and no Windows drive colon
    volumes = [f".:{INPUTS}:ro", f"hf://buckets/{args.bucket}:{OUTPUTS}"]
    trainer = _job(f"{run.run_id}-trainer", args.trainer_flavor, args.timeout, group,
                   trainer_env(run.sandbox_backend, bool(args.package)), secrets, volumes,
                   halo_image_for_gpu(run.gpu), ["bash", "-lc", script], namespace=args.namespace)
    return [server, trainer]


# ------------------------------------------------------------------------------------------- in-job preflight


def guard_outputs(staged_run_dir: Path, outputs: Path, run_id: str, resume: bool) -> None:
    """Refuse to overwrite a run in the bucket; on resume, refuse a run whose identity changed. Then record the
    staged config (and, for a new run, the manifest) next to the checkpoints."""
    run_dir, ckpt = outputs / "runs" / run_id, outputs / "checkpoints" / run_id
    staged = json.loads((staged_run_dir / "manifest.json").read_text(encoding="utf-8"))
    if resume:
        old = run_dir / "manifest.json"
        if not old.exists():
            raise SystemExit(f"cannot resume {run_id}: no {old}")
        problem = resume_mismatch(json.loads(old.read_text(encoding="utf-8")), staged)
        if problem:
            raise SystemExit(problem)
    elif any(d.exists() and any(d.iterdir()) for d in (run_dir, ckpt)):
        raise SystemExit(f"{run_dir} or {ckpt} already has files: pick a new run_id, or resume deliberately")
    for directory in (run_dir, ckpt):
        directory.mkdir(parents=True, exist_ok=True)
    for path in staged_run_dir.iterdir():
        if path.is_file() and not (resume and path.name == "manifest.json"):
            shutil.copy2(path, run_dir / path.name)


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=10) as response:  # noqa: S310
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_for_server(url: str, timeout_s: float, poll_s: float = 10.0, probe: Callable[[str], bool] = _healthy,
                    sleep: Callable[[float], None] = time.sleep) -> None:
    waited = 0.0
    while not probe(url):
        if waited >= timeout_s:
            raise SystemExit(f"rollout server {url} not healthy after {timeout_s:.0f}s: check the server job's logs")
        sleep(poll_s)
        waited += poll_s


def preflight(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="In-job checks before torchrun (run by the trainer job).")
    p.add_argument("--staged-run-dir", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--server-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--wait", type=float, default=1800)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    guard_outputs(Path(args.staged_run_dir), Path(args.outputs), args.run_id, args.resume)
    wait_for_server(args.server_url, args.wait)
    report = check_server(args.server_url, args.model)
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(f"rollout server failed preflight: {report['problems']}")
    return 0


# ------------------------------------------------------------------------------------------- prepare (local)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["preflight"]:
        return preflight(argv[1:])
    p = argparse.ArgumentParser(description="Stage a Halo GRPO run for Hugging Face Jobs (server + trainer jobs).")
    p.add_argument("--run-id", required=True)
    p.add_argument("--reward-mode", required=True, choices=MODES)
    p.add_argument("--task", default="repair", choices=TASKS)
    p.add_argument("--bucket", required=True, help="<namespace>/<bucket>: a PRIVATE HF Storage Bucket for outputs")
    p.add_argument("--dataset-path", required=True, help="local training rows (JSONL)")
    p.add_argument("--ci-dataset-root", default="", help="local CI bundle directory (ci_diagnosis)")
    p.add_argument("--backend", required=True, help="package.module:factory, from a --package or repair_training")
    p.add_argument("--package", action="append", default=[], help="local package directory to ship (grader)")
    p.add_argument("--secret", action="append", default=[], help="extra secret NAME for the trainer (grader keys)")
    p.add_argument("--stage", default="", help="local stage directory (default hf_stage/<run-id>, gitignored)")
    p.add_argument("--namespace", default="", help="HF organization to bill the jobs to (org-granted credits); "
                                                  "the bucket must belong to it too")
    p.add_argument("--trainer-flavor", default="h200", choices=sorted(FLAVORS),
                   help="h200 (1 GPU) suits a smoke run; h200x2/x4/x8 for real runs")
    p.add_argument("--server-flavor", default="h200", choices=sorted(FLAVORS))
    p.add_argument("--timeout", default="", help="job timeout (default 4h; 2h with --smoke)")
    p.add_argument("--network-group", default="")
    p.add_argument("--server-wait", type=int, default=1800, help="seconds the trainer waits for the server")
    p.add_argument("--sandbox-backend", default="modal", choices=sorted(SANDBOX_ENV))
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--tool-parser", default="hermes")
    p.add_argument("--max-steps", type=int, default=RunConfig.max_steps)
    p.add_argument("--save-steps", type=int, default=RunConfig.save_steps)
    p.add_argument("--num-generations", type=int, default=RunConfig.num_generations,
                   help="rollouts per prompt (GRPO group size); must divide the rows per step (8 per GPU)")
    p.add_argument("--max-turns", type=int, default=RunConfig.max_turns, help="assistant turns per episode")
    p.add_argument("--rollout-max-tokens", type=int, default=RunConfig.rollout_max_tokens,
                   help="tokens per generated turn; a runaway turn stalls the whole step until it ends")
    p.add_argument("--max-observation-chars", type=int, default=RunConfig.max_observation_chars,
                   help="cap on each tool result the model sees; bounds episode length and trainer memory")
    p.add_argument("--learning-rate", type=float, default=RunConfig.learning_rate)
    p.add_argument("--beta", type=float, default=RunConfig.beta,
                   help="KL penalty to the base model (>0 keeps a reference model on the trainer GPU)")
    p.add_argument("--rollout-temperature", type=float, default=RunConfig.rollout_temperature)
    p.add_argument("--grad-accum", type=int, default=RunConfig.gradient_accumulation_steps,
                   help="rows per step per GPU; prompts per step = rows / --num-generations")
    p.add_argument("--seed", type=int, default=RunConfig.seed,
                   help="training seed; repeat a run with several seeds to tell a trend from noise")
    p.add_argument("--heldout-manifest", default="")
    p.add_argument("--no-heldout-check", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--publish-hub-model-id", default="")
    p.add_argument("--smoke", action="store_true",
                   help=f"plumbing test (launch, weight sync, checkpoints): at most {SMOKE_MAX_STEPS} steps (default "
                        f"{SMOKE_DEFAULT_STEPS}); the only training run that may use the stand-in grader")
    args = p.parse_args(argv)
    max_steps_given = "--max-steps" in argv or any(a.startswith("--max-steps=") for a in argv)
    if args.smoke:
        if not max_steps_given:
            args.max_steps = SMOKE_DEFAULT_STEPS
        if args.max_steps > SMOKE_MAX_STEPS:
            raise SystemExit(f"--smoke runs at most {SMOKE_MAX_STEPS} steps (got --max-steps {args.max_steps})")
        if args.publish_hub_model_id:
            raise SystemExit("--smoke runs are plumbing tests: they never publish a model")
    args.timeout = args.timeout or ("2h" if args.smoke else "4h")

    if args.bucket.count("/") != 1 or not all(args.bucket.split("/")):
        raise SystemExit("--bucket must be <namespace>/<bucket>")
    if args.namespace and args.bucket.split("/")[0] != args.namespace:
        raise SystemExit(f"--bucket {args.bucket} is not in --namespace {args.namespace}: its storage would bill a "
                         f"different account; create it as {args.namespace}/<bucket>")
    stage = Path(args.stage or REPO_ROOT / "hf_stage" / args.run_id)
    try:
        container, n_cases, config_name = build_stage(
            stage, run_id=args.run_id, reward_mode=args.reward_mode, task=args.task, dataset_path=args.dataset_path,
            ci_dataset_root=args.ci_dataset_root, heldout_manifest=args.heldout_manifest,
            no_heldout_check=args.no_heldout_check, backend=args.backend, packages=args.package,
            sandbox_backend=args.sandbox_backend, base_model=args.base_model,
            trainer_gpus=FLAVORS[args.trainer_flavor], max_steps=args.max_steps, save_steps=args.save_steps,
            num_generations=args.num_generations, max_turns=args.max_turns,
            rollout_max_tokens=args.rollout_max_tokens, max_observation_chars=args.max_observation_chars,
            learning_rate=args.learning_rate, beta=args.beta, rollout_temperature=args.rollout_temperature,
            gradient_accumulation_steps=args.grad_accum, seed=args.seed,
            resume=args.resume, publish_hub_model_id=args.publish_hub_model_id,
            manifest_extra={"platform": "hf-jobs", "smoke": args.smoke,
                            "flavors": {"trainer": args.trainer_flavor, "server": args.server_flavor}},
            allow_standin=args.smoke)
    except ValueError as exc:
        raise SystemExit(f"refusing to prepare: {exc}")
    spec = ServerSpec(model=container.base_model, tensor_parallel=FLAVORS[args.server_flavor],
                      tool_parser=args.tool_parser)
    jobs = commands(container, spec, args, stage, config_name)
    header = ("#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"  # -v .:/inputs uploads this stage\n"
              "export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'  # Git Bash on Windows: keep .:/inputs as written\n"
              "# 1. rollout server  2. trainer (waits for the server)\n")
    if args.namespace:
        header = header.replace("# 1.", f"# billed to HF organization {args.namespace}\n# 1.")
    (stage / "submit.sh").write_text(header + "\n\n".join(jobs) + "\n", encoding="utf-8", newline="\n")
    needed = dict.fromkeys(["HF_TOKEN", *SANDBOX_SECRETS.get(args.sandbox_backend, ()), *args.secret])
    print(f"# run {args.run_id}: {n_cases} cases staged in {stage.as_posix()} "
          f"(trainer {args.trainer_flavor}, server {args.server_flavor}, sandbox {args.sandbox_backend})")
    print(f"# billed to: {args.namespace or 'your personal account (pass --namespace ORG for org-granted credits)'}; "
          f"{1 + FLAVORS[args.trainer_flavor]} H200s while both jobs run")
    print(f"# secrets read from your local environment by `hf`: {', '.join(needed)}")
    print(f"# submit: bash {(stage / 'submit.sh').as_posix()}   (bills GPUs until both jobs end or are cancelled)")
    print("# the commands below run from inside the stage directory:")
    print("\n\n".join(jobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
