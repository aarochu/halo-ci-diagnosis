"""Single-GPU-host training launcher: the topology Halo's environmental GRPO actually supports.

Two containers on ONE host with host networking (Halo's docker-compose.vllm.yml): the vLLM rollout server on the last
GPU(s) in halo:vllm-0.32.0-1.3.0, the trainer on the rest in halo:{hopper,blackwell}-1.3.0, weights pushed over a local NCCL
group. This script runs on that host, launches nothing itself, and writes everything under the run directory:

    python -m repair_training.host_launch --run-id diag-v1 --reward-mode repair --task ci_diagnosis \\
        --halo-repo /opt/halo --scratch /data/halo --gpus 8 --gpu-kind H100 \\
        --dataset-path /data/halo/data/diagnosis_cases.jsonl --ci-dataset-root /data/halo/ci-dataset-pipeline \\
        --backend grader_pkg.backend:build --heldout-manifest /data/halo/data/heldout_ids.json

It validates the data and split (prepare_run), refuses to overwrite a run, writes config.yaml + manifest.json +
compose.env + docker-compose.repair.yml, and prints the docker commands to start the server, check it, train and stop.
Requirements on the host: Docker with the NVIDIA runtime, a Halo checkout at the pinned commit (its compose file and
scripts/ are used; the trainer container mounts it at /workspace), and this repo. All paths the trainer reads must
live under --scratch, which is mounted at the same path inside both containers.
"""

from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .reward import MODES, RewardConfig
from .rollout_server import DEFAULT_PORT, VLLM_IMAGE, ServerSpec
from .runconfig import DEFAULT_BASE_MODEL, TASKS, RunConfig, halo_image_for_gpu, prepare_run

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTAINER_REPO = "/repair"


@dataclass(frozen=True)
class GpuSplit:
    trainer: tuple[int, ...]
    server: tuple[int, ...]


def split_gpus(total: int, server_gpus: int) -> GpuSplit:
    """Server on the LAST devices, trainer on the rest; NCCL needs disjoint devices for every sync-group rank."""
    if server_gpus < 1 or total - server_gpus < 1:
        raise ValueError(f"need >= 1 server GPU and >= 1 trainer GPU (total={total}, server={server_gpus})")
    return GpuSplit(tuple(range(total - server_gpus)), tuple(range(total - server_gpus, total)))


def _posix(path: str) -> str:
    return path.replace("\\", "/").rstrip("/") or "/"


def _under(path: str, root: str) -> bool:
    return PurePosixPath(_posix(path)).is_relative_to(PurePosixPath(_posix(root)))


def compose_env(run: RunConfig, spec: ServerSpec, split: GpuSplit, scratch: str, hf_home: str) -> dict[str, str]:
    """Variables Halo's docker-compose.vllm.yml interpolates (server flags are its own command line)."""
    return {
        "HALO_SCRATCH": scratch,
        "HF_HOME": hf_home,
        "VLLM_IMAGE": VLLM_IMAGE,
        "TRAIN_IMAGE": halo_image_for_gpu(run.gpu),
        "VLLM_MODEL": spec.model,
        "VLLM_PORT": str(spec.port),
        "VLLM_TP": str(spec.tensor_parallel),
        "VLLM_GPU_MEM": str(spec.gpu_memory_utilization),
        "VLLM_TOOL_PARSER": spec.tool_parser,
        "VLLM_CUDA_DEVICES": ",".join(map(str, split.server)),
        "TRAINER_CUDA_DEVICES": ",".join(map(str, split.trainer)),
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    }


def compose_override(repo_dir: str, extra_pythonpath: list[str]) -> dict:
    """Mount this repo into the trainer and put it (and the grader backend's packages) on PYTHONPATH."""
    pythonpath = ":".join([CONTAINER_REPO, *extra_pythonpath, "/workspace"])
    return {"services": {"training": {
        "volumes": [f"{repo_dir}:{CONTAINER_REPO}:ro"],
        "environment": [f"PYTHONPATH={pythonpath}", "DIST_NCCL_TIMEOUT_MINUTES=60",
                        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"],
    }}}


def commands(run_dir: Path, halo_repo: str, run: RunConfig, config_path: Path, spec: ServerSpec) -> list[str]:
    compose = (f"docker compose --env-file {shlex.quote(str(run_dir / 'compose.env'))} "
               f"-f {shlex.quote(str(PurePosixPath(halo_repo) / 'docker-compose.vllm.yml'))} "
               f"-f {shlex.quote(str(run_dir / 'docker-compose.repair.yml'))}")
    return [
        f"{compose} up -d vllm-server",
        f"python -m repair_training.rollout_server --url http://localhost:{spec.port} --model {shlex.quote(spec.model)}",
        f"{compose} run --rm training torchrun --nproc_per_node={run.trainer_gpus} -m repair_training.train_entry "
        f"{shlex.quote(str(config_path))}",
        f"{compose} down",
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Prepare a single-host Halo GRPO run (server + trainer containers).")
    p.add_argument("--run-id", required=True)
    p.add_argument("--reward-mode", required=True, choices=MODES)
    p.add_argument("--task", default="repair", choices=TASKS)
    p.add_argument("--halo-repo", required=True, help="Halo checkout at the pinned commit, on this host")
    p.add_argument("--scratch", required=True, help="large host directory, mounted at the same path in both containers")
    p.add_argument("--hf-home", default="", help="HF cache on the host (default <scratch>/hf)")
    p.add_argument("--gpus", type=int, default=8, help="GPUs on this host")
    p.add_argument("--server-gpus", type=int, default=1, help="GPUs for the rollout server (= tensor parallel)")
    p.add_argument("--gpu-kind", default="H100", help="H100 / H200 (hopper image) or B200 (blackwell image)")
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--ci-dataset-root", default="")
    p.add_argument("--backend", required=True, help="package.module:factory (grader backend), importable in /repair "
                                                    "or an --extra-pythonpath directory")
    p.add_argument("--extra-pythonpath", action="append", default=[], help="container path(s) under --scratch")
    p.add_argument("--sandbox-backend", default="bubblewrap", help="Halo rollout sandbox (bubblewrap needs no creds)")
    p.add_argument("--tool-parser", default="hermes")
    p.add_argument("--max-steps", type=int, default=RunConfig.max_steps)
    p.add_argument("--save-steps", type=int, default=RunConfig.save_steps)
    p.add_argument("--heldout-manifest", default="")
    p.add_argument("--no-heldout-check", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)

    scratch = _posix(args.scratch)
    split = split_gpus(args.gpus, args.server_gpus)
    run = RunConfig(
        run_id=args.run_id, reward_mode=args.reward_mode, task=args.task, base_model=args.base_model,
        dataset_path=args.dataset_path, ci_dataset_root=args.ci_dataset_root, backend=args.backend,
        sandbox_backend=args.sandbox_backend, rollout_server_url=f"http://localhost:{DEFAULT_PORT}",
        gpu=f"{args.gpu_kind}:{len(split.trainer)}", checkpoint_root=f"{scratch}/checkpoints",
        max_steps=args.max_steps, save_steps=args.save_steps, heldout_manifest=args.heldout_manifest,
        no_heldout_check=args.no_heldout_check, resume=args.resume, reward=RewardConfig(mode=args.reward_mode),
    )
    container_paths = [run.dataset_path, *([run.ci_dataset_root] if run.ci_dataset_root else []),
                       *([run.heldout_manifest] if run.heldout_manifest else []), *args.extra_pythonpath]
    outside = [path for path in container_paths if not _under(path, scratch)]
    if outside:
        raise SystemExit(f"these paths are not under --scratch ({scratch}), so the trainer container cannot see "
                         f"them: {outside}")
    spec = ServerSpec(model=run.base_model, tensor_parallel=len(split.server), tool_parser=args.tool_parser)

    try:
        config_path = prepare_run(run, volume_root=scratch)
    except ValueError as exc:
        raise SystemExit(f"refusing to prepare: {exc}")
    run_dir = config_path.parent
    env = compose_env(run, spec, split, scratch, args.hf_home or f"{scratch}/hf")
    (run_dir / "compose.env").write_text("".join(f"{k}={v}\n" for k, v in env.items()), encoding="utf-8")
    override = compose_override(REPO_ROOT.as_posix(), args.extra_pythonpath)
    (run_dir / "docker-compose.repair.yml").write_text(json.dumps(override, indent=2) + "\n", encoding="utf-8")
    print(f"# run {run.run_id}: trainer GPUs {split.trainer}, server GPUs {split.server}, config {config_path}")
    print("\n".join(commands(run_dir, args.halo_repo, run, config_path, spec)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
