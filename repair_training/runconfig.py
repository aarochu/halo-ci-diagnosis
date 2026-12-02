"""Per-run Halo config. The two variants share every setting except run identity, output path and reward mode.

Output is JSON, which is valid YAML, so no YAML dependency is needed. Preview without Modal or GPUs:
    python -m repair_training.runconfig --run-id repair-v1 --reward-mode repair
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from .interfaces import CONTEXT_FIELDS, assert_disjoint, load_cases, load_id_manifest
from .reward import COST_AWARE, MODES, REPAIR, RewardConfig

TASK_REPAIR, TASK_DIAGNOSIS = "repair", "ci_diagnosis"
TASKS = (TASK_REPAIR, TASK_DIAGNOSIS)

# Pinned Halo release from the Modal cookbook (a0534019...). Pick by GPU architecture.
HALO_IMAGES = {
    "B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
}
# Cookbook smoke model; the competition model is an open decision, so this is only a default.
DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
CHECKPOINT_ROOT = "/mnt/halo/checkpoints"
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def halo_image_for_gpu(gpu: str) -> str:
    kind = gpu.split(":")[0].upper()
    if kind not in HALO_IMAGES:
        raise ValueError(f"no pinned Halo image for gpu {gpu!r}; known: {sorted(HALO_IMAGES)}")
    return HALO_IMAGES[kind]


def trainer_gpu_count(gpu: str) -> int:
    return int(gpu.split(":")[1]) if ":" in gpu else 1


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    reward_mode: str
    base_model: str = DEFAULT_BASE_MODEL  # ALWAYS the original checkpoint, for both variants
    dataset_path: str = "/mnt/halo/data/train.jsonl"
    backend: str = ""  # "package.module:factory" returning TrainingBackend (teammate-owned)
    sandbox_backend: str = "modal"  # Halo rollout execution backend; independent of the training GPU
    rollout_server_url: str = "http://localhost:8000"
    gpu: str = "H100:4"  # trainer GPUs only; the rollout server needs its own, disjoint GPUs
    checkpoint_root: str = CHECKPOINT_ROOT
    # shared training settings (identical across variants)
    seed: int = 42
    max_steps: int = 200
    save_steps: int = 50
    max_turns: int = 20
    per_device_train_batch_size: int = 1  # rows (rollouts), not prompts
    gradient_accumulation_steps: int = 8  # == Halo's default steps_per_generation
    heldout_manifest: str = ""  # case-id manifest of held-out cases; training refuses any overlap
    no_heldout_check: bool = False  # explicit opt-out, e.g. before the split manifest exists
    resume: bool = False  # continue an existing run in its own output dir (resume_from_checkpoint: true)
    num_generations: int = 4
    rollout_max_tokens: int = 8192
    # Cap on each tool result the model sees (Halo's environment default is 16384). The trainer backpropagates
    # through whole episodes: run diag-v3 ran a 140 GB H200 out of memory at step 11 on long log-reading episodes.
    max_observation_chars: int = 16384
    learning_rate: float = 5.0e-6
    beta: float = 0.0  # KL penalty to the reference model (0 = none, no reference model held in memory)
    rollout_temperature: float = 0.7
    publish_hub_model_id: str = ""  # empty = do not publish (opt-in)
    # reward settings; only read in cost_aware mode
    reward: RewardConfig = RewardConfig()
    task: str = TASK_REPAIR  # "repair" (issue -> patch) or "ci_diagnosis" (failed CI job -> cited root cause)
    ci_dataset_root: str = ""  # ci_diagnosis only: the CI bundle directory, as seen by the trainer

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        if self.task == TASK_DIAGNOSIS and not self.ci_dataset_root:
            raise ValueError("task ci_diagnosis needs ci_dataset_root (the CI bundle directory)")
        if not _RUN_ID.match(self.run_id):
            raise ValueError(f"run_id {self.run_id!r} must match {_RUN_ID.pattern}")
        if self.reward_mode not in MODES:
            raise ValueError(f"reward_mode must be one of {MODES}")
        if self.base_model.startswith(self.checkpoint_root):
            raise ValueError("base_model is under the checkpoint root: runs must start from the ORIGINAL checkpoint")
        if self.sandbox_backend in ("local", ""):
            raise ValueError("sandbox_backend 'local' does not confine agent-written code; use modal/bubblewrap/remote")

        if self.beta < 0 or self.learning_rate <= 0 or not 0 < self.rollout_temperature <= 2:
            raise ValueError("need beta >= 0, learning_rate > 0 and 0 < rollout_temperature <= 2")
        if (self.per_device_train_batch_size * self.gradient_accumulation_steps) % self.num_generations:
            raise ValueError("per_device_train_batch_size * gradient_accumulation_steps must divide by num_generations")
        if self.max_steps % self.effective_save_steps:
            raise ValueError(
                f"max_steps={self.max_steps} is not a multiple of save_steps={self.effective_save_steps}: "
                "the last steps would not be checkpointed"
            )

    @property
    def effective_save_steps(self) -> int:
        """A short run saves at its last step instead of never reaching save_steps."""
        return min(self.save_steps, self.max_steps)

    @property
    def output_dir(self) -> str:
        return f"{self.checkpoint_root}/{self.run_id}"

    @property
    def trainer_gpus(self) -> int:
        return trainer_gpu_count(self.gpu)


def plan_run(n_cases: int, run: RunConfig) -> dict[str, float]:
    """Arithmetic only (assumes Halo's default steps_per_generation == gradient_accumulation_steps): how a dataset of
    ``n_cases`` maps to rollouts. Dataset size and rollout count are separate numbers."""
    rows_per_step = run.trainer_gpus * run.per_device_train_batch_size * run.gradient_accumulation_steps
    prompts_per_step = rows_per_step / run.num_generations
    prompts_seen = prompts_per_step * run.max_steps
    return {
        "dataset_cases": n_cases,
        "rollouts_per_step": rows_per_step,
        "prompts_per_step": prompts_per_step,
        "total_rollouts": rows_per_step * run.max_steps,
        "prompts_seen": prompts_seen,
        "epochs_over_dataset": prompts_seen / n_cases,
        "checkpoints_saved": run.max_steps // run.effective_save_steps,
    }


def build_halo_config(run: RunConfig) -> dict[str, Any]:
    env_kwargs: dict[str, Any] = {
        "backend": run.backend,
        "sandbox_backend": run.sandbox_backend,
        "reward_mode": run.reward_mode,
        "max_observation_chars": run.max_observation_chars,
    }
    if run.reward_mode == COST_AWARE:
        env_kwargs.update({f.name: getattr(run.reward, f.name) for f in fields(RewardConfig) if f.name != "mode"})
    if run.task == TASK_DIAGNOSIS:
        from .ci_dataset import DIAGNOSIS_CONTEXT_FIELDS

        env_kwargs["dataset_root"] = run.ci_dataset_root
        context_fields = list(DIAGNOSIS_CONTEXT_FIELDS)
    else:
        context_fields = list(CONTEXT_FIELDS)
    config: dict[str, Any] = {
        "model_name_or_path": run.base_model,
        "attn_implementation": "flash_attention_2",
        "environment_type": run.task,  # both registered by repair_training.halo_env
        "max_turns": run.max_turns,
        "rewards": [{"source": "environment"}],
        "environment_kwargs": env_kwargs,
        "dataset": [run.dataset_path],
        "test_size": 0.05,
        "prompt_field": "prompt",
        "context_fields": context_fields,
        "rollout_server_url": run.rollout_server_url,
        "rollout_actor_budget": 16,
        "rollout_temperature": run.rollout_temperature,
        "rollout_max_tokens": run.rollout_max_tokens,
        "enable_prefetch": False,
        "num_generations": run.num_generations,
        "beta": run.beta,
        "scale_rewards": "batch",
        "per_device_train_batch_size": run.per_device_train_batch_size,
        "gradient_accumulation_steps": run.gradient_accumulation_steps,
        "learning_rate": run.learning_rate,
        "max_steps": run.max_steps,
        "seed": run.seed,
        "output_dir": run.output_dir,
        "save_strategy": "steps",
        "save_steps": run.effective_save_steps,
        "save_only_model": True,
        "report_to": "none",
        "logging_steps": 1,  # reward/loss every step in the job log (the HF default of 500 logs nothing here)
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
    }
    if run.resume:
        config["resume_from_checkpoint"] = True
    if run.publish_hub_model_id:
        config.update({"push_to_hub": True, "hub_model_id": run.publish_hub_model_id})
    return config


def render_config(run: RunConfig) -> str:
    return json.dumps(build_halo_config(run), indent=2, sort_keys=True) + "\n"


def run_manifest(run: RunConfig) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "reward_mode": run.reward_mode,
        "base_model": run.base_model,
        "output_dir": run.output_dir,
        "config_sha256": hashlib.sha256(render_config(run).encode()).hexdigest(),
        "run": {k: v for k, v in asdict(run).items()},
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nonempty(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


STANDIN_BACKEND_PREFIX = "repair_training.standin_grader:"


def check_inputs(run: RunConfig, allow_standin: bool = False) -> tuple[list, str | None]:
    """Validate the dataset (against the CI bundle for diagnosis) and the held-out split, reading ``run``'s paths.
    Returns the cases and the held-out manifest's sha256 (None when the check was explicitly skipped). The stand-in
    grader (passes any well-cited diagnosis) is refused unless ``allow_standin``: only plumbing evals may use it."""
    if not run.backend:
        raise ValueError("backend ('package.module:factory') is required for a real run")
    if run.backend.startswith(STANDIN_BACKEND_PREFIX) and not allow_standin:
        raise ValueError("the stand-in grader does not judge diagnoses: never train on it (plumbing evals only)")
    heldout_ids = load_id_manifest(run.heldout_manifest) if run.heldout_manifest else set()
    if run.task == TASK_DIAGNOSIS:
        from .ci_dataset import load_diagnosis_rows  # rows must match the bundle's eligible cases exactly

        cases = load_diagnosis_rows(run.dataset_path, run.ci_dataset_root, heldout_ids)
    else:
        cases = load_cases(run.dataset_path)
    heldout_sha = None
    if run.heldout_manifest:
        assert_disjoint(cases, heldout_ids)
        heldout_sha = _sha256(run.heldout_manifest)
    elif not run.no_heldout_check:
        raise ValueError("no heldout_manifest: pass one, or set no_heldout_check explicitly (and say so in the report)")
    return cases, heldout_sha


def build_manifest(run: RunConfig, n_cases: int, heldout_sha: str | None, dataset_sha: str) -> dict[str, Any]:
    return run_manifest(run) | {
        "dataset_path": run.dataset_path,
        "dataset_sha256": dataset_sha,
        "dataset_cases": n_cases,
        "heldout_manifest_sha256": heldout_sha,
        "heldout_checked": heldout_sha is not None,
        "plan": plan_run(n_cases, run),
    }


RESUME_KEYS = ("run_id", "reward_mode", "base_model", "dataset_sha256")


def resume_mismatch(old: dict[str, Any], new: dict[str, Any]) -> str | None:
    for key in RESUME_KEYS:
        if old.get(key) != new.get(key):
            return f"cannot resume: {key} differs from the original run ({old.get(key)!r})"
    return None


def prepare_run(run: RunConfig, volume_root: str = "/mnt/halo") -> Path:
    """Everything that can fail cheaply, before GPU time is spent: validate the dataset, refuse held-out overlap,
    refuse to overwrite another run's files, write the per-run config and manifest. Returns the config path."""
    cases, heldout_sha = check_inputs(run)
    out, run_dir = Path(run.output_dir), Path(volume_root) / "runs" / run.run_id
    manifest_path = run_dir / "manifest.json"
    manifest = build_manifest(run, len(cases), heldout_sha, _sha256(run.dataset_path))
    if run.resume:
        if not manifest_path.exists():
            raise ValueError(f"cannot resume {run.run_id}: no {manifest_path}")
        problem = resume_mismatch(json.loads(manifest_path.read_text(encoding="utf-8")), manifest)
        if problem:
            raise ValueError(problem)
        config_path = run_dir / "config.resume.yaml"
    else:
        if _nonempty(out) or _nonempty(run_dir):
            raise ValueError(f"{out} or {run_dir} already has files: pick a new run_id, or resume deliberately")
        config_path = run_dir / "config.yaml"
    for directory in (out, run_dir):
        directory.mkdir(parents=True, exist_ok=True)
    config_path.write_text(render_config(run), encoding="utf-8")
    if not run.resume:
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return config_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--reward-mode", required=True, choices=MODES)
    for name, default in (
        ("base-model", DEFAULT_BASE_MODEL),
        ("dataset-path", RunConfig.dataset_path),
        ("backend", ""),
        ("rollout-server-url", RunConfig.rollout_server_url),
        ("gpu", RunConfig.gpu),
    ):
        p.add_argument(f"--{name}", default=default)
    p.add_argument("--max-steps", type=int, default=RunConfig.max_steps)
    p.add_argument("--task", default=TASK_REPAIR, choices=TASKS)
    p.add_argument("--ci-dataset-root", default="")
    args = p.parse_args()
    run = RunConfig(
        task=args.task,
        ci_dataset_root=args.ci_dataset_root,
        run_id=args.run_id,
        reward_mode=args.reward_mode,
        base_model=args.base_model,
        dataset_path=args.dataset_path,
        backend=args.backend,
        rollout_server_url=args.rollout_server_url,
        gpu=args.gpu,
        max_steps=args.max_steps,
    )
    print(render_config(run), end="")


if __name__ == "__main__":
    main()
