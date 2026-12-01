"""Halo adapter: a ``SweEnvironment`` subclass whose reward comes from ``submit_patch``.

Imports Halo, so it only loads inside the Halo image. Written against Halo commit a0534019 (the one the Modal cookbook
pins): agent-docs/training-methods/async-grpo/environments/{custom,tasks/swe}.md, halo/environments/tasks/coding/swe.py.
All reward logic lives in the Halo-free modules; this file only maps their results onto Halo's hooks.
"""

from __future__ import annotations

from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.base import SandboxSession
from halo.environments.sandbox.results import SandboxFault, SandboxInfraError
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY

from .interfaces import case_from_row, load_backend
from .reward import REPAIR, RewardConfig, usage_from_trajectory
from .scoring import DEFAULT_MAX_PATCH_BYTES, submit_patch

SYSTEM_PROMPT = """You are a software engineer fixing a bug described in an issue. The repository is checked out in your workspace root. Use the tools to read code, run commands and edit files.

Edit the source files directly. When you are done, reply with a short summary and no tool call. Your submission is the diff of your workspace against the starting commit."""

# Native-tool pricing/shaping would add reward that is neither pass/fail nor the efficiency bonus. Force it off so the
# only reward terms are objective (+ efficiency_bonus in cost_aware mode).
_ZERO_KNOBS = (
    "tool_success_reward",
    "tool_error_penalty",
    "tool_reward_cap",
    "no_tool_use_penalty",
    "turn_overflow_penalty",
    "length_cutoff_penalty",
)


def _unused_test_function(trajectory: Trajectory) -> bool:  # satisfies SweEnvironment's constructor; never called
    raise AssertionError("RepairEnvironment grades through _grade_episode")


class _FailedSession(SandboxSession):
    """Stands in for a workspace that could not be provisioned: every use raises ``SandboxInfraError``, which Halo
    books as an infrastructure fault (episode ends uncompleted and leaves the GRPO baseline)."""

    def __init__(self, message: str):
        self._message = message

    def _fail(self, *_a: Any, **_k: Any):
        raise SandboxInfraError(self._message)

    run = write_file = read_file = list_files = _fail  # type: ignore[assignment]


def _issue_text(trajectory: Trajectory) -> str:
    return next((m.content for m in trajectory.messages if m.role == "user"), "")


class RepairEnvironment(SweEnvironment):
    SHAPING_COMPONENTS = ("efficiency_bonus",)
    PATCH_TIMEOUT = 60.0

    def __init__(
        self,
        backend: str = "",
        reward_mode: str = REPAIR,
        max_efficiency_bonus: float = RewardConfig.max_efficiency_bonus,
        cost_budget: float = RewardConfig.cost_budget,
        input_cost_per_1k: float = RewardConfig.input_cost_per_1k,
        output_cost_per_1k: float = RewardConfig.output_cost_per_1k,
        tool_call_cost: float = RewardConfig.tool_call_cost,
        max_patch_bytes: int = DEFAULT_MAX_PATCH_BYTES,
        **kwargs: Any,
    ):
        if not backend:
            raise ValueError("environment_kwargs.backend ('package.module:factory') is required")
        for knob in _ZERO_KNOBS:
            if kwargs.setdefault(knob, 0.0) not in (0, 0.0):
                raise ValueError(f"{knob} must be 0: reward is pass/fail (+ efficiency_bonus), nothing else")
        self.backend = load_backend(backend)
        self.reward_cfg = RewardConfig(
            mode=reward_mode,
            max_efficiency_bonus=max_efficiency_bonus,
            cost_budget=cost_budget,
            input_cost_per_1k=input_cost_per_1k,
            output_cost_per_1k=output_cost_per_1k,
            tool_call_cost=tool_call_cost,
        )
        self.max_patch_bytes = max_patch_bytes
        super().__init__(
            system_prompt=SYSTEM_PROMPT,
            test_function=_unused_test_function,
            sandbox=self.backend.sandbox,
            **kwargs,
        )

    # -- workspace: the agent gets the repo at base_commit; the grader's material never enters the session --------
    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        episode_id = trajectory.info["episode_id"]
        session = self._sessions.get(episode_id)
        if session is None:
            session = self.sandbox.open_session()
            try:
                case = case_from_row({"prompt": _issue_text(trajectory), **trajectory.info[CONTEXT_KEY]})
                self.backend.provisioner.provision(session, case)
            except Exception as exc:
                session.close()
                session = _FailedSession(f"workspace provisioning failed: {type(exc).__name__}: {exc}")
            self._sessions[episode_id] = session
        return session

    def _collect_patch(self, trajectory: Trajectory, base_commit: str) -> str:
        session = self._sessions.get(trajectory.info["episode_id"])
        if session is None:  # the agent never touched the workspace
            return ""
        result = session.run(
            f"git add -N -A && git diff --binary --no-color {base_commit}", language="bash", timeout=self.PATCH_TIMEOUT
        )
        if result.error:  # backend/transport failure: not the policy's doing
            raise SandboxInfraError(f"patch extraction failed: {result.error}")
        if not result.ok:  # e.g. the agent destroyed .git: graded as an empty patch
            trajectory.info["patch_extract_returncode"] = result.returncode
            return ""
        return result.stdout

    # -- grading ---------------------------------------------------------------------------------------------------
    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        zero = EpisodeGrade(0.0, {"efficiency_bonus": 0.0})
        if self.objective_term is None or not trajectory.info.get(COMPLETED_KEY):
            return zero  # no submission (ran out of turns / was cut): a failure; sandbox faults are already invalid
        ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
        try:
            case = case_from_row({"prompt": _issue_text(trajectory), **ctx})
            patch = self._collect_patch(trajectory, case.base_commit)
        except (ValueError, SandboxFault) as exc:
            return self._invalid_grade(trajectory, f"could not collect the patch: {exc}")
        assistant_turns = [m for m in trajectory.messages if m.role == "assistant"]
        usage = usage_from_trajectory(assistant_turns, trajectory.info.get(TOTAL_TOOL_CALLS_KEY))
        scored = submit_patch(case.case_id, patch, usage, self.backend.grader, self.reward_cfg, self.max_patch_bytes)
        trajectory.info["repair_score"] = scored.to_record()
        objective, shaping, invalid_reason = scored.grade_fields()
        if invalid_reason is not None:
            return self._invalid_grade(trajectory, invalid_reason)
        return EpisodeGrade(objective, shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        record = trajectory.info.get("repair_score")
        if record is None:
            return metrics
        if record["status"] == "error":
            metrics["episode/grader_error"] = 1.0
            return metrics
        metrics[SOLVE_RATE_KEY] = 1.0 if record["passed"] else 0.0
        for name, value in record["usage"].items():  # absent, not 0, when the harness did not report it
            if value is not None:
                metrics[f"usage/{name}"] = float(value)
        metrics["efficiency/usage_missing"] = 1.0 if record["reward"]["usage_missing"] else 0.0
        return metrics


def register() -> None:
    """Call in the training process before Halo's trainer main (see train_entry.py)."""
    register_environment("repair", lambda env_config: RepairEnvironment(**env_config))
