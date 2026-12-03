"""``submit_patch``: the one function through which training submits a patch for scoring.

Policy errors are failures (reward 0, a valid training example). Anything that is not the policy's doing — a grader
outage, a malformed verdict — is ``status="error"``: no reward is produced, and the Halo adapter marks the episode
invalid so it never becomes a zero-reward example.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .interfaces import GraderVerdict, PatchGrader
from .reward import RewardConfig, RewardResult, Usage, compute_reward

DEFAULT_MAX_PATCH_BYTES = 1_000_000


@dataclass(frozen=True)
class ScoredEpisode:
    status: str  # "scored" | "error"
    passed: bool | None  # None on error
    reward: RewardResult | None  # None on error
    usage: Usage
    detail: str = ""  # why a failure happened without grading, or the grader's own detail
    error: str | None = None
    outcome: str = ""  # task-specific category of how the episode ended (logged, never rewarded)
    components: dict[str, float] = field(default_factory=dict)  # the grader's verdict components, for logging

    def grade_fields(self) -> tuple[float, dict[str, float], str | None]:
        """(objective, shaping, invalid_reason) in the shape Halo's ``EpisodeGrade`` wants."""
        if self.status == "error" or self.reward is None:
            return 0.0, {}, self.error or "grader error"
        return self.reward.objective, {"efficiency_bonus": self.reward.efficiency_bonus}, None

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


def submit_patch(
    case_id: str,
    patch: str,
    usage: Usage,
    grader: PatchGrader,
    cfg: RewardConfig,
    max_patch_bytes: int = DEFAULT_MAX_PATCH_BYTES,
) -> ScoredEpisode:
    if not patch.strip():
        return _scored(False, usage, cfg, "empty patch (grader not called)")
    if len(patch.encode("utf-8", "replace")) > max_patch_bytes:
        return _scored(False, usage, cfg, f"patch larger than {max_patch_bytes} bytes (grader not called)")
    try:
        verdict = grader.grade(case_id, patch)  # the grader sees the case id and the diff, nothing else
    except Exception as exc:  # GraderError or anything else: no verdict was produced
        return ScoredEpisode("error", None, None, usage, error=f"grader error: {type(exc).__name__}: {exc}")
    if not isinstance(verdict, GraderVerdict) or not isinstance(verdict.passed, bool):
        return ScoredEpisode("error", None, None, usage, error=f"grader returned a malformed verdict: {verdict!r}")
    return _scored(verdict.passed, usage, cfg, verdict.detail)


def _scored(passed: bool, usage: Usage, cfg: RewardConfig, detail: str) -> ScoredEpisode:
    return ScoredEpisode("scored", passed, compute_reward(passed, usage, cfg), usage, detail=detail)
