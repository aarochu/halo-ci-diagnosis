"""Local smoke checks. No GPU, no Modal, no Halo.

EVERYTHING HERE USES A STUB GRADER AND A STUB AGENT. It exercises our patch-submission, reward and config code and the
mapping we hand to Halo; it is NOT a Halo rollout, and it does not import Halo.
Run:  python -m pytest tests -q
"""

import ast
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from repair_training.interfaces import GraderError, GraderVerdict, case_from_row, load_cases
from repair_training.reward import (
    COST_AWARE,
    REPAIR,
    RewardConfig,
    Usage,
    compute_reward,
    usage_from_trajectory,
)
from repair_training.runconfig import RunConfig, build_halo_config, halo_image_for_gpu
from repair_training.scoring import submit_patch

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "smoke_cases.jsonl"
PATCH = "diff --git a/pager.py b/pager.py\n--- a/pager.py\n+++ b/pager.py\n@@ -1 +1 @@\n-x\n+y\n"
CHEAP = Usage(input_tokens=20_000, output_tokens=2_000, tool_calls=8)  # 20 + 8 + 4 = 32 cost units
COST = RewardConfig(mode=COST_AWARE)
REPAIR_CFG = RewardConfig(mode=REPAIR)


@dataclass
class StubGrader:
    """Stands in for the teammate's grader. Records exactly what it was given."""

    verdict: object = field(default_factory=lambda: GraderVerdict(True))
    calls: list = field(default_factory=list)

    def grade(self, case_id, patch):
        self.calls.append((case_id, patch))
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


def stub_agent(case):
    """Stands in for a rollout: returns the diff the agent 'submitted' and the usage the harness 'reported'."""
    return PATCH, CHEAP


def stub_training_batch(cases, grader, cfg):
    """Mirror of what Halo does with our result: scored episodes are examples; errored ones are marked invalid and
    dropped (RepairEnvironment._grade_episode -> _invalid_grade). Stub, for the smoke check only."""
    examples, invalid = [], []
    for case in cases:
        patch, usage = stub_agent(case)
        scored = submit_patch(case.case_id, patch, usage, grader, cfg)
        objective, shaping, invalid_reason = scored.grade_fields()
        if invalid_reason is None:
            examples.append((case.case_id, objective + sum(shaping.values())))
        else:
            invalid.append((case.case_id, invalid_reason))
    return examples, invalid


# ----------------------------------------------------------------------------------------------- the three scenarios


def test_successful_repair_gets_full_reward_in_both_modes():
    cases = load_cases(FIXTURE)
    repair, _ = stub_training_batch(cases, StubGrader(), REPAIR_CFG)
    cost_aware, _ = stub_training_batch(cases, StubGrader(), COST)
    assert [r for _, r in repair] == [1.0, 1.0]
    for _, reward in cost_aware:
        assert 1.0 < reward <= 1.0 + COST.max_efficiency_bonus  # pass + bounded bonus
    assert cost_aware[0][1] == pytest.approx(1.0 + 0.2 * (1 - 32 / 300))


def test_failed_attempt_gets_zero_and_no_cost_bonus():
    for usage in (CHEAP, Usage(0, 0, 0)):  # even a free failure earns nothing
        scored = submit_patch("toy-001", PATCH, usage, StubGrader(GraderVerdict(False)), COST)
        assert scored.status == "scored" and scored.passed is False
        assert scored.reward.objective == 0.0 and scored.reward.efficiency_bonus == 0.0
        assert scored.grade_fields() == (0.0, {"efficiency_bonus": 0.0}, None)  # valid example with reward 0


@pytest.mark.parametrize(
    "failure",
    [GraderError("timeout"), RuntimeError("boom"), "not-a-verdict", GraderVerdict("yes")],  # last two: malformed
)
def test_grader_error_is_not_a_zero_reward_example(failure):
    grader = StubGrader(failure)
    scored = submit_patch("toy-001", PATCH, CHEAP, grader, COST)
    assert scored.status == "error" and scored.reward is None and scored.passed is None
    objective, shaping, invalid_reason = scored.grade_fields()
    assert invalid_reason  # the Halo adapter turns this into an invalid episode
    examples, invalid = stub_training_batch(load_cases(FIXTURE)[:1], grader, COST)
    assert examples == [] and len(invalid) == 1


# ----------------------------------------------------------------------------------------------- reward details


def test_missing_usage_is_not_zero_usage():
    unknown = compute_reward(True, Usage(None, None, 8), COST)
    assert unknown.efficiency_bonus == 0.0 and unknown.cost_units is None
    assert set(unknown.usage_missing) == {"input_tokens", "output_tokens"}
    free = compute_reward(True, Usage(0, 0, 0), COST)  # real zero cost: full bonus
    assert free.efficiency_bonus == pytest.approx(COST.max_efficiency_bonus) and free.usage_missing == ()


def test_bonus_is_bounded_and_decreases_with_cost():
    bonuses = [
        compute_reward(True, Usage(0, 0, n), RewardConfig(mode=COST_AWARE, tool_call_cost=1.0)).efficiency_bonus
        for n in (0, 100, 300, 10_000)
    ]
    assert bonuses == sorted(bonuses, reverse=True)
    assert bonuses[0] == pytest.approx(0.2) and bonuses[-1] == 0.0
    assert all(0.0 <= b <= COST.max_efficiency_bonus for b in bonuses)


def test_repair_mode_ignores_usage():
    assert compute_reward(True, Usage(0, 0, 0), REPAIR_CFG).total == 1.0


def test_usage_from_trajectory_reports_none_unless_every_turn_has_it():
    full = [SimpleNamespace(token_ids=[1, 2], prompt_token_ids=[1] * 5) for _ in range(2)]
    assert usage_from_trajectory(full, 3) == Usage(10, 4, 3)
    partial = full + [SimpleNamespace(token_ids=None, prompt_token_ids=[1])]
    assert usage_from_trajectory(partial, 3) == Usage(11, None, 3)
    assert usage_from_trajectory([], 0) == Usage(None, None, 0)


# ----------------------------------------------------------------------------------------------- interface


def test_grader_receives_only_case_id_and_patch_and_empty_patch_is_not_graded():
    cases = load_cases(FIXTURE)
    grader = StubGrader()
    submit_patch(cases[0].case_id, PATCH, CHEAP, grader, COST)
    assert grader.calls == [("toy-001", PATCH)]
    empty = submit_patch("toy-001", "  \n", CHEAP, grader, COST)
    assert empty.passed is False and len(grader.calls) == 1  # no second call


def test_agent_facing_row_never_carries_grader_material():
    for case in load_cases(FIXTURE):
        row = case.to_row()
        assert case.grader_ref not in row["prompt"] and case.env_ref not in row["prompt"]


def test_dataset_validation_rejects_incomplete_rows():
    good = json.loads(FIXTURE.read_text().splitlines()[0])
    assert case_from_row(good).case_id == "toy-001"
    for column in ("prompt", "case_id", "grader_ref", "base_commit"):
        with pytest.raises(ValueError):
            case_from_row({**good, column: ""})
    with pytest.raises(ValueError):
        case_from_row({**good, "base_commit": "HEAD"})


# ----------------------------------------------------------------------------------------------- run configs


def _cfg(mode, run_id, **kw):
    return RunConfig(run_id=run_id, reward_mode=mode, backend="pkg.mod:factory", **kw)


def test_two_variants_share_everything_but_identity_and_reward():
    a = build_halo_config(_cfg(REPAIR, "repair-v1"))
    b = build_halo_config(_cfg(COST_AWARE, "cost-v1"))
    env_a, env_b = a.pop("environment_kwargs"), b.pop("environment_kwargs")
    assert a.pop("output_dir") != b.pop("output_dir")
    assert a == b  # same original checkpoint, data, seed, rollout and optimizer settings
    assert a["model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert env_a["reward_mode"] == REPAIR and env_b["reward_mode"] == COST_AWARE
    assert "max_efficiency_bonus" in env_b and "max_efficiency_bonus" not in env_a
    assert {k: v for k, v in env_b.items() if k in env_a and k != "reward_mode"} == {
        k: v for k, v in env_a.items() if k != "reward_mode"
    }


def test_runs_cannot_start_from_a_previous_checkpoint_or_publish_by_default():
    with pytest.raises(ValueError):
        _cfg(REPAIR, "x", base_model="/mnt/halo/checkpoints/repair-v1")
    with pytest.raises(ValueError):
        _cfg(REPAIR, "../escape")
    with pytest.raises(ValueError):
        _cfg(REPAIR, "x", sandbox_backend="local")
    assert "push_to_hub" not in build_halo_config(_cfg(REPAIR, "x"))
    assert build_halo_config(_cfg(REPAIR, "x", publish_hub_model_id="me/m"))["push_to_hub"] is True


def test_gpu_to_pinned_image_and_cli_preview():
    assert halo_image_for_gpu("H100:4").endswith("hopper-1.3.0")
    assert halo_image_for_gpu("B200").endswith("blackwell-1.3.0")
    out = subprocess.run(
        [sys.executable, "-m", "repair_training.runconfig", "--run-id", "r1", "--reward-mode", "cost_aware"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    assert json.loads(out)["output_dir"] == "/mnt/halo/checkpoints/r1"


def test_halo_facing_modules_at_least_parse():
    """halo_env / train_entry / modal_launch import Halo or Modal, so they cannot be imported here. Syntax only."""
    for name in ("halo_env", "train_entry", "modal_launch"):
        ast.parse((ROOT / "repair_training" / f"{name}.py").read_text(encoding="utf-8"))
