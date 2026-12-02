"""Reward logic. Pure Python: no Halo, no benchmark.

Repair-only:  1.0 for a grader-confirmed pass, 0.0 for a graded failure (or the grader's partial credit, < 1.0).
Cost-aware:   the same gate, plus ``efficiency_bonus`` in [0, max_efficiency_bonus], paid only after a pass.

Cost units (the bonus is a function of this single number):
    cost = input_tokens/1000 * input_cost_per_1k + output_tokens/1000 * output_cost_per_1k
           + tool_calls * tool_call_cost
    bonus = max_efficiency_bonus * clamp(1 - cost / cost_budget, 0, 1)
- input_tokens: prompt tokens summed over every assistant turn (what each turn re-reads; prefix caching ignored).
- output_tokens: sampled tokens summed over every assistant turn (reasoning included).
- tool_calls: tool calls the environment executed.
Defaults are placeholders to calibrate on the first real rollouts; they are config, not code.

Usage that the harness did not report is ``None``, never 0. A bonus that depends on a missing component is withheld
(not granted as if the cost were zero) and the component is named in ``usage_missing``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

REPAIR = "repair"
COST_AWARE = "cost_aware"
MODES = (REPAIR, COST_AWARE)


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    tool_calls: int | None = None


@dataclass(frozen=True)
class RewardConfig:
    mode: str = REPAIR
    max_efficiency_bonus: float = 0.2  # < the 1.0 pass reward; a pass always out-earns any failure
    cost_budget: float = 300.0  # cost units at which the bonus reaches 0
    input_cost_per_1k: float = 1.0
    output_cost_per_1k: float = 4.0
    tool_call_cost: float = 0.5

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"reward mode must be one of {MODES}, got {self.mode!r}")
        if not 0.0 <= self.max_efficiency_bonus <= 1.0:
            raise ValueError("max_efficiency_bonus must be in [0, 1]")
        if not self.cost_budget > 0:
            raise ValueError("cost_budget must be > 0")
        for name in ("input_cost_per_1k", "output_cost_per_1k", "tool_call_cost"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class RewardResult:
    objective: float  # 1.0 pass / grader partial credit in [0, 1) / 0.0 fail
    efficiency_bonus: float  # always 0.0 unless cost_aware and passed and usage known
    cost_units: float | None  # None when a weighted component is missing
    usage_missing: tuple[str, ...] = ()

    @property
    def total(self) -> float:
        return self.objective + self.efficiency_bonus


def cost_units(usage: Usage, cfg: RewardConfig) -> tuple[float | None, tuple[str, ...]]:
    parts = (
        ("input_tokens", usage.input_tokens, cfg.input_cost_per_1k / 1000.0),
        ("output_tokens", usage.output_tokens, cfg.output_cost_per_1k / 1000.0),
        ("tool_calls", usage.tool_calls, cfg.tool_call_cost),
    )
    missing = tuple(name for name, value, weight in parts if value is None and weight > 0)
    if missing:
        return None, missing
    return sum((value or 0) * weight for _, value, weight in parts), ()


def compute_reward(passed: bool, usage: Usage, cfg: RewardConfig, partial_credit: float = 0.0) -> RewardResult:
    """``partial_credit`` (in [0, 1)) is the objective of a FAILED verdict; the efficiency bonus is paid only on a pass."""
    if not 0.0 <= partial_credit < 1.0:
        raise ValueError(f"partial_credit must be in [0, 1), got {partial_credit!r}")
    cost, missing = cost_units(usage, cfg)
    if not passed or cfg.mode != COST_AWARE or cost is None:
        return RewardResult(1.0 if passed else partial_credit, 0.0, cost, missing)
    bonus = cfg.max_efficiency_bonus * min(1.0, max(0.0, 1.0 - cost / cfg.cost_budget))
    return RewardResult(1.0, bonus, cost, ())


def usage_from_trajectory(assistant_messages: Iterable[Any], total_tool_calls: int | None) -> Usage:
    """Usage as Halo records it, by duck typing: ``token_ids`` (sampled ids) and ``prompt_token_ids`` per assistant
    turn, plus the environment's tool-call counter. A total is reported only if every turn carried the field."""
    turns = list(assistant_messages)

    def total(field: str) -> int | None:
        if not turns:
            return None
        lengths = [getattr(m, field, None) for m in turns]
        return None if any(x is None for x in lengths) else sum(len(x) for x in lengths)

    return Usage(total("prompt_token_ids"), total("token_ids"), total_tool_calls)
