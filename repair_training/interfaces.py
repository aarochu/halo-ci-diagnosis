"""Contracts between training (this package) and the teammate-owned data / sandbox / grader.

Nothing here imports Halo or SWE-bench. See docs/TRAINING.md for the hand-off checklist.
"""

from __future__ import annotations

import importlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

# Dataset columns besides ``prompt`` (= the issue text). Halo hands these to the environment as ``context``
# (``context_fields`` in the run config); the model only ever sees ``prompt``.
CONTEXT_FIELDS = ("case_id", "repo", "base_commit", "env_ref", "grader_ref")

_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")


@dataclass(frozen=True)
class TrainingCase:
    case_id: str  # unique, stable; the ONLY identifier the grader receives
    issue_text: str  # shown to the agent
    repo: str  # e.g. "owner/name" or a clone URL the provisioner understands
    base_commit: str  # the workspace starts here; the submitted patch is `git diff <base_commit>`
    env_ref: str  # opaque to training: image tag / setup-spec id the provisioner resolves
    grader_ref: str  # opaque to training: the grader's own pointer to protected tests / reference

    def to_row(self) -> dict[str, str]:
        """One JSONL dataset row: ``prompt`` plus the context columns."""
        return {
            "prompt": self.issue_text,
            "case_id": self.case_id,
            "repo": self.repo,
            "base_commit": self.base_commit,
            "env_ref": self.env_ref,
            "grader_ref": self.grader_ref,
        }


def case_from_row(row: Mapping[str, Any]) -> TrainingCase:
    """Validate one dataset row (or a Halo ``context`` plus ``prompt``); raises ValueError naming the problem."""
    values: dict[str, str] = {}
    for column, field_name in (("prompt", "issue_text"), *((c, c) for c in CONTEXT_FIELDS)):
        value = row.get(column)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"case {row.get('case_id')!r}: column {column!r} must be a non-empty string")
        values[field_name] = value
    if not _COMMIT.match(values["base_commit"]):
        raise ValueError(f"case {values['case_id']!r}: base_commit must be a lowercase hex commit id")
    return TrainingCase(**values)


# Columns that would carry reference fixes / protected tests. Halo prunes unlisted columns before the agent sees
# anything, but a manifest that contains them is refused anyway (defense in depth).
FORBIDDEN_COLUMNS = frozenset(
    {"patch", "gold_patch", "reference_patch", "fix", "test_patch", "tests", "fail_to_pass", "pass_to_pass"}
)


def scan_cases(path: str | Path) -> tuple[list[TrainingCase], list[tuple[int, str]]]:
    """Stream a JSONL dataset. Returns (valid cases, [(line number, problem)]); nothing is dropped silently."""
    cases: list[TrainingCase] = []
    errors: list[tuple[int, str]] = []
    seen: dict[str, int] = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("row is not a JSON object")
                bad = FORBIDDEN_COLUMNS & {str(k).lower() for k in row}
                if bad:
                    raise ValueError(f"row carries grading material columns {sorted(bad)}")
                case = case_from_row(row)
                for secret in (case.grader_ref, case.env_ref):
                    if secret in case.issue_text:
                        raise ValueError("issue text contains the grader/env reference")
                if case.case_id in seen:
                    raise ValueError(f"duplicate case_id (first on line {seen[case.case_id]})")
            except ValueError as exc:  # JSONDecodeError is a ValueError
                errors.append((number, str(exc)))
                continue
            seen[case.case_id] = number
            cases.append(case)
    return cases, errors


def load_cases(path: str | Path) -> list[TrainingCase]:
    """Strict load: any invalid row, duplicate id or empty file raises, listing up to 5 problems with line numbers."""
    cases, errors = scan_cases(path)
    if errors:
        shown = "; ".join(f"line {n}: {msg}" for n, msg in errors[:5])
        raise ValueError(f"{path}: {len(errors)} invalid row(s): {shown}")
    if not cases:
        raise ValueError(f"{path}: no cases")
    return cases


def load_id_manifest(path: str | Path) -> set[str]:
    """Case ids from a split manifest: a JSON list of ids/objects, or JSONL of ids/objects with ``case_id``."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        items = json.loads(text)
        if isinstance(items, dict):
            items = items.get("case_ids", items.get("ids"))
        if not isinstance(items, list):
            raise ValueError
    except ValueError:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    ids = {x if isinstance(x, str) else x.get("case_id") for x in items}
    if not ids or None in ids:
        raise ValueError(f"{path}: not a usable case-id manifest")
    return ids


def assert_disjoint(train: list[TrainingCase], heldout_ids: set[str]) -> None:
    overlap = sorted({c.case_id for c in train} & heldout_ids)
    if overlap:
        raise ValueError(f"{len(overlap)} held-out case(s) are in the training set, e.g. {overlap[:5]}")


# --------------------------------------------------------------------------------------------- grader side


@dataclass(frozen=True)
class GraderVerdict:
    """The grader's answer about a patch that it actually evaluated."""

    passed: bool
    detail: str = ""
    # Reward for a FAILED verdict, in [0, 1): a grader may credit part of the task (e.g. the right root cause with
    # weak evidence). Ignored when passed; 0.0 = plain failure. A pass always out-earns any partial credit.
    partial_credit: float = 0.0
    # What the verdict was made of, for logging only (never the reward): e.g. {"cause_match": 1.0,
    # "evidence_supports": 0.0}. Values are numbers so training can average them into rates.
    components: Mapping[str, float] = field(default_factory=dict)


class GraderError(RuntimeError):
    """The grader could not produce a verdict (outage, timeout, patch could not be evaluated for infra reasons).

    Anything raised by a grader is treated the same way: never as a failed attempt."""


class PatchGrader(Protocol):
    """Teammate-owned. Receives ONLY the case id and the submitted unified git diff.

    It applies the patch to a clean copy, runs protected tests that never enter the agent workspace, and returns a
    verdict. Credentials and reference fixes stay on its side.
    """

    def grade(self, case_id: str, patch: str) -> GraderVerdict: ...


class WorkspaceProvisioner(Protocol):
    """Teammate-owned. Prepares the agent's sandbox session for one case.

    Put the repository checked out at ``case.base_commit`` at the session's working-directory root. Never place
    reference fixes, protected tests, grader credentials or ``case.grader_ref`` in the session. Raise on failure.
    """

    def provision(self, session: Any, case: TrainingCase) -> None: ...


@dataclass(frozen=True)
class TrainingBackend:
    provisioner: WorkspaceProvisioner
    grader: PatchGrader
    # Optional Halo ``SandboxExecutor`` (halo.environments.sandbox.base). None = Halo builds one from
    # ``environment_kwargs.sandbox_backend``.
    sandbox: Any = None


def load_backend(spec: str) -> TrainingBackend:
    """``"package.module:factory"`` -> ``factory()``, which must return a TrainingBackend."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError(f"backend must look like 'package.module:factory', got {spec!r}")
    backend = getattr(importlib.import_module(module_name), attr)()
    if not isinstance(backend, TrainingBackend):
        raise TypeError(f"{spec} returned {type(backend).__name__}, expected TrainingBackend")
    return backend
