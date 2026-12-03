"""``submit_diagnosis``: how training submits a CI diagnosis for scoring. Pure Python, no Halo.

Mirrors ``scoring.submit_patch`` (same ``ScoredEpisode``, same reward modes) so both tasks share one reward contract:
- policy problems are failures (reward 0, a valid example, grader NOT called): unparseable reply, empty root cause, no
  citations, citing an asset outside the case allowlist, citing an asset the agent never opened, or a line range
  outside the cited file;
- anything that is not the policy's doing (grader outage/exception/malformed verdict) is ``status="error"`` and the
  episode must be marked invalid, never a zero-reward example.

The grader receives ONLY ``case_id`` and the ``DiagnosisSubmission`` (root cause, citations, missing information). It
holds the reviewed target on its own side; nothing about the target travels through training.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Protocol

from .ci_dataset import DiagnosisCase
from .interfaces import GraderVerdict
from .reward import RewardConfig, Usage, compute_reward
from .scoring import ScoredEpisode

MAX_ROOT_CAUSE_CHARS = 4_000
MAX_CITATIONS = 20


@dataclass(frozen=True)
class Citation:
    asset_id: str
    first_line: int  # 1-based, inclusive
    last_line: int


@dataclass(frozen=True)
class DiagnosisSubmission:
    root_cause: str
    citations: tuple[Citation, ...]
    missing_information: tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {"root_cause": self.root_cause,
                "citations": [{"asset_id": c.asset_id, "lines": [c.first_line, c.last_line]} for c in self.citations],
                "missing_information": list(self.missing_information)}


class DiagnosisGrader(Protocol):
    """Teammate-owned. Compares the submission with the reviewed diagnosis for ``case_id`` (which it loads itself from
    supervision) and checks the citations support it. Raise (GraderError or anything) if no verdict is possible."""

    def grade_diagnosis(self, case_id: str, submission: DiagnosisSubmission) -> GraderVerdict: ...


@dataclass(frozen=True)
class DiagnosisBackend:
    grader: DiagnosisGrader
    # Optional Halo ``SandboxExecutor``; None = Halo builds one from ``environment_kwargs.sandbox_backend``.
    # No provisioner: training writes the allowlisted evidence into the session itself.
    sandbox: Any = None


def load_diagnosis_backend(spec: str) -> DiagnosisBackend:
    """``"package.module:factory"`` -> ``factory()``, which must return a DiagnosisBackend."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError(f"backend must look like 'package.module:factory', got {spec!r}")
    backend = getattr(importlib.import_module(module_name), attr)()
    if not isinstance(backend, DiagnosisBackend):
        raise TypeError(f"{spec} returned {type(backend).__name__}, expected DiagnosisBackend")
    return backend


def parse_submission(reply: str) -> DiagnosisSubmission:
    """The last top-level JSON object in the agent's final reply (fenced or bare). Raises ValueError if absent."""
    decoder, data, i = json.JSONDecoder(), None, 0
    text = reply or ""
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(obj, dict):
            data = obj
        i = end
    if data is None:
        raise ValueError("no JSON object in the final reply")
    root_cause = data.get("root_cause")
    if not isinstance(root_cause, str):
        raise ValueError("root_cause must be a string")
    raw_citations = data.get("citations", [])
    if not isinstance(raw_citations, list):
        raise ValueError("citations must be a list")
    citations = []
    for c in raw_citations:
        lines = c.get("lines") if isinstance(c, dict) else None
        if not (isinstance(c, dict) and isinstance(c.get("asset_id"), str) and isinstance(lines, list)
                and len(lines) == 2 and all(isinstance(n, int) and not isinstance(n, bool) for n in lines)):
            raise ValueError(f"malformed citation: {c!r}")
        citations.append(Citation(c["asset_id"], lines[0], lines[1]))
    missing = data.get("missing_information", [])
    if not isinstance(missing, list) or not all(isinstance(m, str) for m in missing):
        raise ValueError("missing_information must be a list of strings")
    return DiagnosisSubmission(root_cause, tuple(citations), tuple(missing))


def canonical_citations(case: DiagnosisCase, submission: DiagnosisSubmission) -> DiagnosisSubmission:
    """Map citations that name an evidence file by its workspace path (``evidence/<name>.txt``, ``<name>.txt`` or the bare ``<name>``) to
    that file's asset id. Each workspace name is derived from exactly one asset id, so this never widens what may be
    cited; anything else is left as written for ``citation_problem`` to judge."""
    alias = {}
    for a in case.evidence:
        alias[a.workspace_name] = alias[f"evidence/{a.workspace_name}"] = a.asset_id
        alias[a.workspace_name.removesuffix(".txt")] = a.asset_id  # diag-v5 smoke: cited "log-failed-<h>"
    fixed = tuple(Citation(alias.get(c.asset_id.strip().removeprefix("./"), c.asset_id), c.first_line, c.last_line)
                  for c in submission.citations)
    if fixed == submission.citations:
        return submission
    return DiagnosisSubmission(submission.root_cause, fixed, submission.missing_information)


def citation_problem(case: DiagnosisCase, submission: DiagnosisSubmission, inspected: Iterable[str]) -> str | None:
    """Why the submission is a policy failure before grading, or None if it may go to the grader."""
    if not submission.root_cause.strip():
        return "empty root cause"
    if len(submission.root_cause) > MAX_ROOT_CAUSE_CHARS:
        return f"root cause longer than {MAX_ROOT_CAUSE_CHARS} characters"
    if not submission.citations:
        return "no citations"
    if len(submission.citations) > MAX_CITATIONS:
        return f"more than {MAX_CITATIONS} citations"
    seen = set(inspected)
    by_id = {a.asset_id: a for a in case.evidence}
    for c in submission.citations:
        asset = by_id.get(c.asset_id)
        if asset is None:
            return f"cited {c.asset_id!r}, which is not evidence for this case"
        if c.asset_id not in seen:
            return f"cited {c.asset_id!r} without inspecting it"
        if not 1 <= c.first_line <= c.last_line <= asset.lines:
            return f"citation lines {c.first_line}-{c.last_line} outside {c.asset_id} (1-{asset.lines})"
    return None


def submit_diagnosis(case: DiagnosisCase, reply_or_submission: str | DiagnosisSubmission, inspected: Iterable[str],
                     usage: Usage, grader: DiagnosisGrader, cfg: RewardConfig) -> ScoredEpisode:
    try:
        submission = reply_or_submission if isinstance(reply_or_submission, DiagnosisSubmission) \
            else parse_submission(reply_or_submission)
    except ValueError as exc:
        return _scored(False, usage, cfg, f"unparseable submission (grader not called): {exc}", outcome=UNPARSEABLE)
    submission = canonical_citations(case, submission)
    problem = citation_problem(case, submission, inspected)
    if problem:
        return _scored(False, usage, cfg, f"{problem} (grader not called)", outcome=INVALID_CITATION)
    try:
        verdict = grader.grade_diagnosis(case.case_id, submission)
    except Exception as exc:  # no verdict was produced: not the policy's doing
        return ScoredEpisode("error", None, None, usage, error=f"grader error: {type(exc).__name__}: {exc}",
                             outcome=GRADER_ERROR)
    credit = getattr(verdict, "partial_credit", None)
    if not isinstance(verdict, GraderVerdict) or not isinstance(verdict.passed, bool) \
            or isinstance(credit, bool) or not isinstance(credit, (int, float)) or not 0.0 <= credit < 1.0:
        return ScoredEpisode("error", None, None, usage, error=f"grader returned a malformed verdict: {verdict!r}",
                             outcome=GRADER_ERROR)
    components = {str(k): float(v) for k, v in dict(verdict.components).items()
                  if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return _scored(verdict.passed, usage, cfg, verdict.detail, 0.0 if verdict.passed else float(credit),
                   outcome=GRADED, components=components)


def _scored(passed: bool, usage: Usage, cfg: RewardConfig, detail: str, partial_credit: float = 0.0, *,
            outcome: str = "", components: dict[str, float] | None = None) -> ScoredEpisode:
    return ScoredEpisode("scored", passed, compute_reward(passed, usage, cfg, partial_credit), usage, detail=detail,
                         outcome=outcome, components=dict(components or {}))


# How a diagnosis episode ended. Logged as rates (each episode adds 1.0 to exactly one), never rewarded.
NO_ANSWER, UNPARSEABLE, INVALID_CITATION, GRADED, GRADER_ERROR = (
    "no_answer", "unparseable", "invalid_citation", "graded", "grader_error")
OUTCOMES = (NO_ANSWER, UNPARSEABLE, INVALID_CITATION, GRADED, GRADER_ERROR)


def diagnosis_metrics(record: dict | None) -> dict[str, float]:
    """Per-episode training metrics from a ScoredEpisode record (None = the episode never gave a final reply).
    Every outcome key is always present (0.0 or 1.0), so their means are rates over all episodes; the grader's
    components are present only on graded episodes, so their means are rates over graded episodes."""
    if record is None:
        outcome = NO_ANSWER
    else:
        outcome = record.get("outcome") or (GRADER_ERROR if record.get("status") == "error" else GRADED)
    metrics = {f"diagnosis/outcome_{name}": float(name == outcome) for name in OUTCOMES}
    for name, value in ((record or {}).get("components") or {}).items():
        metrics[f"diagnosis/{name}"] = float(value)
    return metrics
