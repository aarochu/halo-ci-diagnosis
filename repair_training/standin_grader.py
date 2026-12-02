"""STAND-IN diagnosis grader for plumbing runs only. It does NOT judge the diagnosis.

By the time ``submit_diagnosis`` calls a grader, the citations have already passed every training-side check: each
names an allowlisted asset the agent actually opened, with lines in range. This grader passes every such submission,
so its "success" rate means "the episode ran end to end and produced a well-formed, evidence-backed submission",
nothing about whether the root cause is right. It exists so the Halo episode loop, the sandbox and the citation
checks can be exercised before the teammate's grader lands. Training launchers refuse it (runconfig.check_inputs).

    --backend repair_training.standin_grader:build
"""

from __future__ import annotations

from .diagnosis import DiagnosisBackend, DiagnosisSubmission
from .interfaces import GraderVerdict

DETAIL = "stand-in grader: citations valid and inspected; root cause NOT judged"


class CitationOnlyGrader:
    def grade_diagnosis(self, case_id: str, submission: DiagnosisSubmission) -> GraderVerdict:
        return GraderVerdict(True, DETAIL)


def build() -> DiagnosisBackend:
    return DiagnosisBackend(grader=CitationOnlyGrader())
