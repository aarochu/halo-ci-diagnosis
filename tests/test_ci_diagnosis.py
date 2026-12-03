"""CI diagnosis adapter checks. STUB GRADER AND STUB AGENT ONLY: nothing here is a Halo rollout or a real grader.

Two tiers:
- always-on: a tiny synthetic bundle in Allan's format is generated into tmp_path (never stored in the repo);
- LOCAL INTEGRATION CHECK on the real handoff: set CI_DATASET_DIR to the unzipped ci-dataset-pipeline directory.
  Skipped otherwise (the dataset is not committed).
Run:  python -m pytest tests -q            (CI_DATASET_DIR=... to include the real-data milestone)
"""

import gzip
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from repair_training.ci_dataset import (
    DatasetError,
    EvidenceDenied,
    EvidenceStore,
    case_from_diagnosis_row,
    counts,
    export,
    inspected_from_commands,
    load_bundle,
    select_cases,
)
from repair_training.diagnosis import Citation, DiagnosisSubmission, parse_submission, submit_diagnosis
from repair_training.interfaces import GraderError, GraderVerdict
from repair_training.reward import COST_AWARE, REPAIR, RewardConfig, Usage

USAGE = Usage(10_000, 1_000, 4)
CFG = RewardConfig(mode=REPAIR)
SECRET_DIAGNOSIS = "SECRET-TARGET: the widget import is missing from Foo.java"
SECRET_DIFF = b"diff --git a/Foo.java b/Foo.java\n+import SECRET_RECOVERY_LINE;\n"


@dataclass
class StubDiagnosisGrader:
    """Test-only stand-in for the teammate's diagnosis grader. Records exactly what it receives."""

    verdict: object = field(default_factory=lambda: GraderVerdict(True, "stub: accepted"))
    calls: list = field(default_factory=list)

    def grade_diagnosis(self, case_id, submission):
        self.calls.append((case_id, submission))
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


def stub_agent(case, store):
    """Test-only stand-in for a rollout: opens the failed log, cites the error lines it actually saw."""
    log = next(a for a in case.evidence if a.type == "log" and a.stage == "failed")
    lines = store.read(log.asset_id).splitlines()
    hits = [n for n, line in enumerate(lines, 1) if re.search(r"\[ERROR\]|error:|Error", line)] or [len(lines)]
    reply = json.dumps({"root_cause": "The build fails at the first reported compiler/test error shown in the log.",
                        "citations": [{"asset_id": log.asset_id, "lines": [hits[0], hits[min(3, len(hits) - 1)]]}],
                        "missing_information": ["the recovered revision is not available to the agent"]})
    return f"Done.\n```json\n{reply}\n```"


# ------------------------------------------------------------------------------- synthetic bundle (tmp_path only)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def make_bundle(root: Path, incidents_spec):
    """Write a minimal bundle in the handoff's format: contract/manifest/provenance digests, shards, gz assets."""
    (root / "data").mkdir(parents=True)
    contract = {"required": ["incident_id", "repository", "source", "revisions", "assets", "signals",
                             "evidence_level", "quality_flags", "license_ref"],
                "excluded_eval_repositories": ["django/django"]}
    (root / "contract.json").write_text(json.dumps(contract))

    def put(raw):
        gz = gzip.compress(raw, mtime=0)
        rel = f"assets/{_sha(gz)[:2]}/{_sha(gz)}"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(gz)
        return rel, _sha(gz)

    shards = {k: [] for k in ("incidents", "failed_observations", "healthy_controls", "uncertainty_views",
                              "supervision")}
    for spec in incidents_spec:
        iid, level, diagnosis = spec["id"], spec["level"], spec.get("diagnosis")
        assets = []
        for kind, stage, vis, raw in [("log", "failed", "observation", b"step 1\n[ERROR] boom " + iid.encode()),
                                      ("job_config", "failed", "observation", b'{"script": "build"}'),
                                      ("log", "recovered", "supervisor_only", b"BUILD SUCCESS " + iid.encode()),
                                      ("job_config", "recovered", "supervisor_only", b'{"script": "build2"}'),
                                      ("recovery_diff", "recovered", "supervisor_only", SECRET_DIFF + iid.encode())]:
            rel, digest = put(raw)
            assets.append({"id": f"{kind}:{stage}:{digest[:12]}", "type": kind, "stage": stage, "visibility": vis,
                           "path": rel, "sha256": digest, "encoding": "gzip"})
        shards["incidents"].append({
            "incident_id": iid, "repository": spec.get("repo", f"org/{iid}"), "source": {}, "revisions": [],
            "assets": assets, "signals": [], "evidence_level": level, "quality_flags": [], "license_ref": "x",
            "diagnosis": diagnosis, "dedup_group": _sha(iid.encode()),
            "trusted_diagnosis_target_available": diagnosis is not None})
        allowed = spec.get("allow") or [a["id"] for a in assets if a["visibility"] == "observation"]
        if spec.get("allow_recovery_diff"):
            allowed = allowed + [assets[4]["id"]]
        shards["failed_observations"].append({"incident_id": iid, "view": "failed", "available_asset_ids": allowed,
                                              "past_evidence_asset_ids": [], "instruction": "Diagnose the CI job."})
        shards["healthy_controls"].append({"incident_id": iid, "view": "recovered_control",
                                           "available_asset_ids": [assets[2]["id"], assets[3]["id"]]})
        shards["supervision"].append({"incident_id": iid, "view": "recovered_control",
                                      "target_type": "upstream_passed_job_outcome", "value": "passed"})
        if diagnosis is not None:
            shards["supervision"].append({"incident_id": iid, "view": "failed", "target_type": "reviewed_diagnosis",
                                          "diagnosis": diagnosis})
    files = {}
    for name, rows in shards.items():
        path = root / "data" / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        files[f"data/{name}.jsonl"] = {"sha256": _sha(path.read_bytes())}
    (root / "provenance.json").write_text("{}")
    manifest = {"contract_sha256": _sha((root / "contract.json").read_bytes()),
                "provenance_sha256": _sha((root / "provenance.json").read_bytes()), "files": files,
                "dataset_fingerprint": _sha("".join(json.dumps(r, sort_keys=True)
                                                    for r in shards["incidents"]).encode()),
                "counts": {}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


REVIEWED = {"summary": SECRET_DIAGNOSIS, "scope": "test", "local_full_ci_replayed": False}


@pytest.fixture
def bundle_dir(tmp_path):
    return make_bundle(tmp_path / "bundle", [
        {"id": "a-reviewed", "level": "cause_reviewed", "diagnosis": REVIEWED},
        {"id": "b-signal", "level": "signal_only"},
        {"id": "c-null-reviewed", "level": "cause_reviewed"},  # claims review but diagnosis is null
        {"id": "d-eval", "level": "cause_reviewed", "diagnosis": REVIEWED, "repo": "django/django"},
    ])


def _case(bundle_dir):
    eligible, _ = select_cases(load_bundle(bundle_dir))
    return eligible[0]


# ------------------------------------------------------------------------------- always-on (synthetic bundle)


def test_eligibility_and_rejection_reasons(bundle_dir):
    eligible, rejected = select_cases(load_bundle(bundle_dir))
    assert [c.case_id for c in eligible] == ["a-reviewed"]
    reasons = {r["incident_id"]: r["reason"].split(":")[0] for r in rejected}
    assert reasons == {"b-signal": "not_cause_reviewed", "c-null-reviewed": "null_diagnosis",
                       "d-eval": "eval_repository"}


def test_allowlist_resolves_and_grader_only_assets_are_denied(bundle_dir):
    bundle = load_bundle(bundle_dir)
    case = _case(bundle_dir)
    assert {(a.type, a.stage) for a in case.evidence} == {("log", "failed"), ("job_config", "failed")}
    store = EvidenceStore(bundle_dir, case)
    assert "[ERROR] boom" in store.read(next(a.asset_id for a in case.evidence if a.type == "log"))
    denied = [a["id"] for a in bundle.incidents["a-reviewed"]["assets"] if a["visibility"] == "supervisor_only"]
    assert len(denied) == 3
    for asset_id in denied:
        with pytest.raises(EvidenceDenied):
            store.read(asset_id)
    other_case_log = bundle.incidents["b-signal"]["assets"][0]["id"]  # another incident's evidence is denied too
    with pytest.raises(EvidenceDenied):
        store.read(other_case_log)


def test_view_that_lists_future_evidence_is_rejected_not_exported(tmp_path):
    root = make_bundle(tmp_path / "b", [{"id": "x", "level": "cause_reviewed", "diagnosis": REVIEWED,
                                         "allow_recovery_diff": True}])
    eligible, rejected = select_cases(load_bundle(root))
    assert not eligible and rejected[0]["reason"].startswith("evidence_boundary_violation")


def test_tampered_shard_is_fatal(bundle_dir):
    (bundle_dir / "data/supervision.jsonl").write_text("{}\n")
    with pytest.raises(DatasetError, match="shard digest"):
        load_bundle(bundle_dir)


def test_tampered_asset_is_rejected_with_reason(tmp_path):
    root = make_bundle(tmp_path / "b", [{"id": "x", "level": "cause_reviewed", "diagnosis": REVIEWED}])
    row = json.loads((root / "data/incidents.jsonl").read_text())
    (root / row["assets"][0]["path"]).write_bytes(gzip.compress(b"tampered"))
    _, rejected = select_cases(load_bundle(root))
    assert rejected[0]["reason"].startswith("evidence_digest_mismatch")


def test_heldout_takes_its_repository_group_with_it(tmp_path):
    root = make_bundle(tmp_path / "b", [
        {"id": "h1", "level": "cause_reviewed", "diagnosis": REVIEWED, "repo": "org/shared"},
        {"id": "t1", "level": "cause_reviewed", "diagnosis": REVIEWED, "repo": "org/shared"},
        {"id": "t2", "level": "cause_reviewed", "diagnosis": REVIEWED, "repo": "org/other"},
    ])
    eligible, rejected = select_cases(load_bundle(root), {"h1"})
    assert [c.case_id for c in eligible] == ["t2"]
    assert {r["incident_id"]: r["reason"].split(":")[0] for r in rejected} == {"h1": "heldout", "t1": "heldout_group"}
    with pytest.raises(DatasetError, match="unknown"):
        select_cases(load_bundle(root), {"nope"})


def test_exported_row_and_workspace_carry_no_supervision(bundle_dir, tmp_path):
    case = _case(bundle_dir)
    row = case.to_row()
    blob = json.dumps(row)
    assert SECRET_DIAGNOSIS not in blob and ":recovered:" not in blob and "recovery_diff" not in blob
    assert case_from_diagnosis_row(row) == case  # round-trips through Halo-style context
    files = EvidenceStore(bundle_dir, case).materialize(tmp_path / "ws")
    workspace = b"".join(p.read_bytes() for p in (tmp_path / "ws").rglob("*") if p.is_file())
    assert len(files) == 2 and b"SECRET_RECOVERY_LINE" not in workspace and b"SECRET-TARGET" not in workspace
    out = export([case], tmp_path / "exp", {"label": "t"})
    assert SECRET_DIAGNOSIS not in out.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        export([case], tmp_path / "exp", {})


def test_submission_reaches_grader_with_citations(bundle_dir):
    case = _case(bundle_dir)
    store = EvidenceStore(bundle_dir, case)
    grader = StubDiagnosisGrader()
    scored = submit_diagnosis(case, stub_agent(case, store), store.inspected, USAGE, grader, CFG)
    assert scored.status == "scored" and scored.passed and scored.reward.total == 1.0
    (case_id, submission), = grader.calls
    assert case_id == "a-reviewed" and submission.citations[0].asset_id in store.inspected


@pytest.mark.parametrize("prefix,suffix", [("evidence/", ""), ("./evidence/", ""), ("", ""), ("", "stem")])
def test_citing_the_workspace_path_counts_as_the_asset(bundle_dir, prefix, suffix):
    # Eval run diag-eval-3: the policy cited "evidence/log-failed-<h>.txt" instead of "log:failed:<h>" every time.
    case = _case(bundle_dir)
    store = EvidenceStore(bundle_dir, case)
    good = parse_submission(stub_agent(case, store))
    asset = next(a for a in case.evidence if a.asset_id == good.citations[0].asset_id)
    by_path = DiagnosisSubmission(good.root_cause, (Citation(prefix + (asset.workspace_name.removesuffix(".txt") if suffix else asset.workspace_name), 1, 1),))
    grader = StubDiagnosisGrader()
    scored = submit_diagnosis(case, by_path, store.inspected, USAGE, grader, CFG)
    assert scored.passed, scored.detail
    (_, sent), = grader.calls
    assert sent.citations[0].asset_id == asset.asset_id  # the grader sees the canonical id


def test_unknown_path_is_still_not_evidence(bundle_dir):
    case = _case(bundle_dir)
    store = EvidenceStore(bundle_dir, case)
    good = parse_submission(stub_agent(case, store))
    bad = DiagnosisSubmission(good.root_cause, (Citation("evidence/recovery_diff-recovered-abc.txt", 1, 1),))
    scored = submit_diagnosis(case, bad, store.inspected, USAGE, StubDiagnosisGrader(), CFG)
    assert scored.passed is False and "not evidence" in scored.detail


@pytest.mark.parametrize("mutate,expect", [
    (lambda s, c: DiagnosisSubmission("", s.citations), "empty root cause"),
    (lambda s, c: DiagnosisSubmission(s.root_cause, ()), "no citations"),
    (lambda s, c: DiagnosisSubmission(s.root_cause, (Citation("recovery_diff:recovered:abc", 1, 1),)),
     "not evidence"),
    (lambda s, c: DiagnosisSubmission(s.root_cause, (Citation(c.evidence[1].asset_id, 1, 1),)),
     "without inspecting"),
    (lambda s, c: DiagnosisSubmission(s.root_cause, (Citation(c.evidence[0].asset_id, 1, 999),)), "outside"),
])
def test_bad_citations_fail_without_calling_the_grader(bundle_dir, mutate, expect):
    case = _case(bundle_dir)
    store = EvidenceStore(bundle_dir, case)
    good = parse_submission(stub_agent(case, store))
    grader = StubDiagnosisGrader()
    scored = submit_diagnosis(case, mutate(good, case), store.inspected, USAGE, grader,
                              RewardConfig(mode=COST_AWARE))
    assert scored.status == "scored" and scored.passed is False and expect in scored.detail
    assert scored.reward.total == 0.0 and not grader.calls


@pytest.mark.parametrize("failure", [GraderError("timeout"), RuntimeError("x"), "not-a-verdict"])
def test_grader_errors_are_invalid_not_zero(bundle_dir, failure):
    case = _case(bundle_dir)
    store = EvidenceStore(bundle_dir, case)
    scored = submit_diagnosis(case, stub_agent(case, store), store.inspected, USAGE, StubDiagnosisGrader(failure), CFG)
    assert scored.status == "error" and scored.grade_fields()[2]


def test_unparseable_reply_is_a_failure_and_commands_count_as_inspection(bundle_dir):
    case = _case(bundle_dir)
    assert submit_diagnosis(case, "I think it is broken", [], USAGE, StubDiagnosisGrader(), CFG).passed is False
    log = case.evidence[0]
    assert inspected_from_commands(case, [f"sed -n 1,40p evidence/{log.workspace_name}", "ls evidence/"]) == {
        log.asset_id}


# ------------------------------------------------------------------------------- LOCAL INTEGRATION CHECK (real data)

REAL = os.environ.get("CI_DATASET_DIR")
real = pytest.mark.skipif(not REAL, reason="set CI_DATASET_DIR to the unzipped ci-dataset-pipeline bundle")


@real
def test_real_bundle_counts_match_manifest():
    c = counts(load_bundle(REAL))
    assert c["matches_manifest"] and c["distinct_incidents"] == 1000 and c["failed_views"] == 1000
    assert c["evidence_levels"] == {"cause_reviewed": 49, "incomplete_context": 281, "signal_only": 670}
    assert c["healthy_controls"] == 1000 and c["derived_uncertainty_views"] == 214


@real
def test_real_pilot_case_local_integration(tmp_path):
    """MILESTONE (local integration check, stub grader): one reviewed incident, correct evidence boundary, one
    diagnosis submission scored."""
    bundle = load_bundle(REAL)
    eligible, rejected = select_cases(bundle)
    case = eligible[0]
    incident = bundle.incidents[case.case_id]
    assert incident["evidence_level"] == "cause_reviewed" and incident["diagnosis"]

    store = EvidenceStore(REAL, case)
    hidden = [a for a in incident["assets"] if a["id"] not in case.allowed_ids]
    assert any(a["type"] == "recovery_diff" for a in hidden)
    for asset in hidden:  # every grader-only asset is denied
        with pytest.raises(EvidenceDenied):
            store.read(asset["id"])

    row = case.to_row()  # nothing grader-side in what the agent / Halo context gets
    summary = incident["diagnosis"]["summary"]
    assert summary not in json.dumps(row)
    assert not any(a["id"] in json.dumps(row) for a in incident["assets"] if a["visibility"] == "supervisor_only")
    EvidenceStore(REAL, case).materialize(tmp_path / "ws")
    workspace = "".join(p.read_text(encoding="utf-8", errors="replace") for p in (tmp_path / "ws").rglob("*.txt"))
    assert summary not in workspace

    grader = StubDiagnosisGrader()
    scored = submit_diagnosis(case, stub_agent(case, store), store.inspected, USAGE, grader, CFG)
    (case_id, submission), = grader.calls
    assert case_id == case.case_id and submission.citations
    assert all(c.asset_id in case.allowed_ids and c.asset_id in store.inspected for c in submission.citations)
    assert scored.status == "scored" and scored.reward.total == 1.0  # stub verdict, not a real grade

    null_ids = [i for i, r in bundle.incidents.items() if r["diagnosis"] is None]
    assert len(null_ids) == 951 and not set(null_ids) & {c.case_id for c in eligible}
    assert {r["incident_id"] for r in rejected} == set(null_ids)


def test_prompt_says_to_cite_the_error_lines():
    # Held-out analysis of diag-v5: right-cause answers cited the end of the log, not the error lines they had found.
    import ast
    from pathlib import Path
    tree = ast.parse((Path(__file__).parents[1] / "repair_training" / "halo_env.py").read_text(encoding="utf-8"))
    prompt = next(node.value.value for node in tree.body if isinstance(node, ast.Assign)
                  and getattr(node.targets[0], "id", "") == "DIAGNOSIS_SYSTEM_PROMPT")
    assert "lines that show the error itself" in prompt and "not the end of the log" in prompt
