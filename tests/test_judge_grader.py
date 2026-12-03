import json
import urllib.error

import pytest

from repair_training.ci_dataset import EvidenceStore
from repair_training.diagnosis import parse_submission, submit_diagnosis
from repair_training.interfaces import GraderError
from repair_training.judge_grader import JudgeGrader, build
from test_ci_diagnosis import CFG, SECRET_DIAGNOSIS, USAGE, _case, bundle_dir, stub_agent  # noqa: F401


class FakeJudge:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, url, headers, body, timeout):
        self.calls.append(body)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"choices": [{"message": {"content": reply}}]}


def verdict(matches=True, supports=True):
    return json.dumps({"root_cause_matches": matches, "evidence_supports": supports, "reason": "r"})


def grader(bundle_dir, judge, **kw):
    return JudgeGrader(bundle_dir, "test-key", post=judge, sleep=lambda s: None, **kw)


def good_submission(bundle_dir):
    case = _case(bundle_dir)
    return case, parse_submission(stub_agent(case, EvidenceStore(bundle_dir, case)))


def test_pass_needs_matching_cause_and_supporting_evidence(bundle_dir):
    case, sub = good_submission(bundle_dir)
    judge = FakeJudge(verdict(), verdict(matches=False), verdict(supports=False))
    g = grader(bundle_dir, judge)
    assert g.grade_diagnosis(case.case_id, sub).passed
    assert not g.grade_diagnosis(case.case_id, sub).passed
    assert not g.grade_diagnosis(case.case_id, sub).passed
    prompt = judge.calls[0]["messages"][1]["content"]
    # the judge sees the reviewed target, the submission and the cited lines (the target comes from the bundle)
    assert SECRET_DIAGNOSIS in prompt and sub.root_cause in prompt and "<excerpts>" in prompt
    assert judge.calls[0]["temperature"] == 0


def test_broad_citations_fail_without_a_judge_call(bundle_dir):
    case, sub = good_submission(bundle_dir)
    judge = FakeJudge()
    v = grader(bundle_dir, judge, max_cited_lines=0).grade_diagnosis(case.case_id, sub)
    assert not v.passed and "not specific" in v.detail and not judge.calls


def test_transient_errors_retry_then_raise_grader_error(bundle_dir):
    case, sub = good_submission(bundle_dir)
    busy = urllib.error.HTTPError("u", 429, "busy", {}, None)
    assert grader(bundle_dir, FakeJudge(busy, "not json", verdict())).grade_diagnosis(case.case_id, sub).passed
    with pytest.raises(GraderError, match="no verdict"):
        grader(bundle_dir, FakeJudge(*["{}"] * 4)).grade_diagnosis(case.case_id, sub)
    with pytest.raises(GraderError, match="HTTP 401"):
        grader(bundle_dir, FakeJudge(urllib.error.HTTPError("u", 401, "auth", {}, None))).grade_diagnosis(
            case.case_id, sub)


def test_grader_errors_make_the_episode_invalid_not_zero(bundle_dir):
    case, _ = good_submission(bundle_dir)
    store = EvidenceStore(bundle_dir, case)
    scored = submit_diagnosis(case, stub_agent(case, store), store.inspected, USAGE,
                              grader(bundle_dir, FakeJudge(*["oops"] * 4)), CFG)
    assert scored.status == "error"


def test_unknown_case_and_missing_key_refuse(bundle_dir, monkeypatch):
    _, sub = good_submission(bundle_dir)
    with pytest.raises(GraderError, match="no reviewed diagnosis"):
        grader(bundle_dir, FakeJudge()).grade_diagnosis("nope", sub)
    for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CI_DATASET_ROOT", str(bundle_dir))
    with pytest.raises(GraderError, match="key is empty"):
        build()


def test_build_reads_settings_from_the_environment(bundle_dir, monkeypatch):
    monkeypatch.setenv("CI_DATASET_ROOT", str(bundle_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("DIAGNOSIS_JUDGE_MODEL", "some/model")
    monkeypatch.setenv("DIAGNOSIS_MAX_CITED_LINES", "50")
    g = build().grader
    assert g.model == "some/model" and g.max_cited_lines == 50 and "openrouter" in g.url


def test_right_cause_with_weak_evidence_earns_partial_credit(bundle_dir):
    from repair_training.reward import COST_AWARE, RewardConfig

    case, _ = good_submission(bundle_dir)
    store = EvidenceStore(bundle_dir, case)
    reply = stub_agent(case, store)
    rewards = []
    for judged in (verdict(), verdict(supports=False), verdict(matches=False), verdict(matches=False, supports=False)):
        scored = submit_diagnosis(case, reply, store.inspected, USAGE, grader(bundle_dir, FakeJudge(judged)),
                                  RewardConfig(mode=COST_AWARE))
        rewards.append((scored.passed, scored.reward.objective, scored.reward.efficiency_bonus))
    assert rewards[0][:2] == (True, 1.0) and rewards[0][2] > 0  # full pass, bonus on top
    assert rewards[1] == (False, 0.5, 0.0)  # right cause, weak evidence: partial, never a bonus
    assert rewards[2] == rewards[3] == (False, 0.1, 0.0)  # wrong cause: only the answer credit, whatever the evidence


def test_malformed_partial_credit_is_an_error_not_a_reward(bundle_dir):
    from repair_training.interfaces import GraderVerdict

    case, _ = good_submission(bundle_dir)
    store = EvidenceStore(bundle_dir, case)

    class Bad:
        def __init__(self, credit):
            self.credit = credit

        def grade_diagnosis(self, case_id, submission):
            return GraderVerdict(False, "x", partial_credit=self.credit)

    for credit in (1.0, -0.1, True, "0.5"):
        scored = submit_diagnosis(case, stub_agent(case, store), store.inspected, USAGE, Bad(credit), CFG)
        assert scored.status == "error", credit
    with pytest.raises(ValueError):
        JudgeGrader(bundle_dir, "k", partial_credit=1.0)
    with pytest.raises(ValueError):
        JudgeGrader(bundle_dir, "k", answer_credit=0.6)  # must not out-earn the right cause


def test_broad_citations_and_unanswered_episodes_earn_nothing(bundle_dir):
    from repair_training.reward import RewardConfig

    case, sub = good_submission(bundle_dir)
    v = grader(bundle_dir, FakeJudge(), max_cited_lines=0).grade_diagnosis(case.case_id, sub)
    assert v.partial_credit == 0.0  # "cite the whole log" is not an answer worth crediting
    store = EvidenceStore(bundle_dir, case)
    looped = submit_diagnosis(case, "still searching...", store.inspected, USAGE,
                              grader(bundle_dir, FakeJudge()), RewardConfig())
    assert looped.reward.total == 0.0  # no final JSON (ran out of turns): below any answer


def test_verdicts_carry_their_components_for_logging(bundle_dir):
    case, sub = good_submission(bundle_dir)
    v = grader(bundle_dir, FakeJudge(verdict(supports=False))).grade_diagnosis(case.case_id, sub)
    assert v.components == {"broad_citations": 0.0, "cause_match": 1.0, "evidence_supports": 0.0}
    broad = grader(bundle_dir, FakeJudge(), max_cited_lines=0).grade_diagnosis(case.case_id, sub)
    assert broad.components == {"broad_citations": 1.0}


def decomposed_verdict(matches=True, supports=True, honest=True, grounded=True):
    return json.dumps({"root_cause_matches": matches, "evidence_supports": supports,
                       "missing_information_ok": honest, "no_unsupported_claims": grounded, "reason": "r"})


def test_decomposed_rubric_adds_up_the_parts(bundle_dir):
    case, sub = good_submission(bundle_dir)
    expected = [  # (verdict fields, passed, partial credit)
        ((True, True, True, True), True, 0.0),
        ((True, True, True, False), False, 0.8),  # right and evidenced but hedged: not a pass
        ((True, False, True, True), False, 0.6),
        ((True, False, False, False), False, 0.5),
        ((False, True, True, True), False, 0.2),  # evidence for a wrong cause earns nothing
        ((False, False, False, False), False, 0.1),
    ]
    for fields, passed, credit in expected:
        judge = FakeJudge(decomposed_verdict(*fields))
        v = grader(bundle_dir, judge, rubric="decomposed").grade_diagnosis(case.case_id, sub)
        assert (v.passed, v.partial_credit) == (passed, credit), fields
        assert v.components["missing_information_ok"] == float(fields[2])
    assert "missing_information_ok" in judge.calls[0]["messages"][0]["content"]
    # a binary-shaped reply is not a decomposed verdict: retried, then an error (never a silent 0)
    with pytest.raises(GraderError, match="no verdict"):
        grader(bundle_dir, FakeJudge(*[verdict()] * 4), rubric="decomposed").grade_diagnosis(case.case_id, sub)
    with pytest.raises(ValueError):
        grader(bundle_dir, FakeJudge(), rubric="lenient")


def test_decomposed_backend_builds_and_binary_stays_the_default(bundle_dir, monkeypatch):
    from repair_training.diagnosis import load_diagnosis_backend
    monkeypatch.setenv("CI_DATASET_ROOT", str(bundle_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    assert load_diagnosis_backend("repair_training.judge_grader:build_decomposed").grader.rubric == "decomposed"
    assert load_diagnosis_backend("repair_training.judge_grader:build").grader.rubric == "binary"
