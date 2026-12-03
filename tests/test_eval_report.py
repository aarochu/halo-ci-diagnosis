import json

from repair_training.diagnosis import diagnosis_metrics, submit_diagnosis
from repair_training.eval_report import compare, episode_view, load_run, main, summarize
from repair_training.interfaces import GraderVerdict
from repair_training.ci_dataset import EvidenceStore
from test_ci_diagnosis import CFG, USAGE, _case, bundle_dir, stub_agent  # noqa: F401

REPLY = json.dumps({"root_cause": "missing import", "citations": [{"asset_id": "log:failed:a", "lines": [3, 9]}],
                    "missing_information": []})


def sample(reward, detail=None, *, passed=False, record=True, status="scored", **extra):
    info = {"final_response": REPLY}
    if record:
        info["diagnosis_score"] = {"status": status, "passed": passed, "detail": detail or "", **extra}
    return {"reward": reward, "trajectory": {"info": info}}


def judged(matches, supports):
    return f"judge m: root_cause_matches={matches} evidence_supports={supports}: reason"


def test_old_records_are_read_from_the_detail_text():
    assert episode_view(sample(0.5, judged(True, False)))["components"] == {
        "broad_citations": 0.0, "cause_match": 1.0, "evidence_supports": 0.0}
    assert episode_view(sample(0.0, "unparseable submission (grader not called): x"))["outcome"] == "unparseable"
    assert episode_view(sample(0.0, "no citations (grader not called)"))["outcome"] == "invalid_citation"
    broad = episode_view(sample(0.0, "citations span 900 lines (> 200): not specific evidence (judge not called)"))
    assert broad["outcome"] == "graded" and broad["components"] == {"broad_citations": 1.0}
    assert episode_view(sample(0.0, record=False))["outcome"] == "no_answer"
    assert episode_view(sample(0.0, status="error"))["outcome"] == "grader_error"
    new = episode_view(sample(0.3, "anything", outcome="graded", components={"cause_match": 1.0}))
    assert new["components"] == {"cause_match": 1.0}  # recorded components win over parsing


def _write(tmp_path, name, cases):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps([{"id": cid, "group": None, "samples": s} for cid, s in cases.items()]))
    return path


def test_summary_comparison_and_cli(tmp_path, capsys):
    base = _write(tmp_path, "base", {"c1": [sample(0.1, judged(False, False))] * 2,
                                     "c2": [sample(0.0, "no citations (grader not called)")] * 2})
    better = _write(tmp_path, "better", {"c1": [sample(0.5, judged(True, False))] * 2,
                                         "c2": [sample(1.0, judged(True, True), passed=True)] * 2})
    s = summarize(load_run(better))
    assert s["mean_reward"] == 0.75 and s["pass_rate"] == 0.5 and s["graded_cause_match"] == 1.0
    assert summarize(load_run(base))["outcome_invalid_citation"] == 0.5
    c = compare(load_run(better), load_run(base))
    assert c["better"] == 2 and c["worse"] == 0 and c["p_value"] <= 0.3  # 2 cases: smallest possible p is 1/4
    assert main([f"base={base}", f"new={better}", "--baseline", "base", "--examples", "new"]) == 0
    out = capsys.readouterr().out
    assert "| new | 2 x 2 | 0.750 | 50%" in out and "right cause, evidence not accepted (1 shown)" in out


def test_outcomes_and_components_reach_the_training_metrics(bundle_dir):
    case = _case(bundle_dir)
    store = EvidenceStore(bundle_dir, case)

    class Judge:
        def grade_diagnosis(self, case_id, submission):
            return GraderVerdict(False, "x", partial_credit=0.5, components={"cause_match": 1.0,
                                                                              "evidence_supports": 0.0})

    graded = submit_diagnosis(case, stub_agent(case, store), store.inspected, USAGE, Judge(), CFG)
    m = diagnosis_metrics(graded.to_record())
    assert m["diagnosis/outcome_graded"] == 1.0 and m["diagnosis/cause_match"] == 1.0
    assert sum(v for k, v in m.items() if k.startswith("diagnosis/outcome_")) == 1.0
    refused = submit_diagnosis(case, "no json here", store.inspected, USAGE, Judge(), CFG)
    assert diagnosis_metrics(refused.to_record())["diagnosis/outcome_unparseable"] == 1.0
    assert diagnosis_metrics(None)["diagnosis/outcome_no_answer"] == 1.0
    assert "diagnosis/cause_match" not in diagnosis_metrics(refused.to_record())  # rates over graded only
