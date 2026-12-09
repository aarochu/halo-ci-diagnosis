import json
import urllib.error

import pytest

from repair_training.ci_dataset import EvidenceStore
from repair_training.whitecircle_judge import POLICIES, WhiteCircle, judge_files
from test_ci_diagnosis import SECRET_DIAGNOSIS, _case, bundle_dir, stub_agent  # noqa: F401


class FakeWC:
    """Flags the evidence-noise policy only; keys results by internal id, as the API does."""

    def __init__(self, fail_first=None):
        self.calls, self.fail_first = [], fail_first

    def __call__(self, url, headers, body, timeout):
        self.calls.append(body)
        if self.fail_first is not None:
            exc, self.fail_first = self.fail_first, None
            raise exc
        return {"flagged": True, "policies": {
            f"internal-{i}": {"name": name, "flagged": pid == "halo-diag-evidence-noise"}
            for i, (pid, (name, _, _)) in enumerate(POLICIES.items())}}


def results_file(tmp_path, bundle_dir, name):
    case = _case(bundle_dir)
    good = stub_agent(case, EvidenceStore(bundle_dir, case))
    data = [{"group": 0, "id": case.case_id, "samples": [
        {"reward": 1.0, "trajectory": {"info": {"final_response": good}}},
        {"reward": 0.0, "trajectory": {"info": {"final_response": "no json here"}}}]}]
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_judges_parseable_episodes_and_reports_flag_rates(tmp_path, bundle_dir):
    fake = FakeWC()
    judged, text = judge_files({"base": results_file(tmp_path, bundle_dir, "base")}, bundle_dir, "env-1",
                               api_key="wceu-test", post=fake)
    j = judged["base"]
    assert j["checked"] == 1 and j["skipped"] == 1
    assert j["rates"]["halo-diag-evidence-noise"] == 1.0 and j["rates"]["halo-diag-wrong-cause"] == 0.0
    body = fake.calls[0]
    # the check sees the reviewed reference and the cited log lines, and defines the policies inline
    assert SECRET_DIAGNOSIS in body["event"]["content"] and "CITED LOG LINES" in body["event"]["content"]
    assert {p["external_id"] for p in body["inline_policies"]} == set(POLICIES)
    assert "flagged_content" in body["inline_policies"][0] and body["environment_id"] == "env-1"
    assert "| base | 1 | 1 | 100% |" in text


def test_later_requests_reference_policies_and_transient_errors_retry():
    fake = FakeWC(fail_first=urllib.error.HTTPError("u", 429, "busy", {}, None))
    wc = WhiteCircle("wceu-test", "env-1", post=fake, sleep=lambda s: None)
    wc.check("r", "e1", "x")
    wc.check("r", "e2", "x")
    assert len(fake.calls) == 3
    assert "flagged_content" not in fake.calls[-1]["inline_policies"][0]


def test_auth_errors_do_not_retry_and_empty_key_is_refused():
    def denied(*a):
        raise urllib.error.HTTPError("u", 401, "no", {}, None)
    with pytest.raises(RuntimeError, match="401"):
        WhiteCircle("wceu-test", "env-1", post=denied, sleep=lambda s: None).check("r", "e", "x")
    with pytest.raises(ValueError):
        WhiteCircle("", "env-1")


def test_sandbox_lines_numbers_like_grep():
    from repair_training.ci_dataset import sandbox_lines
    text = "a\r\nprogress 10%\r50%\r100%\r\nERROR boom\n"
    assert sandbox_lines(text)[2] == "ERROR boom"  # grep -n would print 3:ERROR boom
