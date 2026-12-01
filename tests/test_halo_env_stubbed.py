"""Executes repair_training.halo_env against tests/halo_stub.py (a STUB of Halo) and a real temporary git repo.

Proves: our code runs, builds the right `git diff`, maps results onto grade/invalid fields, and refuses bad config.
Does NOT prove: that real Halo calls these hooks the way the stub does. Skipped if bash/git are missing.
"""

import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import halo_stub  # noqa: E402

if not (shutil.which("git") and shutil.which("bash")):
    pytest.skip("needs git and bash", allow_module_level=True)
halo_stub.install()

from halo.environments.sandbox.base import SandboxSession  # noqa: E402
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult  # noqa: E402
from repair_training import halo_env  # noqa: E402
from repair_training.interfaces import GraderError, GraderVerdict, TrainingBackend  # noqa: E402

SECRET = "GRADER-REF-DO-NOT-LEAK"
_IDS = __import__("itertools").count()
COMMIT = "git -c user.name=t -c user.email=t@t commit -q"


class LocalSession(SandboxSession):
    def __init__(self, root):
        self.root = root

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        p = subprocess.run(["bash", "-c", code], cwd=self.root, capture_output=True, text=True, timeout=timeout)
        return SandboxResult(stdout=p.stdout, stderr=p.stderr, returncode=p.returncode)

    def write_file(self, path, content):
        (Path(self.root) / path).write_text(content)

    def read_file(self, path):
        return None

    def list_files(self):
        return []


class Sandbox:
    def __init__(self, tmp):
        self.tmp, self.n = Path(tmp), 0

    def open_session(self):
        self.n += 1
        root = self.tmp / f"ws{self.n}"
        root.mkdir()
        return LocalSession(root)


class Provisioner:
    def provision(self, session, case):
        session.run(f"git init -q . && echo one > a.txt && git add -A && {COMMIT} -m base")


class Grader:
    def __init__(self, verdict):
        self.verdict, self.calls = verdict, []

    def grade(self, case_id, patch):
        self.calls.append((case_id, patch))
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


def make_env(tmp, monkeypatch, verdict=GraderVerdict(True), mode="repair", **kw):
    grader = Grader(verdict)
    module = types.ModuleType("stub_backend_mod")
    module.build = lambda: TrainingBackend(Provisioner(), grader, sandbox=Sandbox(tmp))
    monkeypatch.setitem(sys.modules, "stub_backend_mod", module)
    return halo_env.RepairEnvironment(backend="stub_backend_mod:build", reward_mode=mode, **kw), grader


def episode(completed=True, assistants=2):
    ctx = {"case_id": "toy-001", "repo": "o/r", "base_commit": "abc1234",  # replaced by open_ws with the real hash
 "env_ref": "e", "grader_ref": SECRET}
    msgs = [SimpleNamespace(role="user", content="Fix the bug in a.txt")] + [
        SimpleNamespace(role="assistant", token_ids=[1] * 10, prompt_token_ids=[1] * 100) for _ in range(assistants)
    ]
    return SimpleNamespace(info={"episode_id": next(_IDS), "context": ctx, "completed": completed, "total_tool_calls": 3},
                           messages=msgs)


def open_ws(env, traj):
    session = env._session_for(traj)
    traj.info["context"]["base_commit"] = session.run("git rev-parse HEAD").stdout.strip()
    return session


def work(env, traj):
    session = open_ws(env, traj)
    session.run("echo two >> a.txt && echo new > b.txt")  # one edit + one untracked file
    return session


@pytest.mark.parametrize("mode,bonus_expected", [("repair", False), ("cost_aware", True)])
def test_pass_submits_full_diff_and_pays_bonus_only_in_cost_mode(tmp_path, monkeypatch, mode, bonus_expected):
    env, grader = make_env(tmp_path, monkeypatch, mode=mode)
    traj = episode()
    work(env, traj)
    grade = env._grade_episode(traj, None)
    case_id, patch = grader.calls[0]
    assert case_id == "toy-001" and "a.txt" in patch and "+two" in patch and "b.txt" in patch
    assert grade.objective == 1.0 and (grade.shaping["efficiency_bonus"] > 0) is bonus_expected
    assert "episode_invalid" not in traj.info


def test_agent_commits_are_still_diffed_against_base(tmp_path, monkeypatch):
    env, grader = make_env(tmp_path, monkeypatch)
    traj = episode()
    session = open_ws(env, traj)
    session.run(f"echo two >> a.txt && {COMMIT} -am agent")
    env._grade_episode(traj, None)
    assert "+two" in grader.calls[0][1]  # a commit made by the agent does not hide its change


def test_failed_patch_scores_zero_without_bonus_and_stays_valid(tmp_path, monkeypatch):
    env, grader = make_env(tmp_path, monkeypatch, GraderVerdict(False), mode="cost_aware")
    traj = episode()
    work(env, traj)
    grade = env._grade_episode(traj, None)
    assert (grade.objective, grade.shaping) == (0.0, {"efficiency_bonus": 0.0})
    assert "episode_invalid" not in traj.info


@pytest.mark.parametrize("failure", [GraderError("timeout"), RuntimeError("x")])
def test_grader_error_marks_episode_invalid(tmp_path, monkeypatch, failure):
    env, _ = make_env(tmp_path, monkeypatch, failure)
    traj = episode()
    work(env, traj)
    grade = env._grade_episode(traj, None)
    assert traj.info["episode_invalid"] is True and "grader error" in traj.info["episode_invalid_reason"]
    assert grade.shaping == {}


def test_no_submission_cases(tmp_path, monkeypatch):
    env, grader = make_env(tmp_path, monkeypatch)
    ran_out = episode(completed=False)
    work(env, ran_out)
    assert env._grade_episode(ran_out, None).objective == 0.0 and not grader.calls  # no final reply: not graded
    untouched = episode()
    assert env._grade_episode(untouched, None).objective == 0.0 and not grader.calls  # never used the workspace
    no_edit = episode()
    open_ws(env, no_edit)
    assert env._grade_episode(no_edit, None).objective == 0.0 and not grader.calls  # empty diff: not graded


def test_destroyed_git_dir_is_a_failure_not_invalid(tmp_path, monkeypatch):
    env, grader = make_env(tmp_path, monkeypatch)
    traj = episode()
    work(env, traj).run("rm -rf .git")
    assert env._grade_episode(traj, None).objective == 0.0
    assert "episode_invalid" not in traj.info and not grader.calls


def test_provisioning_failure_is_an_infra_fault_on_first_use(tmp_path, monkeypatch):
    env, _ = make_env(tmp_path, monkeypatch)
    monkeypatch.setattr(env.backend.provisioner, "provision", lambda s, c: (_ for _ in ()).throw(OSError("clone")))
    session = env._session_for(episode())
    with pytest.raises(SandboxInfraError, match="provisioning failed"):
        session.run("ls")


def test_agent_visible_text_and_workspace_exclude_grader_material(tmp_path, monkeypatch):
    env, _ = make_env(tmp_path, monkeypatch)
    traj = episode()
    session = work(env, traj)
    assert SECRET not in env.system_prompt + "".join(m.content for m in traj.messages if m.role == "user")
    assert SECRET not in session.run("grep -r . --exclude-dir=.git; git log -p").stdout


def test_reward_shaping_knobs_and_backend_are_enforced(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="tool_success_reward must be 0"):
        make_env(tmp_path, monkeypatch, tool_success_reward=0.05)
    with pytest.raises(ValueError, match="backend"):
        halo_env.RepairEnvironment()
    env, _ = make_env(tmp_path, monkeypatch)
    assert env.kwargs["tool_reward_cap"] == 0.0 and env.kwargs["no_tool_use_penalty"] == 0.0


def test_metrics_absent_not_zero_for_unknown_usage():
    env = halo_env.RepairEnvironment.__new__(halo_env.RepairEnvironment)
    rec = {"status": "scored", "passed": True, "usage": {"input_tokens": None, "output_tokens": 5, "tool_calls": 0},
           "reward": {"usage_missing": ["input_tokens"]}}
    metrics = env.rollout_metrics(SimpleNamespace(info={"repair_score": rec}))
    assert "usage/input_tokens" not in metrics and metrics["usage/tool_calls"] == 0.0
    assert metrics["efficiency/usage_missing"] == 1.0 and metrics["outcome/solve_rate"] == 1.0
