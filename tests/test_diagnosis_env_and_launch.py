"""DiagnosisEnvironment against tests/halo_stub.py (a STUB of Halo, not Halo) + rollout-server / host-launch planning.

Proves our code: evidence provisioning writes only allowlisted files, inspection is read from executed tool calls,
the final reply reaches the (stub) grader, the run config / pre-launch checks for ci_diagnosis, the vLLM serve line,
and the single-host plan. Does NOT prove real Halo, vLLM, Docker or NCCL behave as assumed. Synthetic data only.
"""

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import halo_stub  # noqa: E402

if not shutil.which("bash"):
    pytest.skip("needs bash", allow_module_level=True)
halo_stub.install()

from halo.environments.sandbox.results import SandboxInfraError  # noqa: E402
from repair_training import halo_env, host_launch  # noqa: E402
from repair_training.ci_dataset import load_bundle, select_cases  # noqa: E402
from repair_training.diagnosis import DiagnosisBackend  # noqa: E402
from repair_training.interfaces import GraderError, GraderVerdict  # noqa: E402
from repair_training.rollout_server import ServerSpec, server_env, vllm_serve_args  # noqa: E402
from repair_training.runconfig import RunConfig, build_halo_config, prepare_run  # noqa: E402
from test_ci_diagnosis import REVIEWED, StubDiagnosisGrader, make_bundle  # noqa: E402
from test_halo_env_stubbed import Sandbox  # noqa: E402

_IDS = iter(range(10_000, 20_000))


@pytest.fixture
def bundle(tmp_path):
    return make_bundle(tmp_path / "bundle", [
        {"id": "a-reviewed", "level": "cause_reviewed", "diagnosis": REVIEWED},
        {"id": "b-signal", "level": "signal_only"},
    ])


def make_env(tmp_path, bundle, monkeypatch, verdict=GraderVerdict(True), **kw):
    grader = StubDiagnosisGrader(verdict)
    (tmp_path / "ws").mkdir(exist_ok=True)
    module = types.ModuleType("stub_diag_backend")
    module.build = lambda: DiagnosisBackend(grader, sandbox=Sandbox(tmp_path / "ws"))
    monkeypatch.setitem(sys.modules, "stub_diag_backend", module)
    env = halo_env.DiagnosisEnvironment(backend="stub_diag_backend:build", dataset_root=str(bundle), **kw)
    return env, grader


def episode(case_id="a-reviewed", completed=True):
    return SimpleNamespace(info={"episode_id": next(_IDS), "context": {"case_id": case_id, "task": "ci_diagnosis"},
                                 "completed": completed, "total_tool_calls": 0}, messages=[])


def act(traj, session, command, call_id):
    """Record one EXECUTED bash tool call the way Halo's messages carry it (assistant tool_calls + tool answer)."""
    out = session.run(command)
    traj.messages += [
        SimpleNamespace(role="assistant", content="", tool_call_id=None, token_ids=[1] * 5, prompt_token_ids=[1] * 50,
                        tool_calls=[{"id": call_id, "type": "function",
                                     "function": {"name": "bash", "arguments": json.dumps({"command": command})}}]),
        SimpleNamespace(role="tool", content=out.stdout, tool_calls=None, tool_call_id=call_id),
    ]
    traj.info["total_tool_calls"] += 1
    return out.stdout


def finish(traj, case, lines=(1, 2)):
    log = next(a for a in case.evidence if a.type == "log")
    reply = json.dumps({"root_cause": "The build fails with the error reported in the failed log.",
                        "citations": [{"asset_id": log.asset_id, "lines": list(lines)}]})
    traj.messages.append(SimpleNamespace(role="assistant", content=reply, tool_calls=None, tool_call_id=None,
                                         token_ids=[1] * 20, prompt_token_ids=[1] * 80))
    traj.info["final_response"] = reply


# ------------------------------------------------------------------------------------------- environment


def test_workspace_holds_only_allowlisted_evidence(tmp_path, bundle, monkeypatch):
    env, _ = make_env(tmp_path, bundle, monkeypatch)
    session = env._session_for(episode())
    files = sorted(p.name for p in Path(session.root, "evidence").iterdir())
    case = env.cases["a-reviewed"]
    assert files == sorted(a.workspace_name for a in case.evidence) and len(files) == 2
    everything = "".join(p.read_text() for p in Path(session.root).rglob("*") if p.is_file())
    assert "SECRET_RECOVERY_LINE" not in everything and REVIEWED["summary"] not in everything
    assert "BUILD SUCCESS" not in everything  # the recovered log stays out


def test_inspected_and_cited_evidence_reaches_grader(tmp_path, bundle, monkeypatch):
    env, grader = make_env(tmp_path, bundle, monkeypatch, reward_mode="cost_aware")
    traj, case = episode(), env.cases["a-reviewed"]
    session = env._session_for(traj)
    log = next(a for a in case.evidence if a.type == "log")
    assert "[ERROR] boom" in act(traj, session, f"cat evidence/{log.workspace_name}", "c1")
    finish(traj, case)
    grade = env._grade_episode(traj, None)
    (case_id, submission), = grader.calls
    assert case_id == "a-reviewed" and submission.citations[0].asset_id == log.asset_id
    assert grade.objective == 1.0 and grade.shaping["efficiency_bonus"] > 0
    assert traj.info["diagnosis_score"]["inspected"] == [log.asset_id]
    metrics = env.rollout_metrics(traj)
    assert metrics["outcome/solve_rate"] == 1.0 and metrics["diagnosis/evidence_files_opened"] == 1.0


def test_citing_an_unopened_file_is_a_failure_without_grading(tmp_path, bundle, monkeypatch):
    env, grader = make_env(tmp_path, bundle, monkeypatch)
    traj, case = episode(), env.cases["a-reviewed"]
    act(traj, env._session_for(traj), "ls evidence/", "c1")  # listing the directory is not opening the log
    finish(traj, case)
    assert env._grade_episode(traj, None).objective == 0.0 and not grader.calls
    assert "without inspecting" in traj.info["diagnosis_score"]["detail"]


def test_unexecuted_tool_call_does_not_count_as_inspection(tmp_path, bundle, monkeypatch):
    env, grader = make_env(tmp_path, bundle, monkeypatch)
    traj, case = episode(), env.cases["a-reviewed"]
    log = next(a for a in case.evidence if a.type == "log")
    traj.messages.append(SimpleNamespace(  # a call past the per-turn cap: no answering tool message
        role="assistant", content="", tool_call_id=None, token_ids=[1], prompt_token_ids=[1],
        tool_calls=[{"id": "x", "function": {"arguments": json.dumps({"command": f"cat evidence/{log.workspace_name}"})}}]))
    finish(traj, case)
    assert env._grade_episode(traj, None).objective == 0.0 and not grader.calls


@pytest.mark.parametrize("failure", [GraderError("down"), RuntimeError("x")])
def test_grader_outage_is_invalid(tmp_path, bundle, monkeypatch, failure):
    env, _ = make_env(tmp_path, bundle, monkeypatch, failure)
    traj, case = episode(), env.cases["a-reviewed"]
    act(traj, env._session_for(traj), f"cat evidence/{case.evidence[0].workspace_name}", "c1")
    finish(traj, case)
    env._grade_episode(traj, None)
    assert traj.info["episode_invalid"] is True and "grader error" in traj.info["episode_invalid_reason"]


def test_ineligible_case_never_gets_a_workspace_and_is_invalid(tmp_path, bundle, monkeypatch):
    env, grader = make_env(tmp_path, bundle, monkeypatch)
    traj = episode(case_id="b-signal")  # null diagnosis: not a training case
    with pytest.raises(SandboxInfraError, match="not an eligible"):
        env._session_for(traj).run("ls")
    finish(traj, env.cases["a-reviewed"])
    env._grade_episode(traj, None)
    assert traj.info["episode_invalid"] is True and not grader.calls


def test_no_final_reply_scores_zero(tmp_path, bundle, monkeypatch):
    env, grader = make_env(tmp_path, bundle, monkeypatch)
    assert env._grade_episode(episode(completed=False), None).objective == 0.0 and not grader.calls


def test_environment_requires_bundle_and_zero_tool_pricing(tmp_path, bundle, monkeypatch):
    with pytest.raises(ValueError, match="dataset_root"):
        halo_env.DiagnosisEnvironment(backend="x:y")
    with pytest.raises(ValueError, match="tool_success_reward must be 0"):
        make_env(tmp_path, bundle, monkeypatch, tool_success_reward=0.05)


# ------------------------------------------------------------------------------------------- run config


def _diag_rows(directory, bundle):
    eligible, _ = select_cases(load_bundle(bundle))
    path = Path(directory) / "diag.jsonl"
    path.write_text("".join(json.dumps(c.to_row(), sort_keys=True) + "\n" for c in eligible), encoding="utf-8")
    return path


def test_diagnosis_config_and_prepare_run(tmp_path, bundle):
    data = _diag_rows(tmp_path, bundle)
    run = RunConfig(run_id="d1", reward_mode="repair", task="ci_diagnosis", ci_dataset_root=str(bundle),
                    backend="p.m:f", dataset_path=str(data), checkpoint_root=str(tmp_path / "ckpt"),
                    no_heldout_check=True)
    config = build_halo_config(run)
    assert config["environment_type"] == "ci_diagnosis"
    assert config["context_fields"] == ["case_id", "task", "split_group", "evidence_manifest"]
    assert config["environment_kwargs"]["dataset_root"] == str(bundle)
    manifest = json.loads((prepare_run(run, str(tmp_path / "vol")).parent / "manifest.json").read_text())
    assert manifest["dataset_cases"] == 1
    assert build_halo_config(RunConfig(run_id="r", reward_mode="repair"))["environment_type"] == "repair"
    with pytest.raises(ValueError, match="ci_dataset_root"):
        RunConfig(run_id="x", reward_mode="repair", task="ci_diagnosis")


def test_prepare_run_refuses_tampered_or_heldout_diagnosis_rows(tmp_path, bundle):
    data = _diag_rows(tmp_path, bundle)
    row = json.loads(data.read_text())
    row["evidence_manifest"] = row["evidence_manifest"].replace('"lines": 2', '"lines": 3')
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(row) + "\n")
    base = dict(run_id="d1", reward_mode="repair", task="ci_diagnosis", ci_dataset_root=str(bundle),
                backend="p.m:f", checkpoint_root=str(tmp_path / "ckpt"))
    with pytest.raises(ValueError, match="differs from the bundle"):
        prepare_run(RunConfig(dataset_path=str(bad), no_heldout_check=True, **base), str(tmp_path / "v1"))
    held = tmp_path / "held.json"
    held.write_text(json.dumps(["a-reviewed"]))
    with pytest.raises(ValueError, match="not eligible"):
        prepare_run(RunConfig(dataset_path=str(data), heldout_manifest=str(held), **base), str(tmp_path / "v2"))


# ------------------------------------------------------------------------------------------- rollout server


def test_serve_line_has_every_load_bearing_flag():
    args = vllm_serve_args(ServerSpec(model="Qwen/Qwen3-4B-Instruct-2507"))
    joined = " ".join(args)
    assert args[0] == "Qwen/Qwen3-4B-Instruct-2507"
    for flag in ("--moe-backend triton", "--return-tokens-as-token-ids", "--logprobs-mode processed_logprobs",
                 "--enable-prefix-caching", "--enable-auto-tool-choice --tool-call-parser hermes",
                 '--weight-transfer-config {"backend": "nccl"}'):
        assert flag in joined
    assert server_env(ServerSpec(model="m"))["VLLM_SERVER_DEV_MODE"] == "1"
    http_only = ServerSpec(model="m", weight_sync=False)
    assert "--weight-transfer-config" not in vllm_serve_args(http_only)
    assert "VLLM_SERVER_DEV_MODE" not in server_env(http_only)  # no pause/update routes on a public endpoint
    with pytest.raises(ValueError):
        ServerSpec(model="m", tool_parser="")


def test_modal_server_module_parses():
    import ast

    ast.parse((Path(halo_env.__file__).parent / "modal_rollout_server.py").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------- single-host plan


def test_gpu_split_is_disjoint():
    split = host_launch.split_gpus(8, 1)
    assert split.trainer == tuple(range(7)) and split.server == (7,)
    assert host_launch.split_gpus(8, 2).server == (6, 7)
    with pytest.raises(ValueError):
        host_launch.split_gpus(1, 1)


def test_host_launch_writes_run_dir_and_commands(tmp_path, bundle, capsys):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    shutil.copytree(bundle, scratch / "bundle")
    data = _diag_rows(scratch, scratch / "bundle")
    argv = ["--run-id", "diag-v1", "--reward-mode", "repair", "--task", "ci_diagnosis", "--halo-repo", "/opt/halo",
            "--scratch", str(scratch), "--gpus", "8", "--dataset-path", str(data),
            "--ci-dataset-root", str(scratch / "bundle"), "--backend", "pkg.mod:build", "--no-heldout-check"]
    assert host_launch.main(argv) == 0
    out = capsys.readouterr().out
    run_dir = scratch / "runs" / "diag-v1"
    env = dict(line.split("=", 1) for line in (run_dir / "compose.env").read_text().splitlines())
    assert env["VLLM_CUDA_DEVICES"] == "7" and env["TRAINER_CUDA_DEVICES"] == "0,1,2,3,4,5,6"
    assert env["VLLM_IMAGE"].endswith("halo:vllm-0.32.0-1.3.0") and env["TRAIN_IMAGE"].endswith("hopper-1.3.0")
    config = json.loads((run_dir / "config.yaml").read_text())
    assert config["rollout_server_url"] == "http://localhost:8000" and config["environment_type"] == "ci_diagnosis"
    assert config["environment_kwargs"]["sandbox_backend"] == "bubblewrap"
    override = json.loads((run_dir / "docker-compose.repair.yml").read_text())
    assert override["services"]["training"]["volumes"][0].endswith(":/repair:ro")
    assert "up -d vllm-server" in out and "--nproc_per_node=7 -m repair_training.train_entry" in out
    with pytest.raises(SystemExit, match="refusing"):  # a second prepare never overwrites the run
        host_launch.main(argv)


def test_host_launch_refuses_paths_the_trainer_cannot_see(tmp_path):
    with pytest.raises(SystemExit, match="not under --scratch"):
        host_launch.main(["--run-id", "r", "--reward-mode", "repair", "--halo-repo", "/opt/halo",
                          "--scratch", str(tmp_path / "scratch"), "--dataset-path", "/elsewhere/train.jsonl",
                          "--backend", "p.m:f", "--no-heldout-check"])


def test_cli_preview_for_diagnosis_task():
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run([sys.executable, "-m", "repair_training.runconfig", "--run-id", "d", "--reward-mode",
                          "repair", "--task", "ci_diagnosis", "--ci-dataset-root", "/mnt/halo/ci"],
                         cwd=root, capture_output=True, text=True, check=True).stdout
    assert json.loads(out)["environment_type"] == "ci_diagnosis"
