"""Hugging Face Jobs launcher: staging, the two job commands, and the in-job preflight guard. Launches nothing."""

import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from repair_training import hf_launch
from repair_training.ci_dataset import load_bundle, select_cases
from test_ci_diagnosis import REVIEWED, make_bundle

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def diag(tmp_path):
    bundle = make_bundle(tmp_path / "bundle", [
        {"id": "a-reviewed", "level": "cause_reviewed", "diagnosis": REVIEWED},
        {"id": "b-signal", "level": "signal_only"},
    ])
    eligible, _ = select_cases(load_bundle(bundle))
    rows = tmp_path / "diagnosis_cases.jsonl"
    rows.write_text("".join(json.dumps(c.to_row(), sort_keys=True) + "\n" for c in eligible), encoding="utf-8")
    grader = tmp_path / "grader_pkg"
    grader.mkdir()
    (grader / "__init__.py").write_text("")
    (grader / "backend.py").write_text("def build():\n    raise NotImplementedError\n")
    return bundle, rows, grader


def diag_argv(tmp_path, diag, *extra):
    bundle, rows, grader = diag
    return ["--run-id", "diag-v1", "--reward-mode", "repair", "--task", "ci_diagnosis", "--bucket", "me/halo-runs",
            "--dataset-path", str(rows), "--ci-dataset-root", str(bundle), "--backend", "grader_pkg.backend:build",
            "--package", str(grader), "--secret", "OPENAI_API_KEY", "--stage", str(tmp_path / "stage"),
            "--no-heldout-check", "--max-steps", "2", "--save-steps", "2", *extra]


def jobs_from(stage: Path) -> list[list[str]]:
    text = (stage / "submit.sh").read_text(encoding="utf-8")
    body = text.split("# 1. rollout server  2. trainer (waits for the server)\n", 1)[1]
    return [shlex.split(block.replace(" \\\n", " ")) for block in body.strip().split("\n\n")]


def flag_values(job: list[str], flag: str) -> list[str]:
    return [job[i + 1] for i, token in enumerate(job) if token == flag]


def test_stages_inputs_and_writes_container_config(tmp_path, diag, capsys):
    assert hf_launch.main(diag_argv(tmp_path, diag)) == 0
    stage = tmp_path / "stage"
    for path in ("code/repair_training/halo_env.py", "pkgs/grader_pkg/backend.py", "data/diagnosis_cases.jsonl",
                 "ci-dataset/manifest.json", "runs/diag-v1/config.yaml", "runs/diag-v1/manifest.json", "submit.sh"):
        assert (stage / path).is_file(), path
    assert not list(stage.rglob("__pycache__"))
    config = json.loads((stage / "runs/diag-v1/config.yaml").read_text())
    assert config["dataset"] == ["/inputs/data/diagnosis_cases.jsonl"]
    assert config["environment_kwargs"]["dataset_root"] == "/inputs/ci-dataset"
    assert config["environment_kwargs"]["sandbox_backend"] == "modal"
    assert config["output_dir"] == "/outputs/checkpoints/diag-v1"
    manifest = json.loads((stage / "runs/diag-v1/manifest.json").read_text())
    assert manifest["dataset_cases"] == 1 and manifest["platform"] == "hf-jobs" and len(manifest["code_sha256"]) == 64
    assert manifest["images"] == {"trainer": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
                                  "server": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"}
    assert "OPENAI_API_KEY" in capsys.readouterr().out


def test_server_and_trainer_jobs_share_a_group_and_the_trainer_dials_the_alias(tmp_path, diag):
    hf_launch.main(diag_argv(tmp_path, diag))
    server, trainer = jobs_from(tmp_path / "stage")
    assert flag_values(server, "--network-group") == flag_values(trainer, "--network-group") == ["halo-diag-v1"]
    assert flag_values(server, "--network-alias") == ["vllm"] and not flag_values(trainer, "--network-alias")
    assert "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" in server
    serve = server[server.index("--") + 1:]
    assert serve[:3] == ["vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507"] and "--weight-transfer-config" in serve
    assert "VLLM_SERVER_DEV_MODE=1" in flag_values(server, "-e")
    assert flag_values(server, "--flavor") == flag_values(trainer, "--flavor") == ["h200"]  # smoke-sized default
    assert not flag_values(server, "--namespace") and not flag_values(trainer, "--namespace")

    assert set(flag_values(trainer, "--secrets")) == {"HF_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET",
                                                     "OPENAI_API_KEY"}
    env = dict(e.split("=", 1) for e in flag_values(trainer, "-e"))
    assert env["HALO_SANDBOX_BACKEND"] == "modal" and env["HALO_SANDBOX_REPL"] == "1"
    assert env["PYTHONPATH"] == "/inputs/code:/inputs/pkgs:/workspace" and env["NCCL_DEBUG"] == "INFO"
    assert env["HALO_DATASET_NUM_PROC"] == "1" and env["HF_DATASETS_CACHE"].startswith("/tmp/")
    assert flag_values(trainer, "-v") == [".:/inputs:ro", "hf://buckets/me/halo-runs:/outputs"]
    assert "public.ecr.aws/whitecircle/halo:hopper-1.3.0" in trainer
    bash, flag, script = trainer[trainer.index("--") + 1:]
    assert (bash, flag) == ("bash", "-lc")
    # the alias is expanded by bash INSIDE the job (literal here), after the preflight succeeds
    assert '--server-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000" && exec torchrun' in script
    assert "--nproc_per_node=1 -m repair_training.train_entry /inputs/runs/diag-v1/config.yaml" in script
    assert script.endswith('"--rollout_server_url=http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"')


def test_namespace_bills_both_jobs_to_the_organization(tmp_path, diag, capsys):
    argv = diag_argv(tmp_path, diag, "--namespace", "halo-team", "--bucket", "halo-team/runs")
    assert hf_launch.main(argv) == 0
    for job in jobs_from(tmp_path / "stage"):
        assert flag_values(job, "--namespace") == ["halo-team"]
    trainer = jobs_from(tmp_path / "stage")[1]
    assert "hf://buckets/halo-team/runs:/outputs" in flag_values(trainer, "-v")
    assert "billed to HF organization halo-team" in (tmp_path / "stage/submit.sh").read_text()
    assert "billed to: halo-team; 2 H200s" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not in --namespace"):  # storage would bill another account
        hf_launch.main(diag_argv(tmp_path, diag, "--namespace", "halo-team", "--stage", str(tmp_path / "s2")))


def test_submit_script_is_valid_bash(tmp_path, diag):
    hf_launch.main(diag_argv(tmp_path, diag))
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash not on PATH")
    subprocess.run([bash, "-n", str(tmp_path / "stage" / "submit.sh")], check=True)


def test_refusals(tmp_path, diag):
    hf_launch.main(diag_argv(tmp_path, diag))
    with pytest.raises(SystemExit, match="not empty"):  # never reuses a stage
        hf_launch.main(diag_argv(tmp_path, diag))
    argv = diag_argv(tmp_path, diag, "--stage", str(tmp_path / "s2"))
    shipped = argv.index("--package")
    with pytest.raises(SystemExit, match="not shipped"):
        hf_launch.main(argv[:shipped] + argv[shipped + 2:])
    with pytest.raises(SystemExit, match="ci-dataset-root"):
        hf_launch.main([a for a in argv if a not in ("ci_diagnosis", "--task")])
    with pytest.raises(SystemExit, match="bucket"):
        hf_launch.main(argv + ["--bucket", "halo-runs"])
    held = tmp_path / "held.json"
    held.write_text(json.dumps(["a-reviewed"]))
    argv = [a for a in diag_argv(tmp_path, diag, "--stage", str(tmp_path / "s3")) if a != "--no-heldout-check"]
    with pytest.raises(SystemExit, match="refusing to prepare"):
        hf_launch.main(argv + ["--heldout-manifest", str(held)])


def test_repair_task_with_baseten_sandbox(tmp_path):
    argv = ["--run-id", "rep-v1", "--reward-mode", "cost_aware", "--bucket", "me/runs",
            "--dataset-path", str(ROOT / "tests/fixtures/smoke_cases.jsonl"), "--backend", "repair_training.x:build",
            "--sandbox-backend", "baseten", "--trainer-flavor", "h200x8", "--stage", str(tmp_path / "stage"),
            "--no-heldout-check"]
    assert hf_launch.main(argv) == 0
    _, trainer = jobs_from(tmp_path / "stage")
    assert set(flag_values(trainer, "--secrets")) == {"HF_TOKEN", "BASETEN_API_KEY"}
    env = dict(e.split("=", 1) for e in flag_values(trainer, "-e"))
    assert env["HALO_SANDBOX_BACKEND"] == "baseten" and "HALO_SANDBOX_REPL" not in env
    assert env["PYTHONPATH"] == "/inputs/code:/workspace"
    assert "--nproc_per_node=8" in trainer[-1]
    config = json.loads((tmp_path / "stage/runs/rep-v1/config.yaml").read_text())
    assert config["environment_type"] == "repair" and config["environment_kwargs"]["reward_mode"] == "cost_aware"


# ------------------------------------------------------------------------------------------- in-job preflight


def staged_run(tmp_path, dataset_sha="d1"):
    staged = tmp_path / f"staged-{dataset_sha}"
    staged.mkdir(exist_ok=True)
    (staged / "config.yaml").write_text("{}")
    (staged / "manifest.json").write_text(json.dumps(
        {"run_id": "r", "reward_mode": "repair", "base_model": "m", "dataset_sha256": dataset_sha}))
    return staged


def test_guard_refuses_overwrite_and_checks_resume(tmp_path):
    outputs = tmp_path / "outputs"
    hf_launch.guard_outputs(staged_run(tmp_path), outputs, "r", resume=False)
    assert (outputs / "runs/r/manifest.json").exists() and (outputs / "checkpoints/r").is_dir()
    (outputs / "checkpoints/r/checkpoint-2").mkdir()
    with pytest.raises(SystemExit, match="already has files"):
        hf_launch.guard_outputs(staged_run(tmp_path), outputs, "r", resume=False)
    with pytest.raises(SystemExit, match="dataset_sha256 differs"):
        hf_launch.guard_outputs(staged_run(tmp_path, "d2"), outputs, "r", resume=True)
    original = (outputs / "runs/r/manifest.json").read_text()
    hf_launch.guard_outputs(staged_run(tmp_path), outputs, "r", resume=True)
    assert (outputs / "runs/r/manifest.json").read_text() == original  # resume never rewrites the run's identity
    with pytest.raises(SystemExit, match="cannot resume"):
        hf_launch.guard_outputs(staged_run(tmp_path, "d3"), tmp_path / "empty", "r", resume=True)


def test_standin_grader_is_refused_for_training_but_allowed_for_evals(tmp_path, diag):
    bundle, rows, _ = diag
    argv = diag_argv(tmp_path, diag)
    argv[argv.index("grader_pkg.backend:build")] = "repair_training.standin_grader:build"
    with pytest.raises(SystemExit, match="never train on it"):
        hf_launch.main(argv)
    _, n_cases, _ = hf_launch.build_stage(
        tmp_path / "eval-stage", run_id="e", reward_mode="repair", task="ci_diagnosis", dataset_path=str(rows),
        ci_dataset_root=str(bundle), heldout_manifest="", no_heldout_check=True,
        backend="repair_training.standin_grader:build", packages=[], sandbox_backend="modal",
        base_model="Qwen/Qwen3-4B-Instruct-2507", trainer_gpus=1, max_steps=2, save_steps=2, allow_standin=True)
    assert n_cases == 1
    from repair_training.diagnosis import DiagnosisSubmission, load_diagnosis_backend

    verdict = load_diagnosis_backend("repair_training.standin_grader:build").grader.grade_diagnosis(
        "c", DiagnosisSubmission(root_cause="x", citations=()))
    assert verdict.passed and "NOT judged" in verdict.detail


def standin_argv(tmp_path, diag):
    argv = diag_argv(tmp_path, diag)
    argv[argv.index("grader_pkg.backend:build")] = "repair_training.standin_grader:build"
    i = argv.index("--max-steps")
    del argv[i:i + 4]  # drop --max-steps 2 --save-steps 2: --smoke picks the step count
    return argv


def test_smoke_run_may_use_the_standin_but_stays_short_and_unpublished(tmp_path, diag):
    argv = standin_argv(tmp_path, diag)
    assert hf_launch.main(argv + ["--smoke"]) == 0
    run_dir = tmp_path / "stage" / "runs" / "diag-v1"
    assert json.loads((run_dir / "manifest.json").read_text())["smoke"] is True
    config = json.loads((run_dir / "config.yaml").read_text())
    assert config["max_steps"] == 3 and config["save_steps"] == 3  # the one checkpoint is saved at the last step
    assert "--timeout 2h" in (tmp_path / "stage" / "submit.sh").read_text()
    for name, extra, match in (("long", ["--max-steps", "50"], "at most 5 steps"),
                               ("pub", ["--publish-hub-model-id", "me/m"], "never publish")):
        with pytest.raises(SystemExit, match=match):
            hf_launch.main(standin_argv(tmp_path / name, diag) + ["--smoke", *extra])


def test_server_auth_headers_and_open_server_refusal(monkeypatch):
    import urllib.error

    from repair_training import rollout_server

    assert rollout_server.auth_headers({"VLLM_API_KEY": "k"}) == {"Authorization": "Bearer k"}
    assert rollout_server.auth_headers({}) == {}

    def unauthorized(url, headers, body=None, timeout=60.0):
        raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(rollout_server, "_call", unauthorized)
    assert rollout_server.refuses_anonymous("http://x")
    monkeypatch.setattr(rollout_server, "_call", lambda *a, **k: {"data": []})
    assert not rollout_server.refuses_anonymous("http://x")  # answered without a key: open


def test_eval_modules_parse():
    import ast

    for name in ("modal_eval.py", "eval_entry.py", "modal_rollout_server.py"):
        ast.parse((ROOT / "repair_training" / name).read_text(encoding="utf-8"))


def test_wait_for_server_polls_then_gives_up():
    answers = iter([False, False, True])
    slept = []
    hf_launch.wait_for_server("http://x", 60, poll_s=10, probe=lambda _: next(answers), sleep=slept.append)
    assert slept == [10, 10]
    with pytest.raises(SystemExit, match="not healthy after 20s"):
        hf_launch.wait_for_server("http://x", 20, poll_s=10, probe=lambda _: False, sleep=lambda _: None)


def test_num_generations_reaches_the_config(tmp_path, diag):
    assert hf_launch.main(diag_argv(tmp_path, diag, "--num-generations", "8", "--max-turns", "12",
                                    "--rollout-max-tokens", "2048",
                                    "--max-observation-chars", "6000")) == 0
    config = json.loads((tmp_path / "stage" / "runs" / "diag-v1" / "config.yaml").read_text())
    assert config["num_generations"] == 8 and config["max_turns"] == 12 and config["rollout_max_tokens"] == 2048
    assert config["environment_kwargs"]["max_observation_chars"] == 6000 and config["logging_steps"] == 1
    with pytest.raises((SystemExit, ValueError)):
        hf_launch.main(diag_argv(tmp_path / "bad", diag, "--num-generations", "3"))  # 8 rows/step not divisible


def test_optimizer_and_sampling_flags_reach_the_config(tmp_path, diag):
    assert hf_launch.main(diag_argv(tmp_path, diag, "--num-generations", "8", "--grad-accum", "16",
                                    "--learning-rate", "1e-6", "--beta", "0.04",
                                    "--rollout-temperature", "1.0")) == 0
    config = json.loads((tmp_path / "stage" / "runs" / "diag-v1" / "config.yaml").read_text())
    assert config["gradient_accumulation_steps"] == 16 and config["learning_rate"] == 1e-6
    assert config["beta"] == 0.04 and config["rollout_temperature"] == 1.0
    with pytest.raises((SystemExit, ValueError)):
        hf_launch.main(diag_argv(tmp_path / "neg", diag, "--beta", "-1"))


def test_seed_reaches_the_config(tmp_path, diag):
    assert hf_launch.main(diag_argv(tmp_path, diag, "--seed", "7")) == 0
    config = json.loads((tmp_path / "stage" / "runs" / "diag-v1" / "config.yaml").read_text())
    assert config["seed"] == 7
