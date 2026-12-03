import ast
from pathlib import Path

import pytest

from repair_training import eval_sweep

RUN = "hf://buckets/me/halo-runs/checkpoints/diag-v6"


def test_each_checkpoint_gets_its_own_app_model_path_and_run_id():
    runs = eval_sweep.sweep_runs(RUN, [10, 20], "r1", include_base=True)
    assert [r["name"] for r in runs] == ["base", "step-10", "step-20"]
    assert len({r["env"]["EVAL_APP_NAME"] for r in runs}) == 3  # shared names steal each other's server URL
    assert runs[0]["env"]["ROLLOUT_MODEL"] == "" and runs[0]["args"] == []
    assert runs[1]["env"]["ROLLOUT_MODEL"] == "/mnt/halo/eval-models/diag-v6-checkpoint-10"
    assert runs[1]["args"] == ["--checkpoint", f"{RUN}/checkpoint-10", "--tokenizer-from", f"{RUN}/checkpoint-10"]
    with pytest.raises(ValueError):
        eval_sweep.sweep_runs("diag-v6", [10], "r1", False)


def test_eval_models_path_matches_modal_eval():
    tree = ast.parse((Path(__file__).parents[1] / "repair_training" / "modal_eval.py").read_text(encoding="utf-8"))
    value = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "EVAL_MODELS")
    assert value == eval_sweep.EVAL_MODELS


def test_dry_run_prints_one_command_per_eval_with_shared_args(capsys):
    assert eval_sweep.main(["--run-url", RUN, "--steps", "20,10", "--tag", "r1", "--include-base",
                            "--dataset-path", "d.jsonl", "--ci-dataset-root", "b", "--backend", "x:build",
                            "--dry-run", "--", "--num-samples", "4"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and all("--num-samples 4" in line and "--backend x:build" in line for line in lines)
    assert "checkpoint-10" in lines[1] and "checkpoint-20" in lines[2]  # sorted steps
    with pytest.raises(SystemExit):
        eval_sweep.main(["--run-url", RUN, "--steps", "ten", "--tag", "r", "--dataset-path", "d",
                         "--ci-dataset-root", "b", "--backend", "x", "--dry-run"])
