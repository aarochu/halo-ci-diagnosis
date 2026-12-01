"""Data-path and launch-preparation checks. All data is generated into pytest's tmp_path (nothing synthetic is stored
in the repo). Exercises loader, split guard, run preparation and planning; launches nothing."""

import json
from pathlib import Path

import pytest

from repair_training.interfaces import assert_disjoint, load_cases, load_id_manifest, scan_cases
from repair_training.runconfig import RunConfig, build_halo_config, plan_run, prepare_run


def row(i, **over):
    r = {"prompt": f"issue {i}", "case_id": f"c{i:05d}", "repo": "o/r", "base_commit": f"{i:07x}",
         "env_ref": f"env{i}", "grader_ref": f"g{i}"}
    r.update(over)
    return r


def write(path: Path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def cfg(tmp_path, data, **kw):
    kw.setdefault("heldout_manifest", "")
    return RunConfig(run_id="r1", reward_mode="repair", backend="p.m:f", dataset_path=str(data),
                     checkpoint_root=str(tmp_path / "ckpt"), **kw)


def test_scan_reports_every_bad_row_with_line_numbers_and_never_drops_silently(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join([
        json.dumps(row(1)), "{not json", json.dumps(row(1)),  # duplicate id
        json.dumps(row(2, test_patch="secret")),  # grading material column
        json.dumps(row(3, prompt="uses g3 inside")),  # grader ref leaked into the issue text
        json.dumps(row(4, base_commit="main")), json.dumps(row(5)),
    ]), encoding="utf-8")
    cases, errors = scan_cases(p)
    assert [c.case_id for c in cases] == ["c00001", "c00005"]
    assert [n for n, _ in errors] == [2, 3, 4, 5, 6]
    with pytest.raises(ValueError, match="5 invalid row"):
        load_cases(p)


def test_heldout_overlap_is_refused_and_manifest_formats(tmp_path):
    data = write(tmp_path / "d.jsonl", [row(i) for i in range(5)])
    ids = tmp_path / "h.json"
    ids.write_text(json.dumps({"case_ids": ["c00003", "zzz"]}))
    assert load_id_manifest(ids) == {"c00003", "zzz"}
    (tmp_path / "h.jsonl").write_text('{"case_id":"c00001"}\n"c00002"\n')
    assert load_id_manifest(tmp_path / "h.jsonl") == {"c00001", "c00002"}
    with pytest.raises(ValueError, match="held-out"):
        assert_disjoint(load_cases(data), {"c00003"})


def test_prepare_run_requires_split_check_blocks_overlap_and_overwrites(tmp_path):
    data = write(tmp_path / "d.jsonl", [row(i) for i in range(8)])
    with pytest.raises(ValueError, match="heldout_manifest"):
        prepare_run(cfg(tmp_path, data), str(tmp_path / "vol"))  # no manifest and no explicit opt-out
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(["c00002"]))
    with pytest.raises(ValueError, match="held-out"):
        prepare_run(cfg(tmp_path, data, heldout_manifest=str(bad)), str(tmp_path / "vol"))
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps(["h1", "h2"]))
    run = cfg(tmp_path, data, heldout_manifest=str(ok))
    config_path = prepare_run(run, str(tmp_path / "vol"))
    manifest = json.loads((config_path.parent / "manifest.json").read_text())
    assert manifest["dataset_cases"] == 8 and manifest["heldout_checked"] and len(manifest["dataset_sha256"]) == 64
    assert manifest["base_model"] == run.base_model and manifest["plan"]["total_rollouts"] == 200 * 32
    with pytest.raises(ValueError, match="already has files"):  # a second launch never overwrites
        prepare_run(run, str(tmp_path / "vol"))


def test_resume_reuses_the_same_run_only(tmp_path):
    data = write(tmp_path / "d.jsonl", [row(i) for i in range(8)])
    run = cfg(tmp_path, data, no_heldout_check=True)
    prepare_run(run, str(tmp_path / "vol"))
    resumed = cfg(tmp_path, data, no_heldout_check=True, resume=True)
    assert build_halo_config(resumed)["resume_from_checkpoint"] is True
    assert prepare_run(resumed, str(tmp_path / "vol")).name == "config.resume.yaml"
    write(data, [row(i) for i in range(9)])  # dataset changed under the run
    with pytest.raises(ValueError, match="dataset_sha256"):
        prepare_run(resumed, str(tmp_path / "vol"))
    other = cfg(tmp_path, data, no_heldout_check=True, resume=True)
    object.__setattr__(other, "run_id", "other")
    with pytest.raises(ValueError, match="cannot resume"):
        prepare_run(other, str(tmp_path / "vol"))


def test_short_runs_still_checkpoint_and_odd_cadences_are_refused(tmp_path):
    assert build_halo_config(cfg(tmp_path, "x", max_steps=3))["save_steps"] == 3  # was 50 > 3: nothing saved
    with pytest.raises(ValueError, match="multiple of save_steps"):
        cfg(tmp_path, "x", max_steps=120)
    with pytest.raises(ValueError, match="divide by num_generations"):
        cfg(tmp_path, "x", num_generations=3)


def test_plan_keeps_dataset_size_and_rollouts_separate():
    run = RunConfig(run_id="r", reward_mode="repair", gpu="H100:4")
    p1k, p10k = plan_run(1_000, run), plan_run(10_000, run)
    assert p1k["total_rollouts"] == p10k["total_rollouts"] == 6400  # rollouts depend on max_steps, not dataset size
    assert p1k["epochs_over_dataset"] == pytest.approx(1.6) and p10k["epochs_over_dataset"] == pytest.approx(0.16)
