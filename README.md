# halo-swebench: training

Training scaffold for a coding agent that reads a repository issue, edits the repo and submits a git diff. It trains on
[Halo](https://github.com/whitecircle/halo)'s environmental GRPO (pinned commit `a0534019`) and launches on Modal. An
independent grader decides pass or fail; two reward variants are supported:

- `repair`: 1.0 for a grader-confirmed pass, 0.0 for a graded failure.
- `cost_aware`: the same, plus a capped efficiency bonus paid only after a pass.

Both variants start from the same original checkpoint and write to separate run directories. Design, interfaces and
reward units are in [docs/TRAINING.md](docs/TRAINING.md).

## Status

| Step | Status |
|---|---|
| 1-4 below (tests, config preview, dataset check, launcher CLI) | verified locally |
| 5-8 below (Modal setup, launch, resume, checkpoint download) | **not yet run**: need a Modal account, a rollout server and the teammate's grader backend |

A real training rollout has not run yet. See "What remains" in [docs/TRAINING.md](docs/TRAINING.md).

## Layout

```
repair_training/
  interfaces.py    dataset row, grader / provisioner contracts, loader, held-out check
  reward.py        repair and cost-aware reward
  scoring.py       submit_patch(): the one place a patch goes to the grader
  runconfig.py     per-run Halo config, run planning, pre-launch checks
  halo_env.py      Halo environment (imports Halo; runs inside the Halo image)
  train_entry.py   torchrun entry point (registers the environment, runs Halo's trainer)
  modal_launch.py  Modal launcher
tests/             local checks (stub grader, stub of Halo's API, temp data only)
docs/TRAINING.md   hand-off contract for data and grader, reward details, open items
```

## Local steps (no GPU, no credentials)

Requirements: Python 3.10+, `pytest`, and `git` + `bash` on `PATH` (the environment tests build a temporary git repo).
Run everything from the repository root.

### 1. Run the tests

```bash
python -m pytest tests -q
```

Expect `35 passed`. These cover the reward and failure cases, patch extraction against a real temporary git repo, the
data loader, the held-out check, overwrite/resume guards and run planning. They use a stub grader and a stub of Halo's
API, so they prove our code's logic, not that real Halo or Modal work.

### 2. Preview a run config

```bash
python -m repair_training.runconfig --run-id repair-v1 --reward-mode repair
python -m repair_training.runconfig --run-id cost-v1 --reward-mode cost_aware
```

Prints the Halo config each run would use. The two differ only in `output_dir` and `environment_kwargs` (reward mode and
bonus settings). Options: `--base-model`, `--dataset-path`, `--backend`, `--rollout-server-url`, `--gpu`, `--max-steps`.
This has no side effects.

### 3. Check a dataset

The dataset is JSONL, one case per line, every field a non-empty string:

```json
{"prompt": "<issue text>", "case_id": "toy-001", "repo": "owner/name", "base_commit": "abc1234def", "env_ref": "<setup ref>", "grader_ref": "<grader ref>"}
```

```bash
python -c "from repair_training.interfaces import load_cases; print(len(load_cases('tests/fixtures/smoke_cases.jsonl')), 'cases ok')"
```

Replace the path with your file. Any bad row, duplicate `case_id`, grading-material column (`patch`, `test_patch`, ...)
or grader reference inside the issue text is an error, reported with its line number. Measured: 10,000 cases load in
about 0.2 s and 25 MB.

### 4. Check the launcher parses (needs `pip install modal`)

```bash
python -m modal run -m repair_training.modal_launch --help
```

Lists the launch flags. Verified with modal 1.7.0. Note: `--dry-run` on a real `modal run` still builds the Modal app
and image; use step 2 for a side-effect-free preview.

## Modal steps (not yet verified)

### 5. One-time setup

```bash
pip install modal
modal setup
modal secret create huggingface-secret HF_TOKEN=<your token>
modal volume put halo-runs train.jsonl /data/train.jsonl
modal volume put halo-runs heldout_ids.json /data/heldout_ids.json
```

`heldout_ids.json` is the held-out split: a JSON list of case ids (or `{"case_ids": [...]}`). Training refuses to start
if any of those ids is in the training file.

You also need:
- a vLLM rollout server reachable from the trainer (not provided here, and not covered by Halo's Modal cookbook);
- the teammate's backend module exposing `build_backend()` (see [docs/TRAINING.md](docs/TRAINING.md)).

Launcher settings read from the environment when you run `modal run`:

| Variable | Default | Meaning |
|---|---|---|
| `HALO_MODAL_GPU` | `H100:4` | trainer GPUs (`H100`, `H200`, `B200`, optionally `:N`); picks the Halo image |
| `HALO_MODAL_TIMEOUT_HOURS` | `4` | function timeout |
| `HALO_GRADER_SECRET` | unset | name of a Modal Secret with grader credentials |
| `HALO_EXTRA_SOURCES` | unset | comma-separated local packages to ship (the backend module) |

### 6. Launch the two runs

```bash
modal run -m repair_training.modal_launch --run-id repair-v1 --reward-mode repair \
  --backend your_pkg.backend:build_backend --rollout-server-url http://SERVER:8000 \
  --heldout-manifest /mnt/halo/data/heldout_ids.json --max-steps 2 --save-steps 2

modal run -m repair_training.modal_launch --run-id cost-v1 --reward-mode cost_aware \
  --backend your_pkg.backend:build_backend --rollout-server-url http://SERVER:8000 \
  --heldout-manifest /mnt/halo/data/heldout_ids.json --max-steps 2 --save-steps 2
```

`--max-steps 2 --save-steps 2` is a smoke run that should end with one checkpoint. Drop them for the defaults (200 steps,
a checkpoint every 50). Before training starts, each run validates the dataset, checks the held-out split, refuses an
output directory that already has files, and writes `/mnt/halo/runs/<run-id>/manifest.json` (dataset hash, case count,
base model, reward mode, rollout plan). If the held-out manifest does not exist yet, `--no-heldout-check` skips the
check and the manifest records that it was skipped. Hub publishing happens only with `--publish-hub-model-id`.

### 7. Resume an interrupted run

```bash
modal run -m repair_training.modal_launch --run-id repair-v1 --reward-mode repair \
  --backend your_pkg.backend:build_backend --rollout-server-url http://SERVER:8000 \
  --heldout-manifest /mnt/halo/data/heldout_ids.json --resume
```

Resume is refused unless the run id, reward mode, base model and dataset hash match the original run.

### 8. Inspect and download checkpoints

```bash
modal volume ls halo-runs /checkpoints/repair-v1
modal volume get halo-runs /checkpoints/repair-v1 ./repair-v1
```
