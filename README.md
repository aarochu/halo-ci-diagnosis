# halo-ci-diagnosis: training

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
| HF Jobs launcher below (stages inputs, writes config + `submit.sh`) | verified locally, incl. all 49 real cases (no job submitted) |
| 4b below (single-host launcher: writes config + compose files, prints commands) | verified locally (no Docker run) |
| 5-8 below (Modal trainer launch, resume, checkpoint download) | **not yet run**; not the recommended training route |

Training has run on HF Jobs: run diag-v5 (100 steps, CI diagnosis) is the first that did not collapse. Its exact
launch command, settings, results and the fixes from earlier failed runs are in
[docs/runs/diag-v5.md](docs/runs/diag-v5.md). On 13 held-out cases from unseen repositories it beats the base model
(mean reward 0.36 at checkpoints 50/75 vs 0.20). Checkpoint sweeps, seeds and the KL sweep: [docs/experiments.md](docs/experiments.md).

**Where training runs.** Halo's environmental GRPO pushes weights from the trainer to a separate vLLM server over an
NCCL group (IPv4 only, trainer binds port 51216), and the two need different, ABI-incompatible images. The competition
credits map onto that like this:

| Credit | Used for |
|---|---|
| Hugging Face | **Training compute**: server and trainer as two HF Jobs in one network group (Halo's own recipe) |
| Modal | Rollout sandboxes (Halo's `modal` backend, default); the no-training run-through on real Halo (`modal_eval.py`) |
| Baseten | Alternative rollout sandbox (`--sandbox-backend baseten`) |
| OpenAI / OpenRouter / Mistral | The model behind the teammate's diagnosis grader (LLM judge); passed as `--secret` names |
| White Circle | Possible extra reward term later (Halo's `whitecircle` scorer flags policies; it is not the pass/fail grader) |

A single GPU host with Docker (step 4b) works too. Modal cannot host the server/trainer pair across containers, so
`modal_launch.py` is not the training route.

## Training on Hugging Face Jobs (verified: see [docs/runs/diag-v5.md](docs/runs/diag-v5.md))

Needs: the competition's HF credits claimed (150 per participant: a coupon link credits your personal account, an
organization invite credits the organization; check Settings → Billing → Credits), a **Write** token (fine-grained
tokens also need `job.write`), `pip install -U "huggingface_hub>=1.8.0"`, a **private** bucket in the account that holds
the credits (`hf buckets create halo-runs --private`), Modal API token values for the sandboxes, and the grader package
from the teammate.

If the credits are on an organization, pass `--namespace ORG` and a bucket under it (`--bucket ORG/halo-runs`): both
jobs then bill the organization. Without `--namespace`, jobs bill your personal account. A bucket outside the
namespace is refused.

```bash
python -m repair_training.hf_launch --run-id diag-v1 --reward-mode repair --task ci_diagnosis \
  --bucket <hf-user>/halo-runs \
  --dataset-path ci_exports/all/diagnosis_cases.jsonl --ci-dataset-root PATH/TO/ci-dataset-pipeline \
  --backend grader_pkg.backend:build --package PATH/TO/grader_pkg --secret OPENAI_API_KEY \
  --heldout-manifest PATH/TO/heldout_ids.json --max-steps 2 --save-steps 2
```

(`ci_exports/all` comes from step 3b with `--limit 0`; for patch repair use `--task repair` and a step-3 dataset.)

It validates the data and split against exactly the files it ships, then writes a stage directory (default
`hf_stage/<run-id>/`, gitignored) holding a snapshot of this package, the grader package, the data, the CI bundle, the
Halo config, a manifest and `submit.sh`. It starts nothing. `bash hf_stage/<run-id>/submit.sh` submits two jobs:

1. `<run-id>-vllm` on `h200`: `vllm serve` in `halo:vllm-0.32.0-1.3.0` with every flag weight sync needs, network
   alias `vllm`.
2. `<run-id>-trainer` on `h200` by default (one GPU, enough for a smoke run; `--trainer-flavor h200x2/x4/x8` for
   real runs) in `halo:hopper-1.3.0`: the stage mounted read-only at `/inputs`, the bucket at
   `/outputs`. It first runs a preflight that refuses to overwrite a run in the bucket (or checks a `--resume` matches
   the original), waits up to 30 minutes for the server, and checks it like Halo's own startup check. Then `torchrun`.

Secrets are passed by name (`HF_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, plus each `--secret`); `hf` reads the
values from your local environment, and nothing writes them to disk. Both jobs bill until they end. **The server job
does not stop when training ends**: it runs until `--timeout` (default 4h). After a smoke run, check `hf jobs ls` and
`hf jobs cancel <id>` the server (add `--namespace ORG` if you used one). Check prices with `hf jobs hardware` against
the 150 credits. Checkpoints land in the bucket under
`checkpoints/<run-id>`.

## Layout

```
repair_training/
  interfaces.py    dataset row, grader / provisioner contracts, loader, held-out check
  reward.py        repair and cost-aware reward
  scoring.py       submit_patch(): the one place a patch goes to the grader
  runconfig.py     per-run Halo config, run planning, pre-launch checks
  halo_env.py      Halo environments "repair" and "ci_diagnosis" (imports Halo; runs inside the Halo image)
  train_entry.py   torchrun entry point (registers the environments, runs Halo's trainer)
  modal_launch.py  Modal launcher (trainer only; see "Where training can run")
  hf_launch.py     Hugging Face Jobs launcher: server + trainer jobs in one network group, in-job preflight
  host_launch.py   single-GPU-host launcher: trainer + vLLM server containers, NCCL weight sync
  rollout_server.py  vllm serve flags Halo needs, and a live check of a running server
  modal_rollout_server.py  HTTP-only vLLM server on Modal (no weight sync, API-key auth)
  modal_eval.py    run-through on Modal: real Halo episodes against the served base model, no training
  eval_entry.py    Halo's eval_env with our environments registered
  standin_grader.py  citation-only STAND-IN grader for plumbing runs (training refuses it)
.env.example       every variable the launchers read (names only; copy to the gitignored .env)
  ci_dataset.py    CI incident bundle -> diagnosis cases (validation, evidence allowlist, export)
  diagnosis.py     submit_diagnosis(): diagnosis + citations to a diagnosis grader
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

Expect `80 passed, 2 skipped` (the two skipped tests need the CI dataset; see step 3b). These cover the reward and
failure cases, patch extraction against a real temporary git repo, the data loader, the held-out check, overwrite/resume
guards, run planning, the diagnosis environment's evidence boundary, the server flags and both launchers. They
use a stub grader and a stub of Halo's API, so they prove our code's logic, not that real Halo, vLLM or Modal work.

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

### 3b. CI diagnosis pilot (Allan's CI incident bundle)

Unzip the bundle outside the repo, or into `ci-dataset-pipeline/`, which is gitignored. Then validate it and export one
reviewed case. The export goes to `ci_exports/`, which is also gitignored:

```bash
python -m repair_training.ci_dataset --dataset PATH/TO/ci-dataset-pipeline --out ci_exports/pilot --limit 1
```

The command prints verified counts, eligible and rejected cases with reasons, and the selected id. Useful options:

- `--limit 0` exports every eligible case.
- `--case-id ID` picks a specific case.
- `--heldout-manifest FILE` refuses held-out incidents, plus their whole repository and dedup group.
- `--show-rejected` lists every rejection.

Omit `--out` to validate only.

To include the real-data local integration check in the tests (`82 passed`):

```powershell
$env:CI_DATASET_DIR = "PATH\TO\ci-dataset-pipeline"; python -m pytest tests -q
```

Details, including the diagnosis grader contract, are in [docs/TRAINING.md](docs/TRAINING.md#ci-diagnosis-task-pilot).

### 4. Check the launcher parses (needs `pip install modal`)

```bash
python -m modal run -m repair_training.modal_launch --help
```

Lists the launch flags. Verified with modal 1.7.0. Note: `--dry-run` on a real `modal run` still builds the Modal app
and image; use step 2 for a side-effect-free preview.

## Single-GPU-host training (not yet run on a GPU host)

### 4b. Prepare a run on the host

Needs a Linux host with Docker and the NVIDIA runtime, a Halo checkout at commit `a0534019`, and this repo. Everything
the trainer reads (dataset, CI bundle, held-out manifest, grader package) must sit under `--scratch`, which is mounted
at the same path in both containers.

```bash
python -m repair_training.host_launch --run-id diag-v1 --reward-mode repair --task ci_diagnosis \
  --halo-repo /opt/halo --scratch /data/halo --gpus 8 --server-gpus 1 --gpu-kind H100 \
  --dataset-path /data/halo/data/diagnosis_cases.jsonl --ci-dataset-root /data/halo/ci-dataset-pipeline \
  --backend grader_pkg.backend:build --extra-pythonpath /data/halo/pkgs \
  --heldout-manifest /data/halo/data/heldout_ids.json --max-steps 2 --save-steps 2
```

For the diagnosis task, make the dataset file with step 3b's `--out` (its `diagnosis_cases.jsonl`). For patch repair use
`--task repair` and a step-3 dataset. The command validates the data and split, refuses to overwrite a run, writes
`config.yaml`, `manifest.json`, `compose.env` and `docker-compose.repair.yml` under `<scratch>/runs/<run-id>/`, and prints
four commands: start the vLLM server on the last GPU(s), check it, run `torchrun` in the trainer container, stop.
It starts nothing itself.

The check step can be run against any server:

```bash
python -m repair_training.rollout_server --url http://localhost:8000 --model Qwen/Qwen3-4B-Instruct-2507
```

It reports whether the server carries Halo's patches, returns token ids in logprobs, and parses tool calls, which is
what Halo's preflight looks at before spending trainer GPU time.

### 4c. HTTP-only server on Modal (optional, bills a GPU while up)

```bash
modal secret create rollout-api-key VLLM_API_KEY=<long random string>   # once
ROLLOUT_MODEL=Qwen/Qwen3-4B-Instruct-2507 modal serve -m repair_training.modal_rollout_server
```

Serves the model in Halo's vLLM image without weight sync. The URL is public, but every `/v1` route needs
`Authorization: Bearer $VLLM_API_KEY` (vLLM's own API key, which Halo's eval client sends); the server refuses to
start without the key. Use it for evals and smoke checks, not training. Ctrl-C stops it.

## Run-through on Modal today: real Halo episodes, no training (not yet run)

Runs everything a training rollout runs except the gradient step and weight sync: the base model served on one H100,
Halo's own episode loop (`eval_env`, the same `play_episode` training uses) built from our training config, the
`ci_diagnosis` environment writing evidence into Modal sandboxes, the tool calls, reply parsing and citation checks.
It is the first contact with real Halo, and it gives the base model's score before training.

```bash
modal secret create rollout-api-key VLLM_API_KEY=<long random string>   # once
modal secret create huggingface-secret HF_TOKEN=<token>                 # once
python -m repair_training.ci_dataset --dataset PATH/TO/ci-dataset-pipeline --out ci_exports/all --limit 0
modal run -m repair_training.modal_eval --dataset-path ci_exports/all/diagnosis_cases.jsonl \
  --ci-dataset-root PATH/TO/ci-dataset-pipeline --num-examples 5
```

It stages and validates the inputs exactly as `hf_launch.py` does, uploads them to the Modal Volume `halo-eval`, starts
the server and a CPU function in Halo's trainer image, waits for the server, refuses it if it answers without a key,
runs the preflight check, then the eval. Results, trajectories and the eval log land in the volume:
`modal volume get halo-eval results/diag-eval ./eval-diag-eval`. The GPU stops when the command ends (Ctrl-C included).
Options: `--run-id` (one per run; reuse is refused), `--num-examples 0` for all 49, `--max-workers`.

**The grader is a stand-in** (`repair_training.standin_grader`) until the teammate's lands: it passes every submission
whose citations are valid and were opened, so "success" means the episode ran end to end with evidence-backed output,
not that the root cause is right. Every training launcher refuses it. Swap in the real one with
`--backend their_pkg.module:factory --package PATH/TO/their_pkg`.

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
- a weight-sync vLLM rollout server reachable from the trainer over IPv4 with NCCL (not possible from another Modal
  container; see "Where training can run");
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
