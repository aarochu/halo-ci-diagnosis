# Training scaffold (issue -> patch agent, Halo environmental GRPO)

Scope: rollout -> patch submission -> grader response -> reward -> checkpoint save. Data collection, the production
sandbox/grader, held-out evals and the write-up are other people's/later. Halo pin: commit `a0534019` (the one the
Modal cookbook links).

## Layout

| File | Role | Imports Halo? |
|---|---|---|
| `repair_training/interfaces.py` | dataset row, `PatchGrader`, `WorkspaceProvisioner`, `TrainingBackend` (the hand-off contract) | no |
| `repair_training/reward.py` | repair / cost-aware reward, usage + units | no |
| `repair_training/scoring.py` | `submit_patch(case_id, patch, usage, grader, cfg)` | no |
| `repair_training/runconfig.py` | per-run Halo config for both variants | no |
| `repair_training/halo_env.py` | `repair` environment (a `SweEnvironment` subclass) | yes |
| `repair_training/train_entry.py` | torchrun wrapper: register env, run Halo's GRPO main | yes |
| `repair_training/modal_launch.py` | Modal launcher (trainer GPUs, volume, secrets) | modal |
| `tests/test_smoke.py` | local smoke check (stub grader + stub agent) | no |

## Why this shape (Halo integration, verified by reading source/docs)

The pinned Modal cookbook only covers **SFT**. For RL, Halo's supported custom hook is *environmental GRPO*
(`agent-docs/training-methods/async-grpo/environments/custom.md`): subclass an environment, register it with
`register_environment`, launch a wrapper under `torchrun`. `_grade_episode` returns an `EpisodeGrade` (objective in
[0,1] plus declared shaping terms); `_invalid_grade` marks an episode `episode_invalid`, which removes it from the GRPO
baseline and from the loss. Rollout code execution (`sandbox_backend`) is configured separately from training GPUs.

Gotcha handled: `NativeToolUseEnvironment` pays +0.05 per successful tool call by default. `RepairEnvironment` forces
all tool/turn pricing to 0 (and refuses non-zero values) so the reward is exactly pass/fail (+ efficiency bonus).

## What your teammate supplies

**1. Dataset** - JSONL, one row per case, all non-empty strings:

```json
{"prompt": "<issue text>", "case_id": "toy-001", "repo": "owner/name", "base_commit": "abc1234def",
 "env_ref": "<setup/image reference>", "grader_ref": "<opaque grader pointer>"}
```

`prompt` is the only thing the model sees. The other columns reach the environment as Halo `context`
(`context_fields`). `python -c "from repair_training.interfaces import load_cases; print(len(load_cases('train.jsonl')))"`
validates a file (hex `base_commit`, unique `case_id`).

**2. A backend module** exposing a factory (`--backend your_pkg.backend:build_backend`):

```python
from repair_training.interfaces import GraderVerdict, GraderError, TrainingBackend

class Provisioner:
    def provision(self, session, case):   # session = Halo SandboxSession (write_file/run/...)
        ...  # check out case.repo @ case.base_commit at the session's working-directory root (git must work)
             # NEVER put tests, reference fixes, credentials or case.grader_ref in the session

class Grader:
    def grade(self, case_id, patch):      # receives ONLY the case id and the unified git diff
        ...  # apply to a clean copy, run protected tests -> GraderVerdict(passed=True/False, detail="")
             # raise GraderError (or anything) if no verdict could be produced: that is NOT a failed attempt

def build_backend():
    return TrainingBackend(provisioner=Provisioner(), grader=Grader())  # sandbox=None -> Halo builds it
```

Requirements on the sandbox backend: `bash` + `git` available and files persisting across calls. Per Halo's SWE doc
that excludes `remote` (files a command creates are not kept); use `modal`, `bubblewrap` or `baseten`.

**How the patch is taken:** when the agent ends the episode with a final reply, the environment runs
`git add -N -A && git diff --binary --no-color <base_commit>` in its workspace and submits that. An episode that ran out
of turns without a final reply counts as no submission (reward 0, grader not called). An empty or >1 MB diff is a failure
without a grader call. A grader outage/exception/malformed verdict, a provisioning failure, or a sandbox infra fault
makes the episode **invalid** (no reward, out of the baseline), never a zero-reward example.

## Reward

- `repair`: 1.0 on grader-confirmed pass, 0.0 on a graded failure.
- `cost_aware`: same gate; after a pass adds `max_efficiency_bonus * clamp(1 - cost/cost_budget, 0, 1)` (default max
  0.2, so a pass always beats a failure).
- Cost units: `input_tokens/1000*1.0 + output_tokens/1000*4.0 + tool_calls*0.5` (1 unit = 1k input tokens). Input =
  prompt tokens summed over assistant turns, output = sampled tokens summed over assistant turns, tool_calls = executed
  calls. **These weights and the 300-unit budget are placeholders** - calibrate on the first rollouts (`RewardConfig`).
- Usage the harness didn't report is `None`, not 0: the bonus is withheld and `efficiency/usage_missing` = 1. Reported
  usage is logged as `usage/{input_tokens,output_tokens,tool_calls}` (absent when unknown). Components log as
  `reward/objective` and `reward/efficiency_bonus` (0.0 in repair mode, so the two runs are comparable); pass rate logs as
  `outcome/solve_rate`; grader errors as `episode/grader_error`.

## Commands

Local (no GPU, no credits; stub grader + stub agent only):

```powershell
python -m pytest tests -q
python -m repair_training.runconfig --run-id repair-v1 --reward-mode repair
python -m repair_training.runconfig --run-id cost-v1 --reward-mode cost_aware
```

Modal (not run; needs `pip install modal`, `modal setup`, `modal secret create huggingface-secret HF_TOKEN=...`).
Both variants start from the same `--base-model` (default `Qwen/Qwen3-4B-Instruct-2507`, the cookbook's small model;
the competition model is still open) and write to `/mnt/halo/checkpoints/<run-id>` on Volume `halo-runs`:

```powershell
modal volume put halo-runs train.jsonl /data/train.jsonl
modal volume put halo-runs heldout_ids.json /data/heldout_ids.json
modal run -m repair_training.modal_launch --run-id repair-v1 --reward-mode repair --backend your_pkg.backend:build_backend --rollout-server-url http://SERVER:8000 --heldout-manifest /mnt/halo/data/heldout_ids.json --max-steps 2 --save-steps 2
modal run -m repair_training.modal_launch --run-id cost-v1 --reward-mode cost_aware --backend your_pkg.backend:build_backend --rollout-server-url http://SERVER:8000 --heldout-manifest /mnt/halo/data/heldout_ids.json --max-steps 2 --save-steps 2
modal volume ls halo-runs /checkpoints/repair-v1
```

`--dry-run` is NOT free: `modal run` still builds the app (contacts Modal, builds the image). For a side-effect-free
preview use `python -m repair_training.runconfig ...` locally.

Guards (all run in the container before `torchrun`, via `prepare_run`): the dataset is strictly validated (bad rows, duplicate
ids, grading-material columns, grader refs inside issue text are errors with line numbers); a held-out id manifest
(`--heldout-manifest`, JSON list/`{"case_ids": [...]}`/JSONL) is required and any overlap aborts (`--no-heldout-check` is an
explicit, recorded opt-out); a run refuses non-empty output/run dirs; `/mnt/halo/runs/<run-id>/manifest.json` records the
dataset sha256, case count, held-out manifest hash, base model, reward mode and rollout plan. `--resume` continues the
*same* run (same dataset hash/mode/base model) via Halo's `resume_from_checkpoint: true`. A short run saves at its last
step (`save_steps` is capped at `max_steps`; `max_steps` must be a multiple of it).

Hub publishing is off unless `--publish-hub-model-id` is given, and refuses a `--base-model` under the checkpoint root.
Note Halo also carves `test_size: 0.05` of the *training file* into its own eval split; that is not your held-out set.

## CI diagnosis task (pilot)

This is a second task, alongside patch repair and separate from it. The case is one failed CI job. The agent inspects
the evidence and submits a root cause with citations. The data is Allan's `ci-dataset-pipeline` bundle. The bundle and
any exports stay out of Git.

**Adapter.** `repair_training/ci_dataset.py` reads the local bundle. It re-checks the same things as `pipeline.validate`:

- the contract, provenance and shard digests, and the dataset fingerprint;
- required fields and unique incident and asset ids;
- that every failed, healthy, uncertainty and supervision view joins to an incident;
- that each `(incident_id, view)` key is unique.

Every incident is either eligible or rejected with a reason. A case is eligible only if all of these hold:

- it is `cause_reviewed`, with a non-null diagnosis that is usable and marked trusted;
- there is a matching failed-view `reviewed_diagnosis` supervision row;
- every asset on the allowlist resolves, is digest-checked and is observation-only, and the allowlist includes the failed
  log;
- it is not in an evaluation repository;
- it is not held out. Held-out filtering is by incident, repository and dedup group, so all views of an incident and
  its repository stay on one side.

Cases with known context gaps stay eligible but are picked last. A pilot row is
`{prompt, case_id, task: "ci_diagnosis", split_group, evidence_manifest}`. This is deliberately not the patch-repair
`TrainingCase` schema.

**Evidence boundary.** The allowlist is the failed view's `available_asset_ids` plus `past_evidence_asset_ids`.
`EvidenceStore.read` denies any other id: the recovery diff, recovered logs and configs, assets that are visible but
unlisted, and other incidents' assets. `materialize(dest)` writes only allowlisted files, decoded, to
`dest/evidence/<asset-id>.txt`. That is what a provisioner should put in the agent's workspace.

The following are read only to decide eligibility and never reach the prompt, the row or the workspace: diagnoses,
supervision, heuristic signals, upstream categories and provenance. The prompt also tells the model to treat archive
text as data.

**Submission and scoring.** `repair_training/diagnosis.py` handles the submission. The agent's final reply carries:

```json
{"root_cause": "...", "citations": [{"asset_id": "log:failed:...", "lines": [first, last]}], "missing_information": ["..."]}
```

`submit_diagnosis` treats these as policy failures: reward 0, the grader is not called, and the example stays valid.

- an unparseable reply;
- an empty root cause;
- no citations;
- citing an asset that is not allowlisted;
- citing an asset the agent never opened. Opening is `EvidenceStore.inspected`, or in a sandbox
  `inspected_from_commands` (the file name appears in an executed command);
- a line range that falls outside the file.

Grader exceptions and malformed verdicts become `status="error"`, which marks the episode invalid. It uses the same
`ScoredEpisode`, `RewardConfig` and both reward modes as patch repair.

**What the diagnosis grader must provide.** This is the sandbox/grader owner's part, and it is still missing:

```python
class DiagnosisGrader:
    def grade_diagnosis(self, case_id: str, submission: DiagnosisSubmission) -> GraderVerdict:
        # case_id == incident_id. Load the reviewed target yourself from supervision.jsonl (view "failed",
        # target_type "reviewed_diagnosis"); training never sends it.
        # submission.root_cause: str; submission.citations: tuple[Citation(asset_id, first_line, last_line)], already
        # checked to be allowlisted, inspected and in range; submission.missing_information: tuple[str].
        # Return GraderVerdict(passed: bool, detail: str): does the root cause match the reviewed cause, and do the
        # cited lines support it? Raise (GraderError or anything) when no verdict is possible: never return False
        # for an outage.
```

Decide and document the matching rule: an LLM judge with a rubric, or reviewed keywords and cited spans. Also decide
whether `missing_information` is scored. The pass bar is the grader's to set; training only needs the bool.

**Local status.** `tests/test_ci_diagnosis.py` uses a stub grader and a stub agent, and lives in the tests only.

- It runs on a generated synthetic bundle always.
- With `CI_DATASET_DIR=<bundle>` it also runs on the real handoff.

**Halo environment.** `DiagnosisEnvironment` (registered as `ci_diagnosis` in `halo_env.py`) does the episode:

- Provisioning writes only the case's allowlisted evidence into `evidence/` in the sandbox. Supervisor-only assets
  (recovery diff, reviewed cause) are never written.
- An asset counts as inspected only if its file name appears in a tool call that was executed (has a tool reply).
- The final reply is parsed for the last JSON object (`root_cause`, `citations`, `missing_information`); citations must
  name allowlisted, inspected assets with in-range lines before the grader sees them.
- No final reply scores 0; a grader exception marks the episode invalid; a case not in the eligible set is invalid.

Tested with the stub Halo and stub grader, including the real pilot case: its workspace held only the job config and
failed log, and the citation `log:failed:637a43a0b977` lines 933-935 reached the grader.

Not done yet: no rollout with real Halo, and no real diagnosis grader has run.

**Patch repair from this archive.** It is not replayable as it stands. Each incident has failed and recovered trigger
SHAs, logs, job configs and a historical recovery diff. It has no execution environment: no container image, no pinned
toolchain or dependencies. Its causes were not replayed locally (`local_causal_replay: not_run`). Five of the reviewed
incidents have unresolved PR-merge execution revisions.

A recovery diff shows what fixed the job once. It does not show that a new patch can be graded. Each case would need
these before it can be used:

- a runnable environment pinned to the failed revision;
- the exact build or test command;
- an executed check that the failed revision fails and the failed revision plus the recovery diff passes in that
  environment;
- the test or command selection the grader runs, kept out of the workspace;
- a license and secret review.

## What remains before the first real run

1. **Smoke-run on Hugging Face Jobs.** Topology decision: environmental GRPO needs a separate vLLM server
   (`halo:vllm-0.32.0-1.3.0`, the same Halo release as the `1.3.0` trainer images; the trainer refuses another
   release's server) on GPUs disjoint from the trainer's, in an NCCL weight-sync group (IPv4 only, trainer binds group
   port 51216, server needs `VLLM_SERVER_DEV_MODE=1`, so a private network only). The images cannot share a container
   and Modal containers cannot form that group. `hf_launch.py` follows Halo's documented HF Jobs recipe (two jobs, one
   network group); `host_launch.py` is the same pair on one Docker host. Halo's recipe is for online GRPO; ours is
   environmental GRPO, whose weight sync also crosses the two jobs: the trainer advertises its IPv4 route to the server
   by default (`VLLM_GROUP_HOST` overrides it). Unverified until a 2-step run. Also check that HF network groups allow
   port 51216 between jobs and that `NCCL_SOCKET_IFNAME=^docker,veth` leaves the job's real interface usable.
   `rollout_server.py` holds the flags and the live preflight check; `modal_rollout_server.py` is an HTTP-only Modal
   server for eval-env. None of this has run against HF Jobs, Docker, vLLM or NCCL yet.
2. **Real backend** from the teammate (dataset, provisioner, grader, sandbox) as described above. For CI diagnosis, a
   `grade_diagnosis` grader and Allan's held-out manifest.
3. **First contact with real Halo** (nothing in `halo_env.py` has executed yet): `modal_eval.py` does this on Modal
   (README "Run-through on Modal today"): Halo's `eval_env` under our training config, against the served base model,
   with Modal sandboxes and the stand-in grader. Unverified: that the Halo trainer image runs as a Modal CPU function,
   that a Modal sandbox can be created from inside a Modal function with the container's own credentials, and that
   vLLM enforces `VLLM_API_KEY` from its environment (the eval refuses an open server either way). Check:
   the env builds from `environment_kwargs`; `token_ids`/`prompt_token_ids` are populated (else the cost bonus is always
   withheld); the bash `git diff` output is not truncated for large patches; the trainer accepts the dataset columns.
4. **Server flags for the chosen model.** `rollout_server.py` sets the load-bearing ones; the tool-call parser
   (`hermes` default, `--tool-parser`) must match the model.
5. **Calibrate** `RewardConfig` cost weights/budget and the efficiency cap from first rollouts.
6. **Confirm checkpoint save** at end of a short run (`save_strategy: steps` is set; the GRPO script's final-save and
   `push_to_hub` behavior were not verified) and that `volume.commit()` persisted it.
7. **Modal sandboxes from the trainer job** (untested): `hf_launch.py` passes `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` as
   HF secrets and sets `HALO_SANDBOX_BACKEND=modal`, `HALO_SANDBOX_REPL=1` (what `whitehalo` sets). Check sandbox
   start-up latency per rollout. Grader keys go in by name with `--secret`.
8. Known limitation: grading runs synchronously inside the (sync) environment, so a slow grader blocks that rollout
   actor. Fine for a smoke run; revisit if throughput suffers.
