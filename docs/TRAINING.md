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

## What remains before the first real run

1. **Rollout server on Modal (gap).** Environmental GRPO needs a separate vLLM server (`halo:vllm-0.32.0` image,
   compose flags in `docker-compose.vllm.yml`) on GPUs disjoint from the trainer's, in an NCCL weight-sync group with the
   trainer (host networking, group port 51216). The Modal cookbook does not cover this and nothing here starts it. Decide
   the topology (e.g. both containers inside one Modal cluster, or a server elsewhere) and test it.
2. **Real backend** from the teammate (dataset, provisioner, grader, sandbox) as described above.
3. **First contact with real Halo** (nothing in `halo_env.py` has executed yet): import it in the Halo image, then
   `halo run eval-env --training_config <config> --dataset <rows>` against the served model on 1-2 real cases. Check:
   the env builds from `environment_kwargs`; `token_ids`/`prompt_token_ids` are populated (else the cost bonus is always
   withheld); the bash `git diff` output is not truncated for large patches; the trainer accepts the dataset columns.
4. **Server flags for the chosen model** (tool-call parser, `--return-tokens-as-token-ids`, etc.).
5. **Calibrate** `RewardConfig` cost weights/budget and the efficiency cap from first rollouts.
6. **Confirm checkpoint save** at end of a short run (`save_strategy: steps` is set; the GRPO script's final-save and
   `push_to_hub` behavior were not verified) and that `volume.commit()` persisted it.
7. **Modal credentials inside the container** for Halo's `modal` sandbox backend (untested), plus a Secret for grader
   credentials if the grader needs them (`HALO_GRADER_SECRET`).
8. Known limitation: grading runs synchronously inside the (sync) environment, so a slow grader blocks that rollout
   actor. Fine for a smoke run; revisit if throughput suffers.
