# Run diag-v5: CI diagnosis GRPO on Hugging Face Jobs

The first full training run that did not collapse. Code: commit `a9ecdd2` (run launched from that working tree).

| | |
|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507` |
| Task | `ci_diagnosis`: failed CI job -> cited root cause |
| Data | 36 training cases (`ci_exports/split-v1/train/diagnosis_cases.jsonl`); 13 held-out cases from 5 repositories (`ci_exports/split-v1/heldout_ids.json`, never trained on) |
| Grader | `repair_training.judge_grader:build`, judge `anthropic/claude-haiku-5.5` via OpenRouter |
| Hardware | 2 x H200 on HF Jobs (vLLM server + trainer), Modal sandboxes |
| Length | 100 steps, ~54 s/step, 1h31m training; 1,600 rollouts |
| Output | `hf://buckets/<hf-user>/halo-runs/checkpoints/diag-v5/checkpoint-{25,50,75,100}` |

## Launch command

```bash
python -m repair_training.hf_launch --run-id diag-v5 --reward-mode repair --task ci_diagnosis \
  --bucket <hf-user>/halo-runs \
  --dataset-path ci_exports/split-v1/train/diagnosis_cases.jsonl \
  --ci-dataset-root PATH/TO/ci-dataset-pipeline \
  --heldout-manifest ci_exports/split-v1/heldout_ids.json \
  --backend repair_training.judge_grader:build --secret OPENROUTER_API_KEY \
  --num-generations 8 --grad-accum 16 --max-steps 100 --save-steps 25 \
  --max-turns 12 --rollout-max-tokens 1024 --max-observation-chars 8000 \
  --learning-rate 1e-6 --beta 0.04 --rollout-temperature 1.0
bash hf_stage/diag-v5/submit.sh   # needs HF_TOKEN, MODAL_TOKEN_ID, MODAL_TOKEN_SECRET, OPENROUTER_API_KEY in the env
```

Validated first with the same flags plus `--smoke --max-steps 5 --save-steps 5` (run `diag-v5-smoke`).

## Reward

Judge verdict -> reward: correct root cause with supporting evidence 1.0 (+ efficiency bonus); correct cause, weak
evidence 0.5; any other well-formed answer with valid citations 0.1; no answer, malformed or invalid citations, or
citations spanning more than 200 lines 0.

## Results (training cases only)

| Steps | Mean reward | Entropy | KL | Degenerate groups |
|---|---|---|---|---|
| 1-10 | 0.17 | 0.16 | 0.07 | 25% |
| 21-30 | 0.31 | 0.13 | 0.12 | 45% |
| 41-50 | 0.31 | 0.10 | 0.10 | 65% |
| 61-70 | 0.42 | 0.14 | 0.14 | 35% |
| 91-100 | 0.40 | 0.13 | 0.17 | 40% |

![diag-v5 training metrics](diag-v5-metrics.png)

## Held-out evaluation

13 held-out cases (5 repositories never trained on), 4 attempts each, same judge, `--max-turns 12
--rollout-max-tokens 1024 --max-observation-chars 8000`, temperature 0.7, on Modal (`repair_training.modal_eval`
with `--checkpoint`). "Better/worse" counts cases whose mean reward beat/trailed the base model; p is a paired
sign-flip test over the 13 cases.

| Model | Mean reward | Pass (1.0) | Right cause (0.5) | Wrong (0.1) | No valid answer (0) | Cases better/worse | p |
|---|---|---|---|---|---|---|---|
| Base | 0.202 | 0 | 15 | 30 | 7 | - | - |
| checkpoint-25 | 0.267 | 0 | 23 | 24 | 5 | 6/4 | 0.14 |
| checkpoint-50 | **0.362** | 0 | 34 | 18 | 0 | 9/1 | 0.006 |
| checkpoint-75 | 0.360 | 3 | 27 | 22 | 0 | 8/2 | 0.017 |
| checkpoint-100 | 0.315 | 0 | 28 | 24 | 0 | 8/2 | 0.038 |
| DeepSeek-V3.2 (prompted, no training) | 0.327 | 7 | - | - | 21 | 8/5 | 0.035 |

Training generalizes to unseen repositories: from step 50 every checkpoint beats the base model, mostly by naming the
right root cause (0.1 -> 0.5) and always giving a valid answer. Held-out reward peaks at steps 50-75 while training
reward keeps rising, an early hint of overfitting the 36 cases (13 cases: within noise). Almost no answer earns a full
pass: the judge rarely accepts the cited lines as showing the failure, so evidence citation is the next thing to fix. Breakdown and examples: [diag-v5-heldout-analysis.md](diag-v5-heldout-analysis.md).

Prompted baseline: DeepSeek-V3.2 (671B) with the same prompt, tools and limits, served by OpenRouter
(`modal_eval --external-model deepseek/deepseek-v3.2`). When it answers it is far stronger (right cause in 84% of
graded answers, evidence accepted in 23%, 7 passes), but 40% of its attempts run out of the 12 turns without
submitting. The trained 4B model always submits and matches its mean reward (0.36 vs 0.33); it still trails on
evidence.

Reproduce one row (Git Bash on Windows needs `MSYS_NO_PATHCONV=1`; HF_TOKEN must read the private bucket):

```bash
EVAL_APP_NAME=heldout-v5-75 ROLLOUT_MODEL=/mnt/halo/eval-models/diag-v5-checkpoint-75 \
python -m modal run -m repair_training.modal_eval --run-id heldout-v5-75 \
  --checkpoint hf://buckets/<hf-user>/halo-runs/checkpoints/diag-v5/checkpoint-75 \
  --tokenizer-from hf://buckets/<hf-user>/halo-runs/checkpoints/diag-v5/checkpoint-75 \
  --dataset-path ci_exports/split-v1/heldout/diagnosis_cases.jsonl --ci-dataset-root PATH/TO/ci-dataset-pipeline \
  --backend repair_training.judge_grader:build --num-examples 0 --num-samples 4 --max-workers 16 \
  --max-turns 12 --rollout-max-tokens 1024 --max-observation-chars 8000 --temperature 0.7
```

(`ci_exports/split-v1/heldout/diagnosis_cases.jsonl` = the rows of `ci_exports/all/diagnosis_cases.jsonl` whose
`case_id` is in `heldout_ids.json`.)

## Why earlier runs failed

| Run | Failure | Fix |
|---|---|---|
| diag-v1 | dataset map worker died in the filter step | `HALO_DATASET_NUM_PROC=1`, datasets cache in `/tmp` |
| diag-v2 | runaway rollouts stalled steps for 10+ min | `--max-turns`, `--rollout-max-tokens` |
| diag-v3 | CUDA OOM at step 11 (~28k-token episodes) | `--max-observation-chars 8000`, `--rollout-max-tokens 1024` |
| diag-v4 | policy collapse by step 3 (entropy 0, `list_files` x12, no answers) | lr 5e-6 -> 1e-6, KL 0 -> 0.04, 1 -> 2 prompts/step, temperature 0.7 -> 1.0, 0.1 answer credit; prompt now says logs are head-truncated and to grep/tail them |
| diag-v5-smoke | 12 of 24 zero rewards were valid answers citing `log-failed-<h>` (bare file name) | bare file names map to the asset id |

## Known issues

- The job ended before the final upload finished: `checkpoint-100` holds its weights as `.tmpyLHMQv` (complete, 8.04 GB)
  and lacks tokenizer files. To use it, rename to `model.safetensors` and copy `tokenizer.json`,
  `tokenizer_config.json` and `chat_template.jinja` from `checkpoint-75` (the tokenizer is never trained).
- 6 of 24 smoke-run zeros listed single line numbers instead of `[first, last]`; left as a format failure.
