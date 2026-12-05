# Running comparisons

Tools for the follow-up experiments after diag-v5. Every command below bills GPUs (HF Jobs for training, Modal for
evaluation); `--dry-run` on the sweep prints what would run.

## Pick a checkpoint by held-out reward

Training reward keeps rising after held-out reward peaks (diag-v5: held-out best at steps 50-75, training best at
100), so save often and choose the checkpoint on the held-out cases:

```bash
python -m repair_training.eval_sweep --run-url hf://buckets/<hf-user>/halo-runs/checkpoints/<run-id> \
  --steps 25,50,75,100 --include-base --tag r1 \
  --dataset-path ci_exports/split-v1/heldout/diagnosis_cases.jsonl --ci-dataset-root PATH/TO/ci-dataset-pipeline \
  --backend repair_training.judge_grader:build -- --num-samples 4 --max-workers 16 --max-turns 12 \
  --rollout-max-tokens 1024 --max-observation-chars 8000 --temperature 0.7
```

Each checkpoint gets its own Modal app; results and `report.md` (mean reward, pass rate, outcome mix, cases
better/worse than base with a paired sign-flip p) land in `ci_exports/sweeps/<run-id>-<tag>/`. Use `--save-steps 10`
in training for a finer sweep.

## Seeds

13 held-out cases are noisy, so a single run's gain needs repeats before it counts. Launch the same config with
`--seed 1`, `--seed 2`, ... (default 42) and distinct `--run-id`s, sweep each, and compare the best checkpoints.

## KL sweep

diag-v5 used `--beta 0.04`. To test how much the KL penalty matters, launch the diag-v5 command with
`--beta 0`, `0.01`, `0.04` and `0.1` (one run id each), then sweep each run. Watch `kl` and entropy in the training
log: diag-v4 collapsed at beta 0 with lr 5e-6.

## Grader rubric

`--backend repair_training.judge_grader:build_decomposed` scores cause, evidence and calibration separately
(0.1 answer + 0.4 cause + 0.3 evidence + 0.1 calibration). Evaluate with the same backend you trained with; reports
from the two rubrics are not comparable. To compare graders, score every checkpoint with the same judge instead:
[diag-v7](runs/diag-v7.md) does this for binary vs decomposed at seed 42.
