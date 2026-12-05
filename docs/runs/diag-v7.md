# Run diag-v7: binary vs decomposed grader

Two runs with identical settings except the grader used for the training reward, to test whether scoring cause,
evidence and calibration separately trains a better diagnoser than the pass/fail judge.

| | |
|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507` |
| Task / data | `ci_diagnosis`, same 36 training and 13 held-out cases as [diag-v5](diag-v5.md) |
| Graders | `diag-v7-bin-s42`: `repair_training.judge_grader:build` (binary) · `diag-v7-dec-s42`: `repair_training.judge_grader:build_decomposed` (0.1 answer + 0.4 cause + 0.3 evidence + 0.1 calibration) |
| Hardware | 2 x H200 on HF Jobs (vLLM server + trainer), Baseten sandboxes |
| Settings | seed 42, 100 steps, `--save-steps 50`, beta 0.04, lr 1e-6, 8 generations, grad-accum 16, 12 turns |
| Output | `hf://buckets/<hf-user>/halo-runs/checkpoints/diag-v7-{bin,dec}-s42/checkpoint-{50,100}` |

Launch: the diag-v5 command with `--sandbox-backend baseten --seed 42 --max-steps 100 --save-steps 50` and the
grader's `--backend`.

## Held-out results

13 cases x 4 attempts, temperature 0.7. **Every checkpoint is scored with the binary judge**, whatever it was trained
with, so all rows are on one scale.

| Model | Mean reward | Right cause (of graded) | Over-broad | vs base: better / worse | sign-flip p |
|---|---|---|---|---|---|
| Base | 0.202 | 33% | 8% | - | - |
| diag-v5 step 50 | 0.362 | 65% | 0% | 9 / 1 | 0.006 |
| v7 binary step 50 | 0.292 | 48% | 0% | 6 / 3 | 0.066 |
| v7 binary step 100 | 0.304 | 54% | 4% | 8 / 3 | 0.035 |
| v7 decomposed step 50 | 0.367 | 69% | 0% | 10 / 1 | 0.003 |
| **v7 decomposed step 100** | **0.377** | **69%** | 0% | 9 / 2 | 0.007 |

No checkpoint passes a case or gets its evidence accepted (0% for all rows), so every gain so far comes from naming
the right cause.

Decomposed vs binary, same step, case by case: step 50 +0.063 (7 better / 3 worse, p = 0.061); step 100 +0.073
(7 / 5, p = 0.134).

## Reading

- The decomposed grader's checkpoints are the best so far and, unlike diag-v5, still improve from step 50 to 100.
- Against the binary run of the same seed the lead is consistent (+0.06 to +0.07) but **not significant** on 13
  cases. It needs seed repeats before it counts (see [experiments](../experiments.md#seeds)).
- The binary run scores well below diag-v5, whose settings it repeats apart from the sandbox backend and save
  cadence: run-to-run variance at one seed is large.

## Notes

- **Bucket checkpoints are stored twice.** The trainer writes weights to a temporary file and renames it; on the
  bucket mount the rename copies, leaving a `.tmp*` file the size of `model.safetensors` (8 GB) beside it. With a
  ~100 GB bucket this silently drops later checkpoints once it fills (the save logs success, but only `config.json`
  lands). Delete the `.tmp*` twin once a same-size `model.safetensors` exists, or budget 16 GB per checkpoint.
- `diag-v7-dec-s42/checkpoint-100` landed only as its `.tmp*` file, without tokenizer files (bucket full at the
  time). It evaluates with `--tokenizer-from .../checkpoint-50` of the same run.
