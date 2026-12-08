"""Evaluate every saved checkpoint of a training run (and optionally the base model) on the same cases, then report.

    python -m repair_training.eval_sweep --run-url hf://buckets/<user>/halo-runs/checkpoints/diag-v6 \\
        --steps 10,20,30,40,50 --include-base --tag r1 \\
        --dataset-path ci_exports/split-v1/heldout/diagnosis_cases.jsonl --ci-dataset-root PATH/TO/ci-dataset-pipeline \\
        --backend repair_training.judge_grader:build -- --num-samples 4 --max-workers 16 --max-turns 12 \\
        --rollout-max-tokens 1024 --max-observation-chars 8000 --temperature 0.7

Arguments after ``--`` go to every ``modal_eval`` run unchanged, so all checkpoints see the same cases, limits and
grader. Each checkpoint runs as its own Modal app (``EVAL_APP_NAME``): concurrent apps sharing one name steal each
other's server URL. Launches are spaced (``--stagger``) because Modal rate-limits app creation. When all runs end,
their ``results.json`` are copied to ``--out`` and ``eval_report`` writes the comparison (against the base model when
included) to ``<out>/report.md``. Pick the checkpoint to keep by this held-out report, not by training reward.

``--dry-run`` prints the commands and starts nothing. Every run bills Modal (a GPU per checkpoint while it runs).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

EVAL_MODELS = "/mnt/halo/eval-models"  # = modal_eval.EVAL_MODELS (not imported: that module builds Modal images)
MODAL = [sys.executable, "-m", "modal"]


def sweep_runs(run_url: str, steps: list[int], tag: str, include_base: bool, tokenizer_from: str = "") -> list[dict]:
    """One entry per eval: {name, run_id, env, args} (args exclude the shared ones)."""
    run_url = run_url.rstrip("/")
    run_name = run_url.rsplit("/", 1)[-1]
    if not run_url.startswith("hf://buckets/") or run_url.count("/") < 5:
        raise ValueError(f"--run-url must name a run directory in a bucket, got {run_url!r}")
    runs = []
    if include_base:
        runs.append({"name": "base", "run_id": f"{run_name}-base-{tag}",
                     "env": {"EVAL_APP_NAME": f"{run_name}-base-{tag}", "ROLLOUT_MODEL": ""}, "args": []})
    for step in steps:
        ckpt = f"{run_url}/checkpoint-{step}"
        app = f"{run_name}-{step}-{tag}"
        args = ["--checkpoint", ckpt, "--tokenizer-from", tokenizer_from or ckpt]
        runs.append({"name": f"step-{step}", "run_id": app, "args": args,
                     "env": {"EVAL_APP_NAME": app, "ROLLOUT_MODEL": f"{EVAL_MODELS}/{run_name}-checkpoint-{step}"}})
    return runs


def eval_argv(run: dict, shared: list[str]) -> list[str]:
    return [*MODAL, "run", "-m", "repair_training.modal_eval", "--run-id", run["run_id"], *run["args"], *shared]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-url", required=True, help="hf://buckets/<user>/<bucket>/checkpoints/<run-id>")
    p.add_argument("--steps", required=True, help="comma-separated checkpoint steps, e.g. 10,20,30")
    p.add_argument("--tag", required=True, help="suffix that makes these eval run ids new (results never overwrite)")
    p.add_argument("--include-base", action="store_true", help="also evaluate the base model, as the baseline")
    p.add_argument("--tokenizer-from", default="", help="checkpoint to copy missing tokenizer files from")
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--ci-dataset-root", required=True)
    p.add_argument("--backend", required=True)
    p.add_argument("--out", default="", help="where results and report.md go (default ci_exports/sweeps/<run>-<tag>)")
    p.add_argument("--stagger", type=float, default=45.0, help="seconds between launches (Modal rate limit)")
    p.add_argument("--whitecircle-env", default="",
                   help="White Circle Environment id: also judge every run with whitecircle_judge "
                        "(needs WHITECIRCLE_API_KEY)")
    p.add_argument("--whitecircle-region", default="eu", choices=("eu", "us"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(own)
    try:
        steps = sorted({int(s) for s in args.steps.split(",") if s.strip()})
    except ValueError:
        raise SystemExit(f"--steps must be comma-separated integers, got {args.steps!r}")
    try:
        runs = sweep_runs(args.run_url, steps, args.tag, args.include_base, args.tokenizer_from)
    except ValueError as exc:
        raise SystemExit(str(exc))
    shared = ["--dataset-path", args.dataset_path, "--ci-dataset-root", args.ci_dataset_root,
              "--backend", args.backend, "--num-examples", "0", *passthrough]
    out = Path(args.out or Path("ci_exports", "sweeps", f"{args.run_url.rstrip('/').rsplit('/', 1)[-1]}-{args.tag}"))
    if args.dry_run:
        for run in runs:
            env = " ".join(f"{k}={shlex.quote(v)}" for k, v in run["env"].items())
            print(f"{env} {shlex.join(eval_argv(run, shared))}")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    # Git Bash rewrites /mnt/... in environment variables into Windows paths unless told not to
    base_env = {**os.environ, "MSYS_NO_PATHCONV": "1", "MSYS2_ARG_CONV_EXCL": "*", "PYTHONUTF8": "1"}
    procs = []
    for i, run in enumerate(runs):
        if i:
            time.sleep(args.stagger)
        env = {**base_env, **run["env"]}
        if not env["ROLLOUT_MODEL"]:
            env.pop("ROLLOUT_MODEL")  # the base model
        log = open(out / f"{run['name']}.log", "w", encoding="utf-8")
        procs.append((run, subprocess.Popen(eval_argv(run, shared), env=env, stdout=log, stderr=subprocess.STDOUT),
                      log))
        print(f"started {run['name']} ({run['run_id']}), log {out / (run['name'] + '.log')}", flush=True)
    finished = []
    for run, proc, log in procs:
        code = proc.wait()
        log.close()
        dest = out / f"{run['name']}.json"
        got = subprocess.run([*MODAL, "volume", "get", "--force", "halo-eval",
                              f"results/{run['run_id']}/results.json", str(dest)], env=base_env,
                             capture_output=True, text=True)
        if code == 0 and got.returncode == 0 and dest.is_file():
            finished.append(run["name"])
        else:
            print(f"{run['name']}: eval exit {code}, results copy exit {got.returncode}: see {out / run['name']}.log")
    if not finished:
        print("no run finished: nothing to report")
        return 1
    from .eval_report import load_run, render
    loaded = {name: load_run(out / f"{name}.json") for name in finished}
    report = render(loaded, "base" if "base" in loaded else None, None)
    if args.whitecircle_env:
        from .whitecircle_judge import judge_files
        try:
            judged, wc = judge_files({n: out / f"{n}.json" for n in finished}, args.ci_dataset_root,
                                     args.whitecircle_env, region=args.whitecircle_region)
            (out / "whitecircle.json").write_text(json.dumps(judged, indent=1), encoding="utf-8")
            report += "\n" + wc
        except (ValueError, RuntimeError) as exc:  # the main report still counts without the second judge
            report += f"\n## White Circle (independent judge)\n\nnot run: {exc}\n"
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0 if len(finished) == len(runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
