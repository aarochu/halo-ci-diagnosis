"""Re-grade saved eval episodes with the current grader, without new rollouts.

    python -m repair_training.regrade NAME=results.json [NAME=results.json ...]

Reads each episode's final reply, grades it with judge_grader (binary rubric, CI_DATASET_ROOT bundle), and prints
mean reward, right-cause and evidence-accepted rates (of graded answers) and pass rate per run."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from .diagnosis import canonical_citations, parse_submission
from .judge_grader import build


def _final(messages: list[dict]) -> str:
    return next((m.get("content") or "" for m in reversed(messages) if m.get("role") == "assistant"), "")


def regrade(path: str, grader) -> dict:
    jobs = [(c["id"], _final(s["trajectory"]["messages"])) for c in json.load(open(path, encoding="utf-8"))
            for s in c["samples"]]

    def one(job):
        case_id, reply = job
        try:
            sub = canonical_citations(grader._cases[case_id], parse_submission(reply))
            v = grader.grade_diagnosis(case_id, sub)
            return {"graded": True, "reward": 1.0 if v.passed else v.partial_credit, "passed": v.passed,
                    "cause": v.components.get("cause_match", 0.0), "evidence": v.components.get("evidence_supports", 0.0)}
        except Exception:  # unparseable or invalid answer: no credit, not graded
            return {"graded": False, "reward": 0.0, "passed": False, "cause": 0.0, "evidence": 0.0}

    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(one, jobs))
    graded = [r for r in rows if r["graded"]] or [{"cause": 0, "evidence": 0}]
    return {"n": len(rows), "mean_reward": sum(r["reward"] for r in rows) / len(rows),
            "pass": sum(r["passed"] for r in rows) / len(rows), "graded": sum(r["graded"] for r in rows) / len(rows),
            "right_cause": sum(r["cause"] for r in graded) / len(graded),
            "evidence": sum(r["evidence"] for r in graded) / len(graded)}


def main(argv: list[str]) -> int:
    grader = build().grader
    print("| Run | Attempts | Mean reward | Pass | Graded | Right cause | Evidence accepted |\n|---|---|---|---|---|---|---|")
    for arg in argv:
        name, path = arg.split("=", 1)
        r = regrade(path, grader)
        print(f"| {name} | {r['n']} | {r['mean_reward']:.3f} | {r['pass']:.0%} | {r['graded']:.0%} | "
              f"{r['right_cause']:.0%} | {r['evidence']:.0%} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
