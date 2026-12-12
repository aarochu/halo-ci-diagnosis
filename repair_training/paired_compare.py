"""Paired per-case comparison of eval result files (same held-out cases): mean reward and full-pass rate, with
95% bootstrap intervals over cases for each run and for the difference against the first run.

    python -m repair_training.paired_compare A=path/a.json B=path/b.json [C=...]   # each later run is compared to the first
"""
from __future__ import annotations

import json
import random
import sys


def per_case(path: str) -> dict[str, tuple[float, float]]:
    out = {}
    for case in json.load(open(path)):
        s = case["samples"]
        out[case["id"]] = (sum(x["reward"] for x in s) / len(s), sum(bool(x["success"]) for x in s) / len(s))
    return out


def ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return sum(values) / len(values), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def fmt(t: tuple[float, float, float], pct: bool) -> str:
    return f"{t[0]:+.0%} [{t[1]:+.0%}, {t[2]:+.0%}]" if pct else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def main(argv: list[str]) -> int:
    runs = [(a.split("=", 1)[0], per_case(a.split("=", 1)[1])) for a in argv]
    base_name, base = runs[0]
    print(f"| Run | Mean reward [95% CI] | Full pass [95% CI] | Reward vs {base_name} | Pass vs {base_name} | Cases better / worse (pass) |")
    print("|---|---|---|---|---|---|")
    for name, run in runs:
        ids = sorted(set(base) & set(run))
        r = ci([run[i][0] for i in ids]); p = ci([run[i][1] for i in ids])
        row = f"| {name} | {r[0]:.3f} [{r[1]:.2f}-{r[2]:.2f}] | {p[0]:.0%} [{p[1]:.0%}-{p[2]:.0%}] |"
        if name == base_name:
            print(row + " - | - | - |")
            continue
        dr = ci([run[i][0] - base[i][0] for i in ids]); dp = ci([run[i][1] - base[i][1] for i in ids])
        better = sum(run[i][1] > base[i][1] for i in ids); worse = sum(run[i][1] < base[i][1] for i in ids)
        print(row + f" {fmt(dr, False)} | {fmt(dp, True)} | {better} / {worse} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
