"""Break a CI-diagnosis eval down by behaviour, compare runs case by case, and pull failure examples.

    python -m repair_training.eval_report base=results/heldout-base.json ckpt50=results/heldout-v5-50.json \\
        --baseline base --examples ckpt50 --out report.md

Each argument is NAME=PATH to the ``results.json`` that ``modal_eval`` (Halo's eval_env) writes. Per run it reports the
mean reward, the pass rate, how episodes ended (no answer, unparseable reply, invalid citation, graded, grader error)
and, among graded episodes, how often the judge found the right cause, accepted the evidence, or got over-broad
citations. Runs written before episodes recorded ``outcome``/``components`` are read from the judge's detail text.

Against ``--baseline`` it counts the cases each run beats or trails (mean over the attempts of a case) and gives a
paired sign-flip p-value over cases. ``--examples RUN`` adds failure examples from that run: right cause with
unsupported evidence, wrong cause, and answers refused before grading (the judge's one-line reason is quoted).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from .diagnosis import GRADED, GRADER_ERROR, INVALID_CITATION, NO_ANSWER, OUTCOMES, UNPARSEABLE, parse_submission

_VERDICT = re.compile(r"root_cause_matches=(True|False) evidence_supports=(True|False)")


def episode_view(sample: dict[str, Any]) -> dict[str, Any]:
    """One eval sample -> {reward, passed, outcome, components, detail, reply}."""
    info = sample.get("trajectory", {}).get("info", {})
    record = info.get("diagnosis_score")
    view = {"reward": float(sample.get("reward") or 0.0), "reply": info.get("final_response") or "",
            "passed": bool(record and record.get("passed")), "detail": (record or {}).get("detail") or "",
            "components": dict((record or {}).get("components") or {})}
    if record is None:
        view["outcome"] = NO_ANSWER
    elif record.get("outcome"):
        view["outcome"] = record["outcome"]
    elif record.get("status") == "error":
        view["outcome"] = GRADER_ERROR
    elif view["detail"].startswith("unparseable"):
        view["outcome"] = UNPARSEABLE
    elif "judge not called" in view["detail"]:  # over-broad citations: refused by the judge grader itself
        view["outcome"], view["components"] = GRADED, {"broad_citations": 1.0}
    elif "(grader not called)" in view["detail"]:
        view["outcome"] = INVALID_CITATION
    else:
        view["outcome"] = GRADED
    if view["outcome"] == GRADED and not view["components"]:
        m = _VERDICT.search(view["detail"])
        if m:
            view["components"] = {"broad_citations": 0.0, "cause_match": float(m.group(1) == "True"),
                                  "evidence_supports": float(m.group(2) == "True")}
    return view


def load_run(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """case id -> its episodes."""
    return {e["id"]: [episode_view(s) for s in e["samples"]] for e in json.loads(Path(path).read_text("utf-8"))}


def summarize(run: dict[str, list[dict]]) -> dict[str, float]:
    episodes = [ep for eps in run.values() for ep in eps]
    graded = [ep for ep in episodes if ep["outcome"] == GRADED]
    outcomes = Counter(ep["outcome"] for ep in episodes)
    out = {"cases": len(run), "episodes": len(episodes),
           "mean_reward": statistics.mean(ep["reward"] for ep in episodes) if episodes else 0.0,
           "pass_rate": sum(ep["passed"] for ep in episodes) / max(len(episodes), 1)}
    out |= {f"outcome_{name}": outcomes[name] / max(len(episodes), 1) for name in OUTCOMES}
    for name in sorted({k for ep in graded for k in ep["components"]}):
        values = [ep["components"][name] for ep in graded if name in ep["components"]]
        out[f"graded_{name}"] = statistics.mean(values)
    return out


def case_means(run: dict[str, list[dict]]) -> dict[str, float]:
    return {case: statistics.mean(ep["reward"] for ep in eps) for case, eps in run.items() if eps}


def compare(run: dict, baseline: dict, *, trials: int = 20_000, seed: int = 0) -> dict[str, float]:
    """Paired comparison over the cases both runs share: better/worse counts and a one-sided sign-flip p-value
    (how often randomly flipping each case's difference gives a mean at least as large)."""
    a, b = case_means(run), case_means(baseline)
    diffs = [a[c] - b[c] for c in sorted(set(a) & set(b))]
    if not diffs:
        return {"shared_cases": 0}
    observed, rng = statistics.mean(diffs), random.Random(seed)
    hits = sum(statistics.mean(d * rng.choice((1, -1)) for d in diffs) >= observed - 1e-12 for _ in range(trials))
    return {"shared_cases": len(diffs), "mean_diff": observed, "better": sum(d > 0 for d in diffs),
            "worse": sum(d < 0 for d in diffs), "p_value": hits / trials}


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _citations(reply: str) -> str:
    try:
        sub = parse_submission(reply)
    except ValueError:
        return "(unparseable)"
    return ", ".join(f"{c.asset_id} {c.first_line}-{c.last_line}" for c in sub.citations) or "(none)"


def _root_cause(reply: str) -> str:
    try:
        return parse_submission(reply).root_cause
    except ValueError:
        return reply


def examples(run: dict[str, list[dict]], per_kind: int = 3) -> dict[str, list[dict]]:
    """Up to ``per_kind`` episodes of each failure kind, at most one per case so one case cannot fill a section."""
    kinds = {
        "right cause, evidence not accepted": lambda ep: ep["outcome"] == GRADED and not ep["passed"]
        and ep["components"].get("cause_match") == 1.0,
        "wrong cause": lambda ep: ep["outcome"] == GRADED and ep["components"].get("cause_match") == 0.0,
        "refused before grading": lambda ep: ep["outcome"] in (UNPARSEABLE, INVALID_CITATION)
        or ep["components"].get("broad_citations") == 1.0,
        "passed": lambda ep: ep["passed"],
    }
    found: dict[str, list[dict]] = {}
    for kind, matches in kinds.items():
        rows = []
        for case, eps in sorted(run.items()):
            ep = next((e for e in eps if matches(e)), None)
            if ep is not None:
                rows.append({"case": case, "reward": ep["reward"], "root_cause": _root_cause(ep["reply"]),
                             "citations": _citations(ep["reply"]), "detail": ep["detail"]})
            if len(rows) == per_kind:
                break
        found[kind] = rows
    return found


def render(runs: dict[str, dict], baseline: str | None, example_run: str | None, per_kind: int = 3) -> str:
    names = list(runs)
    sums = {n: summarize(runs[n]) for n in names}
    lines = ["| Run | Cases x attempts | Mean reward | Pass | No answer | Unparseable | Invalid citation | Graded | "
             "Over-broad (of graded) | Right cause (of graded) | Evidence accepted (of graded) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    for n in names:
        s = sums[n]
        lines.append(f"| {n} | {s['cases']} x {s['episodes'] // max(s['cases'], 1)} | {s['mean_reward']:.3f} | "
                     f"{pct(s['pass_rate'])} | {pct(s['outcome_no_answer'])} | {pct(s['outcome_unparseable'])} | "
                     f"{pct(s['outcome_invalid_citation'])} | {pct(s['outcome_graded'])} | "
                     f"{pct(s.get('graded_broad_citations', 0.0))} | {pct(s.get('graded_cause_match', 0.0))} | "
                     f"{pct(s.get('graded_evidence_supports', 0.0))} |")
    extra = sorted({k for s in sums.values() for k in s if k.startswith("graded_")} -
                   {"graded_broad_citations", "graded_cause_match", "graded_evidence_supports"})
    if extra:
        lines += ["", "| Run | " + " | ".join(k.removeprefix("graded_") for k in extra) + " |",
                  "|---|" + "---|" * len(extra)]
        lines += [f"| {n} | " + " | ".join(pct(sums[n].get(k, 0.0)) for k in extra) + " |" for n in names]
    if baseline:
        lines += ["", f"Paired against `{baseline}` (per-case mean reward):", "",
                  "| Run | Mean diff | Cases better / worse | Sign-flip p |", "|---|---|---|---|"]
        for n in names:
            if n == baseline:
                continue
            c = compare(runs[n], runs[baseline])
            if c["shared_cases"]:
                lines.append(f"| {n} | {c['mean_diff']:+.3f} | {c['better']} / {c['worse']} of {c['shared_cases']} | "
                             f"{c['p_value']:.3f} |")
    if example_run:
        lines += ["", f"## Examples from `{example_run}`"]
        for kind, rows in examples(runs[example_run], per_kind).items():
            lines += ["", f"### {kind} ({len(rows)} shown)"]
            for r in rows:
                lines += [f"- **{r['case']}** (reward {r['reward']:.2f}), cited {r['citations']}",
                          f"  - answer: {_short(r['root_cause'], 300)}",
                          f"  - grading: {_short(r['detail'], 400)}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", help="NAME=PATH to a results.json")
    p.add_argument("--baseline", default=None, help="run NAME the others are compared against")
    p.add_argument("--examples", default=None, help="run NAME to draw failure examples from")
    p.add_argument("--per-kind", type=int, default=3)
    p.add_argument("--out", default=None, help="write the markdown here (default: print)")
    args = p.parse_args(argv)
    runs = {}
    for spec in args.runs:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"expected NAME=PATH, got {spec!r}")
        runs[name] = load_run(path)
    for ref in (args.baseline, args.examples):
        if ref is not None and ref not in runs:
            raise SystemExit(f"{ref!r} is not one of the runs: {', '.join(runs)}")
    text = render(runs, args.baseline, args.examples, args.per_kind)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
