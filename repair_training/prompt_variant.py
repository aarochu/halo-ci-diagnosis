"""Write a copy of a diagnosis-cases JSONL with an extra instruction in every prompt, to test a prompt change on
existing checkpoints before training with it.

    python -m repair_training.prompt_variant ci_exports/split-v1/heldout/diagnosis_cases.jsonl \\
        ci_exports/split-v1/heldout-errline/diagnosis_cases.jsonl --variant error-line

Evaluate both files with the same checkpoint (eval_sweep --dataset-path ...): a variant is worth training with only if
evidence acceptance rises without the right-cause rate falling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

VARIANTS = {
    # partner review: ask for the failing compiler/test line and why it supports the cause
    "error-line": (
        "\n\nEvidence rules: cite the line or lines where the failure is reported (the compiler error, failing test or "
        "assertion, exception, or the non-zero exit of the failing command), not setup, download, git or progress "
        "output, and not steps that succeeded. Keep each citation to a few lines around that error. In root_cause, "
        "say in one sentence why the cited line shows that cause."),
}


def apply(rows: list[dict], variant: str) -> list[dict]:
    extra = VARIANTS[variant]
    # prompt_variant marks the row so load_diagnosis_rows accepts exactly this change to the bundle's export
    return [{**r, "prompt": r["prompt"] + extra, "prompt_variant": variant} for r in rows]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src")
    p.add_argument("dest")
    p.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    args = p.parse_args(argv)
    rows = [json.loads(line) for line in Path(args.src).read_text("utf-8").splitlines() if line.strip()]
    out = Path(args.dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in apply(rows, args.variant)), "utf-8")
    print(f"wrote {len(rows)} cases to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
