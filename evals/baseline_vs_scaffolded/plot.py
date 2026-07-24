"""Forest + interval-score plots for the ATT baseline_vs_scaffolded ablation.

Reads every `contrast.json` under `output/baseline_vs_scaffolded/` and renders
via the shared `oci_agent.eval_plots` module (identical style across the ATT,
PLM, and HTE ablations).

    python -m evals.baseline_vs_scaffolded.run --seed 42 --n-studies 10
    python -m evals.baseline_vs_scaffolded.plot                 # all figures
    python -m evals.baseline_vs_scaffolded.plot --which scatter # just the scatter
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci_agent.eval_plots import render  # noqa: E402
from evals.baseline_vs_scaffolded.run import ARM_KEYS, ARM_LABELS  # noqa: E402

DEFAULT_GLOB_ROOT = REPO_ROOT / "output" / "baseline_vs_scaffolded"
DEFAULT_OUT = REPO_ROOT / "evals" / "baseline_vs_scaffolded" / "plot.png"

ARM_STYLE = {
    "prompt_only": ("tab:red", "s"),
    "prompt_data": ("tab:orange", "D"),
    "code_free": ("tab:purple", "^"),
    "code_dml": ("tab:blue", "v"),
    "scaffolded": ("tab:green", "o"),
}


def _cell(arm: dict):
    est = arm.get("att_estimate")
    if est is None or not isinstance(est, (int, float)) or not math.isfinite(est):
        return None
    return (float(est), arm.get("ci_lower"), arm.get("ci_upper"))


def build_rows(root: Path) -> list[dict]:
    rows = []
    for p in sorted(root.glob("*/contrast.json")):
        c = json.loads(p.read_text())
        arms = c.get("arms") or {}
        rows.append({
            "label": f"{c['treatment']:02d}:{c['response']:03d}",
            "truth": c["truth"]["true_att"],
            "est": {k: _cell(arms[k]) for k in arms},
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_GLOB_ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--which",
                   choices=["all", "combined", "forests", "scatter", "bestworst", "stack"],
                   default="all")
    args = p.parse_args()

    rows = build_rows(args.root)
    if not rows:
        raise SystemExit(f"No contrast.json files under {args.root}.")

    render(rows, arm_keys=ARM_KEYS, arm_labels=ARM_LABELS, arm_style=ARM_STYLE,
           best_worst=["prompt_only", "scaffolded"], out=args.out, which=args.which,
           x_label="ATT estimate (95% CI)",
           row_axis_label="dataset (treatment:response)",
           title="ATT ablation on ACIC 2016 — capability ladder vs scaffolding")


if __name__ == "__main__":
    main()
