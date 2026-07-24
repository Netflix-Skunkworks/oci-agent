"""Forest + interval-score plots for the HTE within-group contrast ablation.

Reads the `contrast.json` written by `baseline_vs_scaffolded` (rows = C1 levels)
and renders via the shared `oci_agent.eval_plots` module, matching the ATT and
PLM ablations.

    python -m evals.hte.baseline_vs_scaffolded          # produce the run + contrast.json
    python -m evals.hte.plot                             # all figures
    python -m evals.hte.plot --which scatter             # just the scatter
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
from evals.hte.baseline_vs_scaffolded import ARM_KEYS, ARM_LABELS, ARM_STYLE  # noqa: E402

# Per-dataset defaults: (contrast.json dir, committed plot path).
DATASET_PATHS = {
    "mindset": (REPO_ROOT / "output" / "hte_baseline_vs_scaffolded",
                REPO_ROOT / "evals" / "hte" / "plot.png"),
    "synthetic": (REPO_ROOT / "output" / "hte_synthetic_baseline_vs_scaffolded",
                  REPO_ROOT / "evals" / "hte" / "plot_synthetic.png"),
}


def _cell(rec: dict, i: int):
    ce = rec.get("contrast_estimates")
    if not isinstance(ce, list) or i >= len(ce):
        return None
    est = ce[i]
    if est is None or not isinstance(est, (int, float)) or not math.isfinite(est):
        return None
    lo = (rec.get("ci_lower") or [None] * (i + 1))[i]
    hi = (rec.get("ci_upper") or [None] * (i + 1))[i]
    return (float(est), lo, hi)


def build_rows(contrast_path: Path) -> tuple[list[dict], int]:
    c = json.loads(contrast_path.read_text())
    levels = c["levels"]
    truths = c["truths"]
    arms = c.get("arms") or {}
    rows = []
    for i, level in enumerate(levels):
        rows.append({
            "label": f"C1={level}",
            "truth": float(truths[i]),
            "est": {k: _cell(arms[k], i) for k in arms},
        })
    return rows, c.get("reference_level")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["mindset", "synthetic"], default="mindset",
                   help="Which ablation run to plot (default: mindset).")
    p.add_argument("--contrast", type=Path, default=None,
                   help="Override the contrast.json path (defaults per --dataset).")
    p.add_argument("--out", type=Path, default=None,
                   help="Override the output image path (defaults per --dataset).")
    p.add_argument("--which",
                   choices=["all", "combined", "forests", "scatter", "bestworst", "stack"],
                   default="all")
    args = p.parse_args()

    default_dir, default_out = DATASET_PATHS[args.dataset]
    if args.contrast is None:
        args.contrast = default_dir / "contrast.json"
    if args.out is None:
        args.out = default_out

    if not args.contrast.exists():
        raise SystemExit(
            f"No contrast.json at {args.contrast}. Run the ablation first: "
            f"python -m evals.hte.baseline_vs_scaffolded --dataset {args.dataset}")
    rows, reference = build_rows(args.contrast)

    render(rows, arm_keys=ARM_KEYS, arm_labels=ARM_LABELS, arm_style=ARM_STYLE,
           best_worst=["prompt_only", "scaffolded"], out=args.out, which=args.which,
           x_label="within-group CATE contrast (95% CI)",
           row_axis_label=f"C1 level (vs C1={reference})",
           title="HTE within-group contrast ablation — capability ladder vs scaffolding")


if __name__ == "__main__":
    main()
