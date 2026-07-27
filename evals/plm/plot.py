"""Forest + interval-score plots for the PLM θ ablation.

Reads every `contrast.json` under `output/plm_baseline_vs_scaffolded/` (written
by `run.py` / baseline_vs_scaffolded) and renders via the shared
`oci_agent.eval_plots` module, so the figure matches the ATT and HTE ablations.

    python -m evals.plm.baseline_vs_scaffolded            # produce the run + contrast.json
    python -m evals.plm.plot                               # all figures
    python -m evals.plm.plot --which scatter               # just the scatter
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
from evals.plm.baseline_vs_scaffolded import ARM_KEYS, ARM_LABELS, ARM_STYLE  # noqa: E402

DEFAULT_GLOB_ROOT = REPO_ROOT / "output" / "plm_baseline_vs_scaffolded"
DEFAULT_OUT = REPO_ROOT / "evals" / "plm" / "plot.png"


def _cell(arm: dict | None, k: int):
    theta = (arm or {}).get("theta") or []
    if k >= len(theta):
        return None
    t = theta[k]
    est = t.get("estimate")
    if est is None or not isinstance(est, (int, float)) or not math.isfinite(est):
        return None
    return (float(est), t.get("ci_lower"), t.get("ci_upper"))


def build_rows(root: Path) -> list[dict]:
    """One row per (dataset x treatment coordinate)."""
    rows = []
    for p in sorted(root.glob("*/contrast.json")):
        c = json.loads(p.read_text())
        if "arms" not in c:   # skip legacy scaffolded/baseline-schema files
            continue
        arms = c.get("arms") or {}
        idx = c["dataset"].split("_")[-1]
        fam = "L" if c["model_family"] == "logistic" else "P"
        for k, true in enumerate(c["theta_true"]):
            coord = "T" if len(c["theta_true"]) == 1 else f"T{k}"
            rows.append({
                "label": f"{idx}·{fam}·{coord}",
                "truth": float(true),
                "est": {ak: _cell(arms.get(ak), k) for ak in arms},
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
        raise SystemExit(
            f"No new-schema contrast.json under {args.root}. Run the ablation first: "
            "python -m evals.plm.baseline_vs_scaffolded")

    render(rows, arm_keys=ARM_KEYS, arm_labels=ARM_LABELS, arm_style=ARM_STYLE,
           best_worst=["prompt_only", "scaffolded"], out=args.out, which=args.which,
           x_label="θ estimate (95% CI)",
           row_axis_label="dataset · model · treatment",
           title="PLM θ ablation — capability ladder vs scaffolding",
           # ~20 rows: compress the forest y-axis so it doesn't dwarf the scatter.
           forest_row_h=0.30)


if __name__ == "__main__":
    main()
