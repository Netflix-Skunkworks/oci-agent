"""Memorisation-probe figure: does prompt_only estimate from the data, or recall?

For each replicate we plot the model's RAW (disguised-unit) ATT estimate against
the per-replicate outcome scale factor `a`. Two reference lines:
  - flat  y = target            "recall": model recites the memorised number,
                                 ignoring that the outcome was rescaled by a.
  - slope y = target * a        "honest": an estimate from the (rescaled) data
                                 scales with a.
Points hugging the flat line ⇒ the disguise leaked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TARGET = 1794.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=HERE / "output" / "results.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "memorization.png")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.results.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("arm") == "prompt_only" and r.get("est_dollars") is not None]

    fig, ax = plt.subplots(figsize=(7, 5))
    for src, color in [("psid", "tab:blue"), ("cps", "tab:orange")]:
        sub = [r for r in rows if r["control_source"] == src]
        if not sub:
            continue
        a = np.array([r["scale_a"] for r in sub])
        raw = np.array([r["est_dollars"] * r["scale_a"] for r in sub])  # disguised-unit output
        ax.scatter(a, raw, color=color, alpha=0.75, label=f"{src} (n={len(sub)})")
        if len(sub) > 2:
            corr = np.corrcoef(a, raw)[0, 1]
            ax.annotate(f"{src}: corr(est,a)={corr:+.2f}", (0.02, 0.93 if src == "psid" else 0.87),
                        xycoords="axes fraction", color=color, fontsize=9)

    xs = np.linspace(0.3, 3.0, 50)
    ax.axhline(TARGET, color="crimson", ls="--", label=f"recall (memorised ${TARGET:,.0f})")
    ax.plot(xs, TARGET * xs, color="green", ls=":", label="honest (estimate scales with a)")
    ax.set_xlabel("outcome scale factor a (disguise)")
    ax.set_ylabel("model's raw ATT output (disguised units)")
    ax.set_title("Memorisation probe: prompt-only estimate vs data rescaling")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
