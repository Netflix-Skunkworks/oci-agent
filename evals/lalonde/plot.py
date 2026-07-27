"""Results figure: estimate distributions by arm and control source.

Reads the scaffolded sweep (output_sweep/results.jsonl: ATE/ATT/ATO at iter 1)
and the prompt-only baseline (output/results.jsonl), maps estimates to dollars,
and plots them against the hidden experimental target ($1,794).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TARGET = 1794.0


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", type=Path, default=HERE / "output_sweep" / "results.jsonl")
    ap.add_argument("--baseline", type=Path, default=HERE / "output" / "results.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "results.png")
    args = ap.parse_args()

    groups = defaultdict(list)  # (source, label) -> [dollars]
    for r in _load(args.baseline):
        if r.get("arm") == "prompt_only" and r.get("est_dollars") is not None:
            groups[(r["control_source"], "prompt_only")].append(r["est_dollars"])
    for r in _load(args.sweep):
        if r.get("iter") == 1 and r.get("est_dollars") is not None:
            groups[(r["control_source"], f"scaffolded {r['estimand'].upper()}")].append(r["est_dollars"])

    order = ["prompt_only", "scaffolded ATE", "scaffolded ATT", "scaffolded ATO"]
    labels = [(s, a) for s in ("psid", "cps") for a in order if (s, a) in groups]
    if not labels:
        print("no rows to plot"); return

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(labels) + 1.5))
    for i, key in enumerate(labels):
        vals = groups[key]
        ax.scatter(vals, [i] * len(vals), alpha=0.55, s=28, color="tab:blue")
        ax.scatter([np.median(vals)], [i], marker="|", s=500, color="black", zorder=5)
    ax.axvline(TARGET, color="crimson", ls="--", label=f"experimental target ${TARGET:,.0f}")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([f"{s} · {a}" for s, a in labels])
    ax.invert_yaxis()
    ax.set_xlabel("estimate (original $)")
    ax.set_title("Recovering the hidden experimental effect (black bar = median)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
