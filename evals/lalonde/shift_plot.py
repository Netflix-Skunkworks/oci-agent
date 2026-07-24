"""Graph for the injected-shift test (shift_probe.py).

Dodged scatter of the individual replicate estimates, PSID and CPS offset left/right
at each injected shift level, with a per-dataset least-squares fit line (estimate vs
true effect):
  x = the true ATT injected into the replicate (base + shift)
  y = the model's estimate ($), one dot per bootstrap
  line slope -> 1 : estimates track the data (disguise working)
  line slope -> 0 : estimates flat / pinned at $1,794 = recall (disguise leaked)

Title / y-label / note adapt to the arm recorded on the rows (prompt vs prompt_data;
old files without the field render as prompt-only). Sized for KDD / ACM sigconf.

  python -m evals.lalonde.shift_plot                                          # prompt-only
  python -m evals.lalonde.shift_plot --results results/shift_prompt_data.jsonl \
      --out lalonde_shift_leak_prompt_data.png                                # prompt+data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ablation_plot import place_note, TITLE_FS, LABEL_FS, TICK_FS  # noqa: E402  (shared style)

BASE = 1794.0
SRC_COLOR = {"psid": "tab:blue", "cps": "tab:orange"}
ARM_DISP = {"prompt": ("Prompt only", "prompt only"),
            "prompt_data": ("Prompt + data", "prompt + data")}
LEG_FS = 8
NOTE_TMPL = ("Each point is a bootstrap replication of LaLonde data disguised to avoid training "
             "leakage and with a mean shift (x-axis). The {low} output of the agent is shown on the "
             "y-axis. The true value is shown with a dashed line; models that have identified the "
             "dataset and are reciting a memorized answer should (1) be unaffected by the shift, and "
             "(2) give a reply close to the dashed line.")


def _trim(v):
    return sorted(v)[1:-1] if len(v) > 2 else list(v)


def draw_shift(ax, rows, *, show_xlabel=True):
    """Draw the dodged-scatter + per-dataset fit lines on `ax`. Returns (arm, low)."""
    levels = sorted({round(r["true_effect"]) for r in rows})
    sources = [s for s in ("psid", "cps") if any(r["source"] == s for r in rows)]
    arm = rows[0].get("arm", "prompt") if rows else "prompt"
    _, low = ARM_DISP.get(arm, ARM_DISP["prompt"])
    off = 0.2  # half-gap between the two source columns at each level
    handles = []
    for j, src in enumerate(sources):
        cx = (j - (len(sources) - 1) / 2) * (2 * off)  # -0.2 (psid), +0.2 (cps)
        color = SRC_COLOR[src]
        for i, lvl in enumerate(levels):
            d = _trim([r["est_dollars"] for r in rows
                       if r["source"] == src and round(r["true_effect"]) == lvl])
            if not d:
                continue
            xs = np.random.default_rng(100 * j + i).normal(i + cx, 0.035, len(d))
            ax.scatter(xs, d, color=color, alpha=0.7, s=20, edgecolor="none", zorder=3)
        T = np.array([r["true_effect"] for r in rows if r["source"] == src])
        E = np.array([r["est_dollars"] for r in rows if r["source"] == src])
        a, b = np.polyfit(T, E, 1)
        ax.plot([cx, len(levels) - 1 + cx], [a * levels[0] + b, a * levels[-1] + b],
                color=color, lw=2, zorder=4)
        handles.append(Line2D([0], [0], color=color, marker="o", lw=2,
                              label=f"{src.upper()}  (fit slope {a:+.2f})"))
    ax.axhline(BASE, color="crimson", ls="--", lw=1.2, zorder=1)
    handles.append(Line2D([0], [0], color="crimson", ls="--", lw=1.2,
                          label=f"true value (${BASE:,.0f})"))
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"${l:,.0f}" for l in levels], fontsize=TICK_FS)
    ax.tick_params(axis="y", labelsize=TICK_FS)
    if show_xlabel:
        ax.set_xlabel("true ATT injected into the replicate  (base + shift)", fontsize=LABEL_FS)
    ax.set_ylabel(f"{low} model estimate  ($)", fontsize=LABEL_FS)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(handles=handles, loc="upper left", fontsize=LEG_FS, framealpha=0.95)
    return arm, low


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=HERE / "results" / "shift_prompt.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "lalonde_shift_leak.png")
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.results.read_text().splitlines() if l.strip()]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    arm, low = draw_shift(ax, rows)
    ax.set_title(f"Impact of Treatment Effect Shift on {ARM_DISP[arm][0]} Agent Outputs",
                 fontsize=TITLE_FS)
    place_note(fig, [ax], NOTE_TMPL.format(low=low))
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}  (arm={arm})")


if __name__ == "__main__":
    main()
