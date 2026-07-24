"""Capability-ladder ablation on disguised LaLonde (ATT, % error vs the $1,794 target).

Palette, markers, and layout follow oci_agent.eval_plots (Adrien's shared ablation
style) so this sits alongside the ACIC baseline_vs_scaffolded figures in one paper:
prompt-only=red/square, prompt+data=orange/diamond, method=purple/triangle,
method+library=blue/inv-triangle, scaffolded=green/circle (critic, unique here,
cyan/plus).

Cells are the MEDIAN absolute % error across the bootstraps (median, not mean — the
code arms are heavy-tailed). The box plot drops each arm's single largest and
smallest replicate (a jackknife trim) for readability; the table is over all runs.

Sized for KDD / ACM sigconf (double-column span ~7.0in, print-legible fonts, 300 dpi). Layout:
  python -m evals.lalonde.ablation_plot              # 1x2 (PSID | CPS)
  python -m evals.lalonde.ablation_plot --stacked    # 2x1 (PSID over CPS)

Reads a fresh run (output_ablation*/results.jsonl) if present, else the committed
results/ablation.jsonl so the figure reproduces from the repo without re-running.
"""
from __future__ import annotations

import argparse
import json
import statistics
import textwrap
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TARGET = 1794.0
# KDD / ACM sigconf font sizes (points), legible at ~7.0in span-figure print width.
TITLE_FS, PANEL_FS, LABEL_FS, TICK_FS, NOTE_FS = 11, 10, 9, 8, 7.5
Y_LABEL = "ATT abs. % error vs $1,794  (↓ better)"
NOTE = ("Each point is a bootstrap replication of LaLonde data disguised to avoid "
        "training leakage. Y-axis measures percentage error against the true effect "
        "for the given agent environment. Graphs remove largest and smallest estimate.")
# (table name, plot label, arm, iter, tier_filter, color, marker) — colors/markers
# match oci_agent.eval_plots so the same arm reads the same across the paper's figures.
RUNGS = [
    ("Prompt only",         "Prompt\nonly",         "prompt_only",  None, None,           "tab:red",    "s"),
    ("Prompt + data",       "Prompt\n+ data",       "prompt_data",  None, None,           "tab:orange", "D"),
    ("Prompt + code",       "Prompt\n+ code",       "oci_free",     None, None,           "tab:purple", "^"),
    ("Prompt + code + DML", "Prompt + code\n+ DML", "oci_directed", None, None,           "tab:blue",   "v"),
    ("Scaffolded",          "Scaffolded",           "scaffolded",   1,    None,           "tab:green",  "o"),
    ("Scaffolded + critic", "Scaffolded\n+ critic", "scaffolded",   2,    "satisfactory", "tab:cyan",   "P"),
]


def load_rows() -> list[dict]:
    """Fresh run dirs if present, else the committed results/ snapshot."""
    fresh = sorted(HERE.glob("output_ablation*/results.jsonl"))
    committed = HERE / "results" / "ablation.jsonl"
    paths = fresh if fresh else ([committed] if committed.exists() else [])
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


def _ape(rows, arm, it, tier_filter):
    """Absolute percentage error (vs $1,794) for one arm's ATT estimates."""
    out = []
    for r in rows:
        if r.get("arm") != arm or r.get("estimand") != "att" or r.get("abs_err_dollars") is None:
            continue
        if arm == "scaffolded" and r.get("iter") != it:
            continue
        if tier_filter == "satisfactory":
            tier = r.get("critic_tier")
            if tier is None or tier == "not_satisfactory":
                continue
        out.append(r["abs_err_dollars"] / TARGET * 100)
    return out


def _trim(v):
    """Jackknife the extremes: drop the single min and max (for plot readability)."""
    return sorted(v)[1:-1] if len(v) > 2 else list(v)


def _cell(v):
    if not v:
        return "—"
    over = sum(1 for x in v if x > 200)
    tail = f", {over}*" if over else ""
    return f"{statistics.median(v):.0f}% (n={len(v)}{tail})"


def place_note(fig, ax_list, raw, fontsize=NOTE_FS):
    """Left-aligned caption under the plot, wrapped to span the plot-area box width."""
    fig.tight_layout(rect=(0, 0.12, 1, 1))  # provisional, to read axes extents
    x0, x1 = ax_list[0].get_position().x0, ax_list[-1].get_position().x1
    char_w = 0.6 * fontsize / 72.0  # DejaVu Sans Mono advance ≈ 0.6 em, in inches
    cpl = max(20, int((x1 - x0) * fig.get_figwidth() * 0.99 / char_w))
    note = textwrap.fill(raw, width=cpl)
    nlines = note.count("\n") + 1
    bottom = (0.16 + 0.16 * nlines) / fig.get_figheight()  # reserve for note band (inches -> frac)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.text(ax_list[0].get_position().x0, 0.10 / fig.get_figheight(), note,
             ha="left", va="bottom", fontsize=fontsize, family="monospace")


def draw_ablation_panel(ax, srows, title, *, show_xticklabels=True):
    """Draw one control source's capability-ladder box plot on `ax`."""
    data = [_trim(_ape(srows, arm, it, tf)) for _, _pl, arm, it, tf, _c, _m in RUNGS]
    bp = ax.boxplot(data, positions=range(len(RUNGS)), widths=0.6, showfliers=False,
                    patch_artist=True, medianprops=dict(color="black"))
    for patch, (*_, c, _m) in zip(bp["boxes"], RUNGS):
        patch.set_facecolor(c); patch.set_alpha(0.35)
    for i, (d, (*_, c, m)) in enumerate(zip(data, RUNGS)):
        if d:
            ax.scatter(np.random.default_rng(i).normal(i, 0.05, len(d)), d,
                       s=18, color=c, marker=m, alpha=0.8, edgecolor="none")
    ax.axhline(100, color="0.4", ls="--", lw=0.9, zorder=0)
    ax.set_ylim(0, 400)
    ax.set_xticks(range(len(RUNGS)))
    ax.set_xticklabels([pl for _, pl, *_ in RUNGS] if show_xticklabels else [],
                       fontsize=TICK_FS, rotation=30, ha="right")
    ax.tick_params(axis="y", labelsize=TICK_FS)
    ax.set_title(title, fontsize=PANEL_FS)
    ax.grid(True, axis="y", alpha=0.3)


def print_table(rows, sources):
    print("ATT — median absolute % error (% of the $1,794 target)\n")
    print(f"{'arm':<28}" + "".join(f"{s.upper():>22}" for s in sources))
    for name, _pl, arm, it, tf, _c, _m in RUNGS:
        cells = "".join(f"{_cell(_ape([r for r in rows if r['control_source']==s], arm, it, tf)):>22}"
                        for s in sources)
        print(f"{name:<28}{cells}")
    print("\n* runs off by more than 200% of the $1,794 target (more than 2x the true effect)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--stacked", action="store_true", help="2x1 (PSID over CPS) instead of 1x2")
    args = ap.parse_args()
    out = args.out or (HERE / ("lalonde_ablation_stacked.png" if args.stacked else "lalonde_ablation.png"))
    rows = load_rows()
    sources = ["psid", "cps"]
    print_table(rows, sources)

    if args.stacked:
        fig, axes = plt.subplots(2, 1, figsize=(7.0, 7.4), sharex=True)
        for i, (ax, src) in enumerate(zip(axes, sources)):
            draw_ablation_panel(ax, [r for r in rows if r["control_source"] == src], src.upper(),
                                show_xticklabels=(i == len(sources) - 1))
            ax.set_ylabel(Y_LABEL, fontsize=LABEL_FS)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
        for ax, src in zip(axes, sources):
            draw_ablation_panel(ax, [r for r in rows if r["control_source"] == src], src.upper())
        axes[0].set_ylabel(Y_LABEL, fontsize=LABEL_FS)

    fig.suptitle("Ablation Study on Disguised LaLonde (1986) — Capability Ladder on ATT",
                 fontsize=TITLE_FS)
    place_note(fig, list(axes), NOTE)
    fig.savefig(out, dpi=300)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
