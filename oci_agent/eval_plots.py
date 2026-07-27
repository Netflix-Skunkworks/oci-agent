"""Shared plotting + metrics for the capability-ladder ablation evals.

Used by the ATT (`evals/baseline_vs_scaffolded`), PLM (`evals/plm`), and HTE
(`evals/hte`) baseline-vs-scaffolded evals so their figures stay identical.

Each eval normalizes its results into a list of `rows`, one comparable unit
(an ACIC study for ATT; a per-treatment theta for PLM; a within-group contrast
level for HTE):

    rows = [
        {"label": "03:005",
         "truth": 1.15,
         "est": {arm_key: (estimate, ci_lower, ci_upper) | None, ...}},
        ...
    ]

`None` for an arm means it ran but produced no usable estimate (a failure);
an arm key absent from `est` means that arm was not part of the eval.

`render(rows, ...)` writes the combined figure and/or the two standalone ones
(forests, scatter). The scatter's y-axis is the mean interval (Winkler) score,
which rewards coverage AND sharpness so an arm can't win by inflating its CIs.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INTERVAL_ALPHA = 0.05  # 95% intervals
FAIL_COLOR = "0.35"
SCAFFOLDED_KEY = "scaffolded"

# Typography / glyph sizes. Bumped up (vs matplotlib defaults) so the figures
# read well at print size and don't leave large empty margins.
TICK_FS = 12       # axis tick labels
LABEL_FS = 14      # axis titles
TITLE_FS = 15      # panel titles
LEGEND_FS = 11     # legend entries
STATS_FS = 9.5     # monospace per-arm stats block
ANNOT_FS = 11      # scatter point annotations
FOREST_MARKER_S = 88     # forest estimate marker area
TRUTH_TICK_S = 380       # forest truth tick area


def interval_score(lo: float, hi: float, y: float, alpha: float = INTERVAL_ALPHA) -> float:
    """Winkler / interval score for a (1-alpha) interval (lower = better).
    Pays the width always, plus a (2/alpha)-scaled penalty for how far the truth
    falls outside — so wide intervals are not a free way to buy coverage.

    Winkler (1972, JASA); a strictly proper scoring rule per Gneiting & Raftery
    (2007, JASA); the basis of the Weighted Interval Score (Bracher et al. 2021).
    """
    score = hi - lo
    if y < lo:
        score += (2.0 / alpha) * (lo - y)
    elif y > hi:
        score += (2.0 / alpha) * (y - hi)
    return score


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def arm_stats(rows: list[dict], key: str) -> dict:
    """Aggregate one arm across rows: N, fails, RMSE, coverage, width, interval score."""
    errs, widths, covered, iscores, fails = [], [], [], [], 0
    for r in rows:
        if key not in r["est"]:
            continue
        cell = r["est"][key]
        if cell is None or not _finite(cell[0]):
            fails += 1
            continue
        est, lo, hi = cell
        y = r["truth"]
        errs.append(est - y)
        if lo is not None and hi is not None and _finite(lo) and _finite(hi):
            widths.append(hi - lo)
            covered.append(lo <= y <= hi)
            iscores.append(interval_score(lo, hi, y))
    if not errs:
        return {"n": 0, "fails": fails}
    return {
        "n": len(errs),
        "fails": fails,
        "mae": float(np.mean(np.abs(errs))),
        "rmse": float(math.sqrt(np.mean(np.square(errs)))),
        "coverage": (sum(covered), len(covered)) if covered else None,
        "width": float(np.mean(widths)) if widths else None,
        "iscore": float(np.mean(iscores)) if iscores else None,
    }


def fmt_stats(s: dict) -> str:
    if s["n"] == 0:
        return f"no usable runs (fails={s.get('fails', 0)})"
    cov = f"{s['coverage'][0]}/{s['coverage'][1]}" if s["coverage"] else "—"
    width = f"{s['width']:.2f}" if s["width"] is not None else "—"
    isc = f"{s['iscore']:.2f}" if s.get("iscore") is not None else "—"
    tail = f"  fails={s['fails']}" if s.get("fails") else ""
    return (f"n={s['n']}  RMSE={s['rmse']:.3f}  cov={cov}  width={width}  "
            f"IS={isc}{tail}")


def _cell(row: dict, key: str):
    cell = row["est"].get(key)
    if cell is None or not _finite(cell[0]):
        return None
    return cell


def draw_forest(ax, rows, arm_keys, arm_style, *, dim_non_scaffolded: bool) -> bool:
    """One row per unit: black truth tick + one marker/CI per arm. Returns True
    if any arm failed (so the caller can add a 'failed' legend entry)."""
    n = len(rows)
    y_pos = np.arange(n)
    ax.axvline(0.0, color="0.9", linewidth=0.8, zorder=0)
    for y, r in zip(y_pos, rows):
        if _finite(r["truth"]):
            ax.scatter(r["truth"], y, marker="|", s=TRUTH_TICK_S, color="black",
                       linewidths=2.0, zorder=6)

    offsets = np.linspace(0.30, -0.30, len(arm_keys)) if len(arm_keys) > 1 else [0.0]
    any_fail = False
    for off, key in zip(offsets, arm_keys):
        color, marker = arm_style.get(key, ("gray", "o"))
        alpha = 0.4 if (dim_non_scaffolded and key != SCAFFOLDED_KEY) else 1.0
        for y, r in zip(y_pos, rows):
            if key not in r["est"]:
                continue
            cell = _cell(r, key)
            if cell is None:
                any_fail = True
                ax.scatter(0.0, y + off, marker="x", s=60, color=FAIL_COLOR,
                           linewidths=1.8, alpha=0.85, zorder=4)
                continue
            est, lo, hi = cell
            if lo is not None and hi is not None and _finite(lo) and _finite(hi):
                ax.plot([lo, hi], [y + off, y + off], color=color, linewidth=2.0,
                        alpha=alpha * 0.55, solid_capstyle="butt")
            ax.scatter(est, y + off, facecolor=color, edgecolor=color, marker=marker,
                       s=FOREST_MARKER_S, linewidths=1.2, alpha=alpha, zorder=5)

    ax.set_yticks(y_pos)
    ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(axis="x", labelsize=TICK_FS)
    ax.grid(True, axis="x", alpha=0.3)
    return any_fail


def _size_for_width(w: float, wmin: float, wmax: float) -> float:
    if wmax <= wmin:
        return 320.0
    return 150.0 + 850.0 * (w - wmin) / (wmax - wmin)


def draw_scatter(ax, rows, arm_keys, arm_labels, arm_style) -> None:
    """x = RMSE (reversed, right = better); y = mean interval score (inverted,
    up = better); dot size = mean CI width."""
    pts = []
    for key in arm_keys:
        s = arm_stats(rows, key)
        if s["n"] == 0 or s.get("iscore") is None or s.get("width") is None:
            continue
        pts.append((key, s["rmse"], s["iscore"], s["width"]))
    if not pts:
        ax.text(0.5, 0.5, "no usable arms", ha="center", va="center")
        return

    widths = [w for *_, w in pts]
    wmin, wmax = min(widths), max(widths)
    rmax = max(r for _, r, _, _ in pts)
    smax = max(sc for _, _, sc, _ in pts)

    handles = []
    for key, rmse, isc, w in pts:
        color, marker = arm_style.get(key, ("gray", "o"))
        ax.scatter(rmse, isc, s=_size_for_width(w, wmin, wmax), facecolor=color,
                   edgecolor="black", marker=marker, linewidths=1.2, alpha=0.85,
                   zorder=5)
        # Identify arms via a legend instead of per-point text labels, which
        # collide when the good arms cluster together. CI width is already
        # encoded by dot size (stated in the panel title), so we don't repeat it.
        handles.append(ax.scatter([], [], facecolor=color, edgecolor="black",
                                  marker=marker, s=70, linewidths=1.0,
                                  label=f"{arm_labels[key]}  (IS={isc:.2f})"))
    # Points run along the anti-diagonal (worst arm bottom-left, best top-right),
    # so the lower-right corner (low RMSE / bad IS) is reliably empty here.
    ax.legend(handles=handles, loc="lower right", fontsize=LEGEND_FS,
              framealpha=0.95, labelspacing=0.8, borderpad=0.8)

    # Tighten the limits so the points fill the panel rather than sitting in a
    # corner surrounded by blank space.
    ax.set_ylim(smax * 1.05, -smax * 0.03)   # inverted: high score (bad) bottom, low (good) top
    ax.set_xlim(rmax * 1.08, -rmax * 0.03)   # reversed: high RMSE left, 0 (better) right
    ax.tick_params(labelsize=TICK_FS)
    ax.set_xlabel("RMSE  (→ lower is better)", fontsize=LABEL_FS)
    ax.set_ylabel("mean interval score  (↑ lower is better)", fontsize=LABEL_FS)
    ax.grid(True, alpha=0.3)
    ax.set_title("Accuracy vs interval score  (dot size ∝ CI width)", fontsize=TITLE_FS)


def _legend(ax, arm_keys, arm_labels, arm_style, any_fail: bool) -> None:
    for key in arm_keys:
        color, marker = arm_style.get(key, ("gray", "o"))
        ax.scatter([], [], facecolor=color, edgecolor=color, marker=marker, s=46,
                   label=arm_labels[key])
    ax.scatter([], [], marker="|", s=70, color="black", linewidths=1.8, label="Truth")
    if any_fail:
        ax.scatter([], [], marker="x", s=55, color=FAIL_COLOR, linewidths=1.6,
                   label="LLM failed to compute")
    ax.legend(loc="lower right", fontsize=LEGEND_FS, framealpha=0.95)


def _stats_block(rows, arm_keys, arm_labels) -> str:
    return "\n".join(f"{arm_labels[k]:<26}  {fmt_stats(arm_stats(rows, k))}"
                     for k in arm_keys)


def _row_labels(rows) -> list[str]:
    return [r["label"] for r in rows]


def _draw_forest_pair(ax_bw, ax_full, rows, arm_keys, arm_labels, arm_style,
                      best_worst, x_label, row_axis_label) -> None:
    labels = _row_labels(rows)
    fail_bw = draw_forest(ax_bw, rows, best_worst, arm_style, dim_non_scaffolded=False)
    ax_bw.set_yticklabels(labels, fontsize=TICK_FS, fontfamily="monospace")
    ax_bw.set_ylabel(row_axis_label, fontsize=LABEL_FS)
    ax_bw.set_xlabel(x_label, fontsize=LABEL_FS)
    ax_bw.set_title("Best vs Worst", fontsize=TITLE_FS)
    _legend(ax_bw, best_worst, arm_labels, arm_style, fail_bw)

    fail_full = draw_forest(ax_full, rows, arm_keys, arm_style, dim_non_scaffolded=True)
    ax_full.tick_params(labelleft=False)
    ax_full.set_xlabel(x_label, fontsize=LABEL_FS)
    ax_full.set_title("All methods (scaffolded highlighted)", fontsize=TITLE_FS)
    _legend(ax_full, arm_keys, arm_labels, arm_style, fail_full)


def _save(fig, out: Path, rows, arm_keys, *, tight: bool = False) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches": "tight", "pad_inches": 0.03} if tight else {}
    fig.savefig(out, dpi=300, **kw)
    plt.close(fig)
    present = [k for k in arm_keys if any(k in r["est"] for r in rows)]
    print(f"Wrote {out}  (rows={len(rows)}, arms={present})")


def render(rows, *, arm_keys, arm_labels, arm_style, best_worst, out: Path,
           which: str = "all", x_label: str = "estimate (95% CI)",
           row_axis_label: str = "unit", title: str = "capability ladder ablation",
           forest_row_h: float = 0.5) -> None:
    """Render the ablation figure(s). `which` in {all, combined, forests,
    scatter, bestworst, stack}. Standalone files are written as <out_stem>_forests
    / _scatter / _bestworst / _stack.

    `stack` is the Best-vs-Worst forest above the accuracy/interval-score
    scatter. `forest_row_h` scales the forest panel's height per row; lower it
    (e.g. for a many-row eval) to keep the forest from dominating the figure."""
    rows = sorted(rows, key=lambda r: (r["truth"] if _finite(r["truth"]) else 0.0))
    arm_keys = [k for k in arm_keys if any(k in r["est"] for r in rows)]
    best_worst = [k for k in best_worst if k in arm_keys]
    n = len(rows)

    def suffixed(tag):
        return out.with_name(f"{out.stem}_{tag}{out.suffix}")

    if which in ("all", "combined"):
        forest_h = 0.55 * n + 2.0
        fig = plt.figure(figsize=(15.0, forest_h + 6.5))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 2], height_ratios=[forest_h, 6.0])
        ax_bw = fig.add_subplot(gs[0, 0])
        ax_full = fig.add_subplot(gs[0, 1], sharey=ax_bw)
        _draw_forest_pair(ax_bw, ax_full, rows, arm_keys, arm_labels, arm_style,
                          best_worst, x_label, row_axis_label)
        ax_sc = fig.add_subplot(gs[1, :])
        draw_scatter(ax_sc, rows, arm_keys, arm_labels, arm_style)
        fig.suptitle(title, fontsize=13, y=0.995)
        fig.text(0.5, 0.965, _stats_block(rows, arm_keys, arm_labels), ha="center",
                 va="top", fontsize=STATS_FS, family="monospace", linespacing=1.5)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        _save(fig, out, rows, arm_keys)

    if which in ("all", "forests"):
        # Stacked top/bottom (Best-vs-Worst above, all methods below) rather than
        # side-by-side, so each panel spans the full width and reads clearly when
        # scaled to a paper column. The panels share the x (estimate) axis.
        fig, (ax_bw, ax_full) = plt.subplots(
            2, 1, figsize=(9.0, 2 * (0.42 * n + 1.7) + 1.2), sharex=True)
        fail_bw = draw_forest(ax_bw, rows, best_worst, arm_style,
                              dim_non_scaffolded=False)
        ax_bw.set_yticklabels(_row_labels(rows), fontsize=TICK_FS,
                              fontfamily="monospace")
        ax_bw.set_ylabel(row_axis_label, fontsize=LABEL_FS)
        ax_bw.set_title("Best vs Worst", fontsize=TITLE_FS)
        _legend(ax_bw, best_worst, arm_labels, arm_style, fail_bw)

        fail_full = draw_forest(ax_full, rows, arm_keys, arm_style,
                                dim_non_scaffolded=True)
        ax_full.set_yticklabels(_row_labels(rows), fontsize=TICK_FS,
                                fontfamily="monospace")
        ax_full.set_ylabel(row_axis_label, fontsize=LABEL_FS)
        ax_full.set_xlabel(x_label, fontsize=LABEL_FS)
        ax_full.set_title("All methods (scaffolded highlighted)", fontsize=TITLE_FS)
        _legend(ax_full, arm_keys, arm_labels, arm_style, fail_full)

        fig.suptitle(title, fontsize=13, y=0.995)
        fig.text(0.5, 0.965, _stats_block(rows, arm_keys, arm_labels), ha="center",
                 va="top", fontsize=STATS_FS, family="monospace", linespacing=1.5)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        _save(fig, suffixed("forests"), rows, arm_keys)

    if which in ("all", "bestworst"):
        # Just the Best-vs-Worst forest (prompt-only vs scaffolded), standalone.
        fig, ax = plt.subplots(figsize=(8.5, 0.55 * n + 2.5))
        fail = draw_forest(ax, rows, best_worst, arm_style, dim_non_scaffolded=False)
        ax.set_yticklabels(_row_labels(rows), fontsize=TICK_FS, fontfamily="monospace")
        ax.set_ylabel(row_axis_label, fontsize=LABEL_FS)
        ax.set_xlabel(x_label, fontsize=LABEL_FS)
        ax.set_title("Best vs Worst", fontsize=TITLE_FS)
        _legend(ax, best_worst, arm_labels, arm_style, fail)
        fig.suptitle(title, fontsize=13)
        fig.text(0.5, 0.93, _stats_block(rows, best_worst, arm_labels), ha="center",
                 va="top", fontsize=STATS_FS, family="monospace", linespacing=1.5)
        fig.tight_layout(rect=(0, 0, 1, 0.85))
        _save(fig, suffixed("bestworst"), rows, best_worst)

    if which in ("all", "stack"):
        # Best-vs-Worst forest stacked directly on top of the scatter, as a
        # standalone per-eval figure. `forest_row_h` lets a many-row eval (e.g.
        # PLM) shrink the forest's y-axis so it doesn't dwarf the scatter.
        forest_h = forest_row_h * n + 1.9
        scatter_h = 5.6
        fig = plt.figure(figsize=(9.5, forest_h + scatter_h))
        gs = fig.add_gridspec(2, 1, height_ratios=[forest_h, scatter_h], hspace=0.30)
        ax_bw = fig.add_subplot(gs[0])
        fail = draw_forest(ax_bw, rows, best_worst, arm_style,
                           dim_non_scaffolded=False)
        ax_bw.set_yticklabels(_row_labels(rows), fontsize=TICK_FS,
                              fontfamily="monospace")
        ax_bw.set_ylabel(row_axis_label, fontsize=LABEL_FS)
        ax_bw.set_xlabel(x_label, fontsize=LABEL_FS)
        ax_bw.set_title("Best vs Worst", fontsize=TITLE_FS)
        _legend(ax_bw, best_worst, arm_labels, arm_style, fail)
        ax_sc = fig.add_subplot(gs[1])
        draw_scatter(ax_sc, rows, arm_keys, arm_labels, arm_style)
        fig.tight_layout()
        _save(fig, suffixed("stack"), rows, arm_keys, tight=True)

    if which in ("all", "scatter"):
        fig, ax = plt.subplots(figsize=(10.0, 5.8))
        draw_scatter(ax, rows, arm_keys, arm_labels, arm_style)
        fig.tight_layout()
        _save(fig, suffixed("scatter"), rows, arm_keys)

    for k in arm_keys:
        print(f"  {arm_labels[k]:<26} {fmt_stats(arm_stats(rows, k))}")
