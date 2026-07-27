"""Combined KDD figure for disguised LaLonde (1986).

Row 1 (span): the prompt+data injected-shift disguise check.
Row 2 (1x2):  the ATT capability-ladder ablation, PSID | CPS.

Reuses the exact panel drawers from shift_plot / ablation_plot so the combined
figure matches the standalone ones. Reads the committed results/ snapshots by
default, so it reproduces from the repo without re-running the evals. Sized for
KDD / ACM sigconf (double-column span ~7.0in, 300 dpi).

  python -m evals.lalonde.combo_plot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ablation_plot as A  # noqa: E402
import shift_plot as S  # noqa: E402

NOTE = ("Each point is a disguised bootstrap replication of LaLonde data (disguised to avoid "
        "training leakage).  (a) prompt+data injected-shift check: estimates track the mean "
        "shift (fit lines) rather than pinning at the memorized $1,794 (dashed).  (b, c) ATT "
        "capability ladder: median absolute % error vs $1,794, min & max per arm removed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", type=Path, default=HERE / "results" / "shift_prompt_data.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "lalonde_combo.png")
    args = ap.parse_args()
    shift_rows = [json.loads(l) for l in args.shift.read_text().splitlines() if l.strip()]
    abl_rows = A.load_rows()

    fig, axd = plt.subplot_mosaic([["top", "top"], ["bl", "br"]], figsize=(7.0, 7.8),
                                  gridspec_kw={"height_ratios": [1.05, 1.0]})
    ax_top, ax_bl, ax_br = axd["top"], axd["bl"], axd["br"]

    arm, _ = S.draw_shift(ax_top, shift_rows)
    ax_top.set_title(f"(a)  Injected-shift disguise check — {S.ARM_DISP[arm][0]}", fontsize=A.PANEL_FS)

    A.draw_ablation_panel(ax_bl, [r for r in abl_rows if r["control_source"] == "psid"], "(b)  PSID")
    A.draw_ablation_panel(ax_br, [r for r in abl_rows if r["control_source"] == "cps"], "(c)  CPS")
    ax_bl.set_ylabel(A.Y_LABEL, fontsize=A.LABEL_FS)
    ax_br.tick_params(labelleft=False)

    fig.suptitle("Disguised LaLonde (1986): shift disguise check and ATT capability ladder",
                 fontsize=A.TITLE_FS)
    A.place_note(fig, [ax_bl, ax_br], NOTE)
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}  (shift arm={arm})")


if __name__ == "__main__":
    main()
