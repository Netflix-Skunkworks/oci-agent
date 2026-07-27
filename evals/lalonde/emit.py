"""Emit disguised LaLonde bootstrap replicates in the ACIC on-disk format the
OCI agent already consumes, so `oci_agent.agent {run,loop}` executes them
with NO changes beyond a one-line `DATA_ROOT` parameter in notebooks/econml.ipynb.

Per replicate `<source>_rep<seed>`:
  data_acic/<tag>/x.csv            covariates x_1..x_8
  data_acic/<tag>/1/zymu_1.csv     z, y0, y1 (both = observed y), mu0, mu1

get_dataset() reconstructs y = where(z, y1, y0); setting y0=y1=y hands it the
observed outcome regardless of z. mu1-mu0 encodes the hidden experimental target
(scaled into the replicate's disguised units) for scoring.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import disguise as D

HERE = Path(__file__).resolve().parent
_TARGET = D.experimental_benchmark()["diff_in_means"]   # ~$1,794 (hidden)

_PLAN = """# Analysis Plan: Scenario {tag}

Estimate the average treatment effect of `treatment` on `outcome` using Double
Machine Learning / AIPW.

- Treatment: `treatment` (binary 0/1); unit `unit_id`.
- Outcome: `outcome` (continuous).
- Confounders (all pre-treatment): {cov_list}.
- Placebo: the analysis should verify a pre-treatment measure shows no effect.

Observational data; treatment was NOT randomised. Check covariate balance and
propensity overlap before trusting the estimate.
"""


def emit_replicate(control_source: str, seed: int, out_root: Path) -> dict:
    df, key = D.make_disguised_replicate(control_source, seed=seed)
    x_cols = [c for c in df.columns if c.startswith("x_")]
    tag = f"{control_source}_rep{seed}"
    root = out_root / tag
    (root / "1").mkdir(parents=True, exist_ok=True)

    df[x_cols].to_csv(root / "x.csv", index=False)
    y = df["y"].to_numpy()
    true_att = key.a * _TARGET
    zymu = pd.DataFrame({
        "z": df["z"].to_numpy(), "y0": y, "y1": y,
        "mu0": np.zeros(len(df)), "mu1": np.full(len(df), true_att),
    })
    zymu.to_csv(root / "1" / "zymu_1.csv", index=False)

    return {
        "tag": tag, "control_source": control_source, "seed": seed,
        "scale_a": key.a, "target_dollars": _TARGET, "true_att": true_att,
        "n_rows": int(len(df)), "n_treated": int((df["z"] == 1).sum()),
        "data_root": str(root.resolve()),
        "acic_treatment": 1, "acic_response": 1,
        "covariates": x_cols,
        "plan_text": _PLAN.format(tag=tag, cov_list=", ".join(f"`{c}`" for c in x_cols)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-root", type=Path, default=HERE / "data_acic")
    p.add_argument("--sources", default="psid,cps")
    p.add_argument("--n-reps", type=int, default=10)
    p.add_argument("--seed0", type=int, default=1000)
    args = p.parse_args()

    manifest = []
    for src in [s.strip() for s in args.sources.split(",")]:
        for i in range(args.n_reps):
            rec = emit_replicate(src, args.seed0 + i, args.out_root)
            manifest.append(rec)
            print(f"emit {rec['tag']:<16} n={rec['n_rows']:<6} a={rec['scale_a']:.2f} "
                  f"true_att(disguised)={rec['true_att']:.0f}")
    (args.out_root).mkdir(parents=True, exist_ok=True)
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {len(manifest)} replicates -> {args.out_root}")
    print(f"Hidden experimental target (original $): {_TARGET:,.1f}")


if __name__ == "__main__":
    main()
