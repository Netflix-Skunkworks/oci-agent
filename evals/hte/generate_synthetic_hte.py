"""Generate a synthetic clustered HTE dataset with a *known* within-group contrast.

The bundled ACIC-2018 "Learning Mindsets" dataset (see fetch_data.py) is a good
schema match for the within-group CATE-contrast estimand, but its only cleanly
identified heterogeneity is a single -0.08 term on C1 in {1,13,14}. That signal
sits below the estimator's sampling noise, so on RMSE / interval score a
"predict ~0" prompt baseline is essentially unbeatable and scaffolding looks bad
for the wrong reason (see evals/hte/README.md).

This generator produces an alternative dataset with the *same on-disk schema*
(so the notebook and eval need no schema changes) but a strong, level-varying,
exactly-known within-group contrast, plus confounding structure designed so the
five ablation arms separate:

  - The treatment effect depends only on the categorical C1 ("student type"),
    constant within a school. Within a school the school effect gamma_j and the
    school-level covariates X1/X2 are constant, so the within-school contrast of
    C1=c vs the reference r is exactly

        alpha(c) - alpha(r),

    a fully known, gamma-free ground truth (identical identification argument to
    the mindset study, just with a much larger, level-varying alpha).
  - Treatment is confounded by student covariates X3/X4/X5/S3/C2 (which also drive
    the outcome), so a naive treated-minus-control-by-C1 comparison is biased —
    only covariate adjustment removes it.
  - Treatment probability and the outcome also both load on the school effect
    gamma_j, so a *pooled* estimator that ignores the school grouping keeps a
    residual bias that only within-school (group fixed-effect) differencing
    removes. This is what gives the fully scaffolded notebook its edge over an
    unstructured DML script.

Intended arm ordering on this data (increasing accuracy / interval score):
    prompt_only < prompt_data < code_free < code_dml <= scaffolded

Outputs (both gitignored; regenerate rather than commit):
    evals/hte/data/synthetic_hte.csv     # schoolid,Z,Y,S3,C1,C2,C3,XC,X1..X5
    evals/hte/synthetic_hte.json         # exact truth: reference + per-level alpha

Usage:
    python evals/hte/generate_synthetic_hte.py
    python evals/hte/generate_synthetic_hte.py --groups 100 --per-group 150 --seed 7
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "evals" / "hte" / "data"
DATA_PATH = DATA_DIR / "synthetic_hte.csv"
CONFIG_PATH = REPO_ROOT / "evals" / "hte" / "synthetic_hte.json"

# Per-C1-level treatment-effect offsets. Index = C1 level; the level whose alpha
# is 0.0 is used as the reference, and it is over-sampled so it is also the modal
# C1 level (the notebook and eval both pick reference = mode(C1)). The non-zero
# levels span roughly +/-0.5, far above the ~0.03-0.05 estimator noise floor.
# The offsets are the same set of magnitudes as a linear ramp, but deliberately
# SHUFFLED so they are non-monotonic in the level index: C1 is an arbitrary
# category label, so a prompt-only baseline cannot recover the ranking from the
# covariate's ordering alone (it must read the data to do better than a guess).
DEFAULT_ALPHA = [0.30, -0.50, 0.45, -0.20, 0.60, 0.00, -0.35, 0.15]


def _reference_index(alpha: list[float]) -> int:
    return int(np.argmin(np.abs(np.asarray(alpha))))


def generate(
    *,
    groups: int = 80,
    per_group: int = 130,
    alpha: list[float] | None = None,
    gamma_sd: float = 0.6,
    sigma_y: float = 1.0,
    school_confounding: float = 0.8,
    seed: int = 20260716,
) -> tuple[pd.DataFrame, dict]:
    """Return (dataframe, truth-config) for one synthetic HTE dataset."""
    alpha = list(alpha if alpha is not None else DEFAULT_ALPHA)
    n_levels = len(alpha)
    ref = _reference_index(alpha)
    rng = np.random.default_rng(seed)

    n = groups * per_group
    school = np.repeat(np.arange(groups), per_group)

    # School-level effects/covariates: constant within a school, so they cancel
    # in the within-school contrast.
    gamma = rng.normal(0.0, gamma_sd, size=groups)[school]
    x1 = rng.normal(0.0, 1.0, size=groups)[school]
    x2 = rng.normal(0.0, 1.0, size=groups)[school]

    # Student-level covariates (confounders).
    s3 = rng.integers(1, 8, size=n)               # 1..7 ordinal
    c2 = rng.binomial(1, 0.45, size=n)
    c3 = rng.binomial(1, 0.30, size=n)
    xc = rng.integers(0, 4, size=n)               # 0..3 categorical
    x3 = rng.normal(0.0, 1.0, size=n)
    x4 = rng.normal(0.0, 1.0, size=n)
    x5 = rng.normal(0.0, 1.0, size=n)

    # C1 "student type": varies within school; the reference (alpha=0) level is
    # over-sampled so it is the modal category.
    weights = np.ones(n_levels)
    weights[ref] = 2.0
    weights /= weights.sum()
    c1 = rng.choice(n_levels, size=n, p=weights)

    # Treatment assignment: confounded by student covariates AND the school
    # effect gamma_j. Overlap preserved by clipping the propensity.
    logit_e = (
        0.7 * x3 - 0.5 * x4 + 0.4 * x5
        + 0.30 * (s3 - 4) / 2.0 + 0.5 * c2
        + school_confounding * gamma
        - 0.1
    )
    e = np.clip(1.0 / (1.0 + np.exp(-logit_e)), 0.05, 0.95)
    z = rng.binomial(1, e)

    # Baseline outcome surface: strong covariate + school dependence, plus a
    # student-type baseline shift (confounds the *overall* treated-vs-control gap
    # but cancels in the within-C1 contrast of treatment effects).
    type_baseline = np.linspace(-0.5, 0.5, n_levels)[c1]
    base = (
        1.0 * x3 + 0.8 * x4 - 0.6 * x5
        + 0.4 * (s3 - 4) + 0.5 * c2 - 0.3 * c3 + 0.2 * xc
        + 0.6 * x1 - 0.4 * x2 + gamma + type_baseline
    )

    # Treatment effect depends only on C1 -> within-school contrast is exact.
    alpha_arr = np.asarray(alpha)
    tau = 0.2 + alpha_arr[c1]

    y = base + z * tau + rng.normal(0.0, sigma_y, size=n)

    df = pd.DataFrame({
        "schoolid": school.astype(np.int64),
        "Z": z.astype(np.int64),
        "Y": y.astype(np.float64),
        "S3": s3.astype(np.int64),
        "C1": c1.astype(np.int64),
        "C2": c2.astype(np.int64),
        "C3": c3.astype(np.int64),
        "XC": xc.astype(np.int64),
        "X1": x1.astype(np.float64),
        "X2": x2.astype(np.float64),
        "X3": x3.astype(np.float64),
        "X4": x4.astype(np.float64),
        "X5": x5.astype(np.float64),
    })

    config = {
        "dataset": "synthetic_hte",
        "n_rows": int(n),
        "groups": int(groups),
        "per_group": int(per_group),
        "levels": list(range(n_levels)),
        "reference_level": int(ref),
        "alpha": {str(i): float(a) for i, a in enumerate(alpha)},
        "columns": {
            "treatment": "Z",
            "outcome": "Y",
            "contrast_covariate": "C1",
            "group_column": "schoolid",
            "covariates": ["S3", "C1", "C2", "C3", "XC",
                           "X1", "X2", "X3", "X4", "X5"],
        },
        "gamma_sd": gamma_sd,
        "sigma_y": sigma_y,
        "school_confounding": school_confounding,
        "seed": seed,
    }
    return df, config


def true_contrast_from_config(config: dict, level: int, reference: int) -> float:
    """Exact within-group contrast alpha(level) - alpha(reference) from a config."""
    alpha = config["alpha"]
    return float(alpha[str(int(level))] - alpha[str(int(reference))])


def ensure(seed: int = 20260716, force: bool = False, **kwargs) -> tuple[Path, Path]:
    """Generate the CSV + truth config if missing (or --force)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and CONFIG_PATH.exists() and not force:
        print(f"kept  {DATA_PATH.relative_to(REPO_ROOT)} "
              f"(exists; use --force to regenerate)")
        return DATA_PATH, CONFIG_PATH
    df, config = generate(seed=seed, **kwargs)
    df.to_csv(DATA_PATH, index=False)
    CONFIG_PATH.write_text(json.dumps(config, indent=2))
    ref = config["reference_level"]
    print(f"wrote {DATA_PATH.relative_to(REPO_ROOT)} "
          f"({len(df)} rows x {df.shape[1]} cols)")
    print(f"wrote {CONFIG_PATH.relative_to(REPO_ROOT)} "
          f"(reference C1={ref}, {len(config['levels'])} levels)")
    # Report the exact contrasts and a naive (confounded) estimate so the SNR is
    # visible without running the full eval.
    print("  level  true_contrast  naive_diff(unadjusted)")
    for lvl in config["levels"]:
        if lvl == ref:
            continue
        true = true_contrast_from_config(config, lvl, ref)
        naive = _naive_contrast(df, lvl, ref)
        print(f"  C1={lvl:<3}  {true:+.3f}         {naive:+.3f}")
    return DATA_PATH, CONFIG_PATH


def _naive_contrast(df: pd.DataFrame, level: int, ref: int) -> float:
    """Unadjusted treated-minus-control gap at `level` minus that at `ref`."""
    def ate(mask):
        sub = df[mask]
        t = sub.loc[sub["Z"] == 1, "Y"].mean()
        c = sub.loc[sub["Z"] == 0, "Y"].mean()
        return t - c
    return float(ate(df["C1"] == level) - ate(df["C1"] == ref))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--groups", type=int, default=80)
    p.add_argument("--per-group", type=int, default=130)
    p.add_argument("--gamma-sd", type=float, default=0.6)
    p.add_argument("--sigma-y", type=float, default=1.0)
    p.add_argument("--school-confounding", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=20260716)
    p.add_argument("--force", action="store_true",
                   help="Regenerate even if the CSV/config already exist.")
    args = p.parse_args()
    ensure(seed=args.seed, force=args.force, groups=args.groups,
           per_group=args.per_group, gamma_sd=args.gamma_sd,
           sigma_y=args.sigma_y, school_confounding=args.school_confounding)


if __name__ == "__main__":
    main()
