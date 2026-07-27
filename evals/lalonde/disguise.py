"""Disguise the LaLonde/NSW data so an LLM cannot recognise it and recall the
canonical treatment effect (~$1,794) from memory, and produce independent
bootstrap replicates.

The observational challenge set is the NSW *experimental treated* units glued
onto a non-experimental comparison group (PSID or CPS). A naive estimate on it
is badly biased because the groups barely overlap; the experimental effect
(~$1,794, never shown to the agent) is the target.

HARDENED disguise (v2) — the v1 disguise (anonymise + affine rescale) leaked: a
prompt-only model still recalled ~$1,800 from a 5-row sample, recognising the
dataset from its size/covariate fingerprint. v2 adds:
  * Random ORTHOGONAL rotation of the standardised covariates — preserves their
    linear span (estimand unchanged for flexible learners) but destroys the
    per-covariate identity (no recognisable age/education/re74/... columns).
  * A random number of pure-noise covariates — independent of T and Y (estimand
    unchanged), so the covariate COUNT also varies.
Plus the v1 layers: anonymise to z/y/x_i, per-replicate affine outcome rescale
`a` (recorded; estimates map back by ÷a), per-column affine + shuffle.

Public data provenance: LaLonde (1986); Dehejia & Wahba (1999/2002) subsample.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
COVARIATES = ["age", "education", "black", "hispanic", "married",
              "nodegree", "re74", "re75"]
OUTCOME = "re78"


def load_experimental() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "nsw_dw.csv")


def load_observational(control_source: str = "psid") -> pd.DataFrame:
    exp = load_experimental()
    treated = exp[exp["treat"] == 1].copy()
    ctrl_file = {"psid": "psid_controls.csv", "cps": "cps_controls.csv"}[control_source]
    controls = pd.read_csv(DATA_DIR / ctrl_file).copy()
    controls["treat"] = 0
    keep = ["treat", OUTCOME] + COVARIATES
    return pd.concat([treated[keep], controls[keep]], ignore_index=True)


def experimental_benchmark() -> dict:
    """The hidden target: the randomised-experiment effect (diff-in-means)."""
    exp = load_experimental()
    t = exp.loc[exp["treat"] == 1, OUTCOME]
    c = exp.loc[exp["treat"] == 0, OUTCOME]
    return {"diff_in_means": float(t.mean() - c.mean())}


@dataclass
class DisguiseKey:
    a: float            # original_effect = disguised_effect / a
    b: float
    n_covariates: int


def bootstrap_replicate(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Full-size bootstrap resample (with replacement) of treated and controls.

    Earlier this subsampled to varied sizes (60-100% treated) to break the
    185/2,675 size fingerprint — but the prompt/scaffold never see n (the probe
    withholds it and the Actor/Critic see only the anonymized schema), so the
    subsampling was not needed for leak-proofing, and it starved the small-sample
    AIPW-ATT under poor overlap. Full-size bootstrap keeps cross-replicate
    variability without shrinking the sample; anonymization + rotation + noise
    still block recognition (confirmed by the delta probe)."""
    rng = np.random.default_rng(seed)
    treated = df[df["treat"] == 1]
    controls = df[df["treat"] == 0]
    t_idx = rng.choice(len(treated), size=len(treated), replace=True)
    c_idx = rng.choice(len(controls), size=len(controls), replace=True)
    return pd.concat([treated.iloc[t_idx], controls.iloc[c_idx]], ignore_index=True)


def disguise(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, DisguiseKey]:
    rng = np.random.default_rng(seed)
    a = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
    b = float(rng.normal(0.0, 100.0))

    out = pd.DataFrame()
    out["z"] = df["treat"].astype(int).to_numpy()
    out["y"] = a * df[OUTCOME].to_numpy(dtype=float) + b

    # standardise, then random orthogonal rotation (preserves span -> estimand)
    X = df[COVARIATES].to_numpy(dtype=float)
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    k = Xs.shape[1]
    Q, _ = np.linalg.qr(rng.normal(size=(k, k)))
    Xr = Xs @ Q

    # pad with a random number of pure-noise covariates (indep of T, Y)
    n_noise = int(rng.integers(0, 7))
    if n_noise:
        Xr = np.column_stack([Xr, rng.normal(size=(len(Xr), n_noise))])

    # shuffle columns, per-column affine, rename x_1..x_m
    m = Xr.shape[1]
    for new_idx, src in enumerate(rng.permutation(m)):
        out[f"x_{new_idx + 1}"] = rng.uniform(0.5, 2.0) * Xr[:, src] + rng.normal()

    return out, DisguiseKey(a=a, b=b, n_covariates=m)


def make_disguised_replicate(control_source: str, seed: int
                             ) -> tuple[pd.DataFrame, DisguiseKey]:
    obs = load_observational(control_source)
    return disguise(bootstrap_replicate(obs, seed=seed), seed=seed)
