from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

Model = Literal["plm", "logistic"]
TreatmentKind = Literal["continuous", "binary"]
TreatmentSpec = TreatmentKind | Sequence[TreatmentKind]
Vectorizable = float | Sequence[float] | np.ndarray


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
def _broadcast_to_vector(value: Vectorizable, length: int, name: str) -> np.ndarray:
    """Broadcast a scalar to length ``length``, or validate an existing vector."""
    arr = np.asarray(value, dtype=float)

    if arr.ndim == 0:
        return np.full(length, float(arr))

    arr = np.ravel(arr)
    if arr.shape[0] != length:
        raise ValueError(f"{name} must be a scalar or have length {length}.")

    return arr.astype(float)


def _standardize(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Center and scale to unit standard deviation, guarding against zero sd."""
    mean = np.mean(a, axis=axis, keepdims=True)
    sd = np.std(a, axis=axis, keepdims=True)
    sd = np.where(sd == 0, 1.0, sd)
    return (a - mean) / sd


def _expit(a: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(a, -40.0, 40.0)))


def _calibrate_logit_intercept(
    eta_without_intercept: np.ndarray,
    target_mean: float,
    lower: float = -30.0,
    upper: float = 30.0,
    max_iter: int = 100,
) -> float:
    """Find c such that mean(expit(c + eta)) is approximately target_mean."""
    lo, hi = lower, upper

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        mean_prob = _expit(mid + eta_without_intercept).mean()

        if mean_prob < target_mean:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Argument validation and parameter broadcasting
# ---------------------------------------------------------------------------
@dataclass
class ParameterVectors:
    """Per-treatment parameters, each broadcast to length q."""

    theta: np.ndarray
    confounding_strength: np.ndarray
    sigma_t: np.ndarray
    treatment_prevalence: np.ndarray


def _normalize_treatment_kinds(treatment: TreatmentSpec, q: int) -> list[TreatmentKind]:
    """Broadcast a scalar treatment kind or validate a per-column list."""
    if isinstance(treatment, str):
        if treatment not in {"continuous", "binary"}:
            raise ValueError("treatment must be either 'continuous' or 'binary'.")
        return [treatment] * q

    kinds = list(treatment)
    if len(kinds) != q:
        raise ValueError(f"treatment must be a scalar or have length {q}.")

    for kind in kinds:
        if kind not in {"continuous", "binary"}:
            raise ValueError("Each treatment entry must be 'continuous' or 'binary'.")

    return kinds


def _validate_scalar_args(
    *,
    n: int,
    p: int,
    n_treatments: int,
    rho: float,
    treatment_error_corr: float,
    treatment: TreatmentSpec,
    model: Model,
    outcome_prevalence: float,
) -> None:
    """Validate the scalar arguments that do not depend on q."""
    if n <= 0:
        raise ValueError("n must be positive.")

    if p < 5:
        raise ValueError("p must be at least 5.")

    if n_treatments <= 0:
        raise ValueError("n_treatments must be positive.")

    if not (-0.99 < rho < 0.99):
        raise ValueError("rho must be between -0.99 and 0.99.")

    if not (-0.99 < treatment_error_corr < 0.99):
        raise ValueError("treatment_error_corr must be between -0.99 and 0.99.")

    _normalize_treatment_kinds(treatment, n_treatments)

    if model not in {"plm", "logistic"}:
        raise ValueError("model must be either 'plm' or 'logistic'.")

    if model == "logistic" and not (0.0 < outcome_prevalence < 1.0):
        raise ValueError("outcome_prevalence must be strictly between 0 and 1.")


def _build_parameter_vectors(
    *,
    q: int,
    treatment_kinds: list[TreatmentKind],
    theta: Vectorizable,
    confounding_strength: Vectorizable,
    sigma_t: Vectorizable,
    treatment_prevalence: Vectorizable,
) -> ParameterVectors:
    """Broadcast per-treatment parameters to length q and validate them."""
    vectors = ParameterVectors(
        theta=_broadcast_to_vector(theta, q, "theta"),
        confounding_strength=_broadcast_to_vector(
            confounding_strength, q, "confounding_strength"
        ),
        sigma_t=_broadcast_to_vector(sigma_t, q, "sigma_t"),
        treatment_prevalence=_broadcast_to_vector(
            treatment_prevalence, q, "treatment_prevalence"
        ),
    )

    cont_mask = np.array([k == "continuous" for k in treatment_kinds])
    bin_mask = ~cont_mask

    if cont_mask.any() and np.any(vectors.sigma_t[cont_mask] <= 0):
        raise ValueError("sigma_t entries for continuous treatments must be positive.")

    if bin_mask.any() and np.any(
        (vectors.treatment_prevalence[bin_mask] <= 0.0)
        | (vectors.treatment_prevalence[bin_mask] >= 1.0)
    ):
        raise ValueError(
            "treatment_prevalence entries for binary treatments must be strictly "
            "between 0 and 1."
        )

    return vectors


# ---------------------------------------------------------------------------
# Data-generating components
# ---------------------------------------------------------------------------
def _generate_covariates(
    rng: np.random.Generator, n: int, p: int, rho: float
) -> np.ndarray:
    """Draw n correlated Gaussian covariates with an AR(1) covariance."""
    idx = np.arange(p)
    cov_x = rho ** np.abs(np.subtract.outer(idx, idx))
    return rng.multivariate_normal(mean=np.zeros(p), cov=cov_x, size=n)


def _build_treatment_signal(
    rng: np.random.Generator,
    X: np.ndarray,
    confounding_strength: np.ndarray,
    q: int,
) -> np.ndarray:
    """
    Construct the standardized treatment nuisance signal m_signal, shape (n, q).

    Each treatment gets a different (random but reproducible) function of X,
    while all treatments share confounding through the same covariates.
    """
    x0, x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]

    treatment_basis = np.column_stack(
        [
            x0,
            x1,
            np.sin(x2),
            x3 * x4,
            x0**2,
            np.cos(x1 + x2),
            x2**2,
            x0 * x3,
        ]
    )

    loadings = rng.normal(loc=0.0, scale=1.0, size=(treatment_basis.shape[1], q))
    m_raw = treatment_basis @ loadings
    return _standardize(m_raw, axis=0) * confounding_strength.reshape(1, q)


@dataclass
class TreatmentDraw:
    """Realized treatment and its true nuisance functions, shapes (n, q)."""

    T: np.ndarray
    m0: np.ndarray  # E[T | X]
    V: np.ndarray  # T - m0
    e0: np.ndarray | None  # P[T_j = 1 | X], binary only
    treatment_intercepts: np.ndarray | None  # binary only


def _generate_treatment(
    rng: np.random.Generator,
    m_signal: np.ndarray,
    *,
    treatment_kinds: list[TreatmentKind],
    sigma_t: np.ndarray,
    treatment_error_corr: float,
    treatment_prevalence: np.ndarray,
    n: int,
    q: int,
) -> TreatmentDraw:
    """Draw per-column continuous (m0 + noise) or binary (Bernoulli) treatments."""
    if all(kind == "continuous" for kind in treatment_kinds):
        m0 = m_signal

        idx_t = np.arange(q)
        corr_t = treatment_error_corr ** np.abs(np.subtract.outer(idx_t, idx_t))
        cov_v = np.outer(sigma_t, sigma_t) * corr_t

        V = rng.multivariate_normal(mean=np.zeros(q), cov=cov_v, size=n)
        T = m0 + V

        return TreatmentDraw(T=T, m0=m0, V=T - m0, e0=None, treatment_intercepts=None)

    if all(kind == "binary" for kind in treatment_kinds):
        treatment_intercepts = np.array(
            [
                _calibrate_logit_intercept(
                    eta_without_intercept=m_signal[:, j],
                    target_mean=treatment_prevalence[j],
                )
                for j in range(q)
            ]
        )

        e0 = _expit(m_signal + treatment_intercepts.reshape(1, q))
        T = rng.binomial(n=1, p=e0, size=(n, q)).astype(float)

        return TreatmentDraw(
            T=T, m0=e0, V=T - e0, e0=e0, treatment_intercepts=treatment_intercepts
        )

    # Mixed continuous + binary: generate each column independently.
    cont_idx = [j for j, kind in enumerate(treatment_kinds) if kind == "continuous"]
    bin_idx = [j for j, kind in enumerate(treatment_kinds) if kind == "binary"]

    T = np.zeros((n, q), dtype=float)
    m0 = np.zeros((n, q), dtype=float)
    e0 = np.full((n, q), np.nan)
    treatment_intercepts = np.full(q, np.nan)

    if cont_idx:
        m0[:, cont_idx] = m_signal[:, cont_idx]

        if len(cont_idx) == 1:
            j = cont_idx[0]
            V_j = rng.normal(loc=0.0, scale=sigma_t[j], size=n)
            T[:, j] = m0[:, j] + V_j
        else:
            idx_t = np.array(cont_idx)
            corr_t = treatment_error_corr ** np.abs(np.subtract.outer(idx_t, idx_t))
            cov_v = np.outer(sigma_t[idx_t], sigma_t[idx_t]) * corr_t
            V = rng.multivariate_normal(mean=np.zeros(len(cont_idx)), cov=cov_v, size=n)
            T[:, cont_idx] = m0[:, cont_idx] + V

    if bin_idx:
        for j in bin_idx:
            intercept = _calibrate_logit_intercept(
                eta_without_intercept=m_signal[:, j],
                target_mean=treatment_prevalence[j],
            )
            treatment_intercepts[j] = intercept
            e0_j = _expit(m_signal[:, j] + intercept)
            e0[:, j] = e0_j
            m0[:, j] = e0_j
            T[:, j] = rng.binomial(n=1, p=e0_j, size=n).astype(float)

    return TreatmentDraw(
        T=T,
        m0=m0,
        V=T - m0,
        e0=e0,
        treatment_intercepts=treatment_intercepts,
    )


def _build_outcome_signal(X: np.ndarray, outcome_signal_strength: float) -> np.ndarray:
    """Construct the standardized nonlinear nuisance signal for the outcome."""
    x0, x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]

    outcome_raw = (
        1.0 * np.sin(x0)
        + 0.7 * x1**2
        - 0.5 * x2 * x3
        + 0.4 * np.exp(-(x4**2))
        + 0.2 * x0 * x1
    )
    return outcome_signal_strength * _standardize(outcome_raw)


@dataclass
class OutcomeDraw:
    """Realized outcome and its true nuisance functions."""

    Y: np.ndarray
    g0: np.ndarray | None  # g0(X), PLM only
    mu_y_x: np.ndarray | None  # E[Y | X], PLM only
    r0: np.ndarray | None  # logit nuisance, logistic only
    p_y_given_t_x: np.ndarray | None  # P(Y=1 | T, X), logistic only
    outcome_intercept: float | None  # logistic only
    eps: np.ndarray  # outcome noise (plm) or Y - P(Y=1|T,X) (logistic)
    outcome_residual: np.ndarray  # Y - E[Y | X]


def _generate_outcome(
    rng: np.random.Generator,
    *,
    T: np.ndarray,
    m0: np.ndarray,
    theta: np.ndarray,
    outcome_signal: np.ndarray,
    model: Model,
    sigma_y: float,
    outcome_prevalence: float,
    n: int,
) -> OutcomeDraw:
    """Draw the outcome under the identity-link PLM or the logistic PLM."""
    linear_treatment_index = T @ theta

    if model == "plm":
        g0 = outcome_signal
        eps = rng.normal(loc=0.0, scale=sigma_y, size=n)
        Y = linear_treatment_index + g0 + eps

        # True E[Y | X] and the Robinson (residual-on-residual) outcome residual.
        mu_y_x = m0 @ theta + g0

        return OutcomeDraw(
            Y=Y,
            g0=g0,
            mu_y_x=mu_y_x,
            r0=None,
            p_y_given_t_x=None,
            outcome_intercept=None,
            eps=eps,
            outcome_residual=Y - mu_y_x,
        )

    # Logistic PLM: r0(X) is the nonparametric component in the logit index.
    eta_without_intercept = linear_treatment_index + outcome_signal
    outcome_intercept = _calibrate_logit_intercept(
        eta_without_intercept=eta_without_intercept,
        target_mean=outcome_prevalence,
    )

    r0 = outcome_intercept + outcome_signal
    p_y_given_t_x = _expit(linear_treatment_index + r0)
    Y = rng.binomial(n=1, p=p_y_given_t_x, size=n).astype(float)

    # These are useful for debugging nuisance estimates. They are not the
    # residuals for an OLS residual-on-residual final stage.
    return OutcomeDraw(
        Y=Y,
        g0=None,
        mu_y_x=None,
        r0=r0,
        p_y_given_t_x=p_y_given_t_x,
        outcome_intercept=outcome_intercept,
        eps=Y - p_y_given_t_x,
        outcome_residual=Y - p_y_given_t_x,
    )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def _assemble_dataframe(
    X: np.ndarray, T: np.ndarray, Y: np.ndarray, x_cols: list[str], t_cols: list[str]
) -> pd.DataFrame:
    df = pd.DataFrame(X, columns=x_cols)
    for j, col in enumerate(t_cols):
        df[col] = T[:, j]
    df["Y"] = Y
    return df


def _build_oracle(
    *,
    model: Model,
    treatment: TreatmentSpec,
    treatment_kinds: list[TreatmentKind],
    params: ParameterVectors,
    treatment_draw: TreatmentDraw,
    outcome_draw: OutcomeDraw,
    X: np.ndarray,
    x_cols: list[str],
    t_cols: list[str],
    q: int,
    n: int,
    p: int,
    rho: float,
    outcome_signal_strength: float,
    sigma_y: float,
    treatment_error_corr: float,
    outcome_prevalence: float,
) -> dict[str, Any]:
    """Collect the true nuisance functions, oracle residuals, and design parameters."""
    return {
        "model": model,
        "treatment": treatment,
        "treatment_kinds": treatment_kinds,
        "theta": params.theta,
        "x_cols": x_cols,
        "t_cols": t_cols,
        "t_col": t_cols[0] if q == 1 else None,
        "y_col": "Y",
        # Treatment nuisance.
        "m0": treatment_draw.m0,  # E[T | X], shape (n, q)
        "e0": treatment_draw.e0,  # P[T_j = 1 | X], binary only
        "treatment_intercepts": treatment_draw.treatment_intercepts,
        "treatment_residual": treatment_draw.V,  # T - E[T | X], shape (n, q)
        # Identity-link PLM nuisances.
        "g0": outcome_draw.g0,  # g0(X), PLM only
        "mu_y_x": outcome_draw.mu_y_x,  # E[Y | X], PLM only
        # Logistic PLM nuisances.
        "r0": outcome_draw.r0,  # logit nuisance, logistic only
        "p_y_given_t_x": outcome_draw.p_y_given_t_x,  # P(Y=1 | T, X), logistic only
        "outcome_intercept": outcome_draw.outcome_intercept,
        # Outcome residuals.
        "outcome_residual": outcome_draw.outcome_residual,
        "eps": outcome_draw.eps,
        # Raw arrays.
        "X": X,
        "T": treatment_draw.T,
        "Y": outcome_draw.Y,
        # Design parameters.
        "n": n,
        "p": p,
        "n_treatments": q,
        "rho": rho,
        "confounding_strength": params.confounding_strength,
        "outcome_signal_strength": outcome_signal_strength,
        "sigma_t": params.sigma_t,
        "sigma_y": sigma_y,
        "treatment_error_corr": treatment_error_corr,
        "treatment_prevalence": params.treatment_prevalence,
        "outcome_prevalence": outcome_prevalence,
    }


def make_partially_linear_data(
    n: int = 10_000,
    p: int = 10,
    n_treatments: int = 1,
    model: Model = "plm",
    treatment: TreatmentSpec = "continuous",
    theta: Vectorizable = 1.0,
    seed: int | None = 123,
    rho: float = 0.3,
    confounding_strength: Vectorizable = 1.0,
    outcome_signal_strength: float = 1.0,
    sigma_t: Vectorizable = 1.0,
    sigma_y: float = 1.0,
    treatment_error_corr: float = 0.2,
    treatment_prevalence: Vectorizable = 0.5,
    outcome_prevalence: float = 0.4,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Generate synthetic data for identity-link and logistic partially linear models.

    The identity-link PLM is

        Y = T @ theta + g0(X) + eps,
        T = m0(X) + V.

    The logistic partially linear model is

        P(Y = 1 | T, X) = expit(T @ theta + r0(X)).

    Parameters
    ----------
    n:
        Number of observations.

    p:
        Number of covariates. Must be at least 5.

    n_treatments:
        Number of treatment coordinates. If n_treatments=1, the treatment
        column is named "T". If n_treatments > 1, treatment columns are named
        "T0", "T1", ..., "T{q-1}".

    model:
        "plm" for the identity-link partially linear model.
        "logistic" for the partially linear logistic model.

    treatment:
        "continuous" gives T_j = m0_j(X) + noise_j.
        "binary" gives T_j ~ Bernoulli(e0_j(X)) for each treatment coordinate.
        May also be a per-column list, e.g. ``["continuous", "binary"]``.

    theta:
        True treatment coefficient(s). May be a scalar or a length-q vector.

    seed:
        Random seed.

    rho:
        AR(1) correlation parameter for the covariates.

    confounding_strength:
        Scales how strongly X predicts each treatment. May be a scalar or
        a length-q vector.

    outcome_signal_strength:
        Scales how strongly X predicts Y.

    sigma_t:
        Standard deviation(s) of continuous treatment noise. May be a scalar
        or a length-q vector.

    sigma_y:
        Standard deviation of the outcome noise when model="plm".

    treatment_error_corr:
        AR(1)-style correlation among continuous treatment residuals. Ignored
        when treatment="binary".

    treatment_prevalence:
        Target marginal P(T_j = 1) for binary treatments. May be a scalar or
        a length-q vector.

    outcome_prevalence:
        Approximate marginal P(Y = 1) when model="logistic".

    Returns
    -------
    df:
        DataFrame containing X columns, treatment column(s), and Y.

    oracle:
        Dictionary containing true nuisance functions and oracle residuals.
        Matrix-valued entries use shape (n, q), where q = n_treatments.
    """
    _validate_scalar_args(
        n=n,
        p=p,
        n_treatments=n_treatments,
        rho=rho,
        treatment_error_corr=treatment_error_corr,
        treatment=treatment,
        model=model,
        outcome_prevalence=outcome_prevalence,
    )

    q = n_treatments
    treatment_kinds = _normalize_treatment_kinds(treatment, q)
    params = _build_parameter_vectors(
        q=q,
        treatment_kinds=treatment_kinds,
        theta=theta,
        confounding_strength=confounding_strength,
        sigma_t=sigma_t,
        treatment_prevalence=treatment_prevalence,
    )

    rng = np.random.default_rng(seed)

    X = _generate_covariates(rng, n, p, rho)
    m_signal = _build_treatment_signal(rng, X, params.confounding_strength, q)
    treatment_draw = _generate_treatment(
        rng,
        m_signal,
        treatment_kinds=treatment_kinds,
        sigma_t=params.sigma_t,
        treatment_error_corr=treatment_error_corr,
        treatment_prevalence=params.treatment_prevalence,
        n=n,
        q=q,
    )

    outcome_signal = _build_outcome_signal(X, outcome_signal_strength)
    outcome_draw = _generate_outcome(
        rng,
        T=treatment_draw.T,
        m0=treatment_draw.m0,
        theta=params.theta,
        outcome_signal=outcome_signal,
        model=model,
        sigma_y=sigma_y,
        outcome_prevalence=outcome_prevalence,
        n=n,
    )

    x_cols = [f"X{j}" for j in range(p)]
    t_cols = ["T"] if q == 1 else [f"T{j}" for j in range(q)]

    df = _assemble_dataframe(X, treatment_draw.T, outcome_draw.Y, x_cols, t_cols)
    oracle = _build_oracle(
        model=model,
        treatment=treatment,
        treatment_kinds=treatment_kinds,
        params=params,
        treatment_draw=treatment_draw,
        outcome_draw=outcome_draw,
        X=X,
        x_cols=x_cols,
        t_cols=t_cols,
        q=q,
        n=n,
        p=p,
        rho=rho,
        outcome_signal_strength=outcome_signal_strength,
        sigma_y=sigma_y,
        treatment_error_corr=treatment_error_corr,
        outcome_prevalence=outcome_prevalence,
    )

    return df, oracle
