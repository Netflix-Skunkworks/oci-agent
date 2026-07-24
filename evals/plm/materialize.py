"""Generate random PLM configs and materialize them as CSV datasets.

Configs (VERSIONED) live in ``evals/plm/configs/`` as JSON, one per dataset.
Each file fully parameterizes
``evals.generate_synthetic_plm_data.make_partially_linear_data`` and is the
source of truth for its dataset.

Datasets (NON-VERSIONED; gitignored) are written to ``evals/plm/data/`` as CSV,
one per config, sharing the config's stem (``plm_config_01.json`` ->
``plm_config_01.csv``). Only the observable columns (X, treatment(s), Y) are
written; the oracle nuisance functions are not part of the CSV.

Usage:
    # Write any missing configs, then (re)build every CSV from the configs:
    python -m evals.plm.materialize

    # Resample all configs from scratch, overwriting the JSON files:
    python -m evals.plm.materialize --regen

    # Different count / master seed:
    python -m evals.plm.materialize --n-configs 5 --seed 20260701
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.generate_synthetic_plm_data import (  # noqa: E402  (sys.path tweak above)
    make_partially_linear_data,
)

CONFIGS_DIR = REPO_ROOT / "evals" / "plm" / "configs"
DATA_DIR = REPO_ROOT / "evals" / "plm" / "data"
DEFAULT_N_CONFIGS = 11
DEFAULT_SEED = 2026


def _sample_treatment_spec(rng: np.random.Generator, n_treatments: int):
    """Homogeneous scalar or a per-column mixed list when q > 1."""
    if n_treatments == 1:
        return str(rng.choice(["continuous", "binary"]))

    homogeneous = str(rng.choice(["continuous", "binary"]))
    if rng.uniform() >= 0.2:
        return homogeneous

    other = "binary" if homogeneous == "continuous" else "continuous"
    kinds = [homogeneous] * n_treatments
    flip_idx = rng.choice(n_treatments, size=int(rng.integers(1, n_treatments + 1)), replace=False)
    for j in flip_idx:
        kinds[j] = other
    return kinds


def sample_config(rng: np.random.Generator) -> dict:
    """Draw one random, valid make_partially_linear_data kwargs dict.

    Every keyword is set explicitly so the JSON file alone fully determines the
    dataset. ``theta`` is drawn per treatment; the prevalence knobs are always
    populated even though only one applies to a given (model, treatment) pair.
    Mixed treatment kinds (e.g. ``["continuous", "binary"]``) are sampled when
    ``n_treatments > 1``.
    """
    model = str(rng.choice(["plm", "logistic"]))
    n_treatments = int(rng.integers(1, 4))  # 1..3
    treatment = _sample_treatment_spec(rng, n_treatments)

    return {
        "n": int(rng.integers(2_000, 8_001)),
        "p": int(rng.integers(5, 16)),
        "n_treatments": n_treatments,
        "model": model,
        "treatment": treatment,
        "theta": [round(float(x), 3) for x in rng.uniform(-1.5, 2.0, size=n_treatments)],
        "seed": int(rng.integers(0, 1_000_000)),
        "rho": round(float(rng.uniform(0.0, 0.7)), 3),
        "confounding_strength": round(float(rng.uniform(0.5, 2.0)), 3),
        "outcome_signal_strength": round(float(rng.uniform(0.5, 2.5)), 3),
        "sigma_t": round(float(rng.uniform(0.5, 2.0)), 3),
        "sigma_y": round(float(rng.uniform(0.5, 2.0)), 3),
        "treatment_error_corr": round(float(rng.uniform(0.0, 0.5)), 3),
        "treatment_prevalence": round(float(rng.uniform(0.25, 0.75)), 3),
        "outcome_prevalence": round(float(rng.uniform(0.25, 0.75)), 3),
    }


def write_configs(n_configs: int, seed: int, regen: bool) -> list[Path]:
    """Sample n_configs configs from `seed` and write the JSON files.

    All configs are sampled from a single RNG stream so the set is reproducible
    from the master seed. Existing files are left untouched unless `regen` is
    set, so hand-edits to a config survive a plain re-run.
    """
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    paths: list[Path] = []
    for i in range(1, n_configs + 1):
        config = sample_config(rng)  # draw every iteration to keep the stream stable
        path = CONFIGS_DIR / f"plm_config_{i:02d}.json"

        if regen or not path.exists():
            path.write_text(json.dumps(config, indent=2) + "\n")
            print(f"wrote config  {path.relative_to(REPO_ROOT)}")
        else:
            print(f"kept  config  {path.relative_to(REPO_ROOT)} (exists)")

        paths.append(path)

    return paths


def materialize(config_path: Path) -> None:
    """Build the CSV for one config, reading the on-disk JSON as source of truth."""
    config = json.loads(config_path.read_text())
    df, _oracle = make_partially_linear_data(**config)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / f"{config_path.stem}.csv"
    df.to_csv(out_path, index=False)
    print(
        f"wrote data    {out_path.relative_to(REPO_ROOT)} "
        f"({df.shape[0]} rows x {df.shape[1]} cols, "
        f"model={config['model']}, treatment={config['treatment']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-configs", type=int, default=DEFAULT_N_CONFIGS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--regen",
        action="store_true",
        help="Resample and overwrite the config JSON files.",
    )
    args = parser.parse_args()

    config_paths = write_configs(args.n_configs, args.seed, args.regen)
    for config_path in config_paths:
        materialize(config_path)


if __name__ == "__main__":
    main()
