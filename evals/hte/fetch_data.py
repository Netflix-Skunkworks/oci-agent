"""Fetch the ACIC-2018 / National Study of Learning Mindsets synthetic dataset.

Downloads `synthetic_data.csv` from the grf-labs/grf repository
(experiments/acic18) into `evals/hte/data/` (gitignored). The script is
versioned; the data is not — re-fetch with this script rather than committing
the CSV.

Columns (per experiments/acic18/README.md): schoolid (76 schools), Z (binary
treatment), Y (continuous outcome), and covariates S3, C1, C2, C3, XC, X1..X5.

Usage:
    python evals/hte/fetch_data.py            # fetch if missing
    python evals/hte/fetch_data.py --force    # re-download even if present
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "evals" / "hte" / "data"
DATA_PATH = DATA_DIR / "synthetic_data.csv"
SOURCE_URL = (
    "https://raw.githubusercontent.com/grf-labs/grf/master/"
    "experiments/acic18/synthetic_data.csv"
)


def fetch(force: bool = False) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and not force:
        print(f"kept  {DATA_PATH.relative_to(REPO_ROOT)} (exists; use --force to re-download)")
        return DATA_PATH

    print(f"fetching {SOURCE_URL}")
    with urllib.request.urlopen(SOURCE_URL, timeout=60) as resp:
        DATA_PATH.write_bytes(resp.read())

    # Report shape without a pandas dependency. Use csv.reader (newline="") so
    # embedded quote/CR characters in the source file are counted correctly.
    import csv

    with DATA_PATH.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        n_rows = sum(1 for row in reader if row)  # skip blank interstitial lines
    print(f"wrote {DATA_PATH.relative_to(REPO_ROOT)} ({n_rows} rows x {len(header)} cols)")
    print(f"header: {','.join(header)}")
    return DATA_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args()
    try:
        fetch(force=args.force)
    except Exception as e:  # noqa: BLE001 — surface any network/IO failure clearly
        sys.exit(f"Failed to fetch dataset: {e}")


if __name__ == "__main__":
    main()
