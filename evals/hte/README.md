# HTE capability ablation

Five-arm comparison of ways to estimate the within-school treatment-effect
contrast by student category (`plans/hte.md`). Every unscaffolded arm receives
the *identical* rendered plan (schema, a 5-row head, the reference category,
and the C1 levels); capability increases from prompt-only through full
scaffolding.

| Arm | What the model gets |
|-----|---------------------|
| `prompt_only` | Plan + 5-row sample → JSON reply (no code) |
| `prompt_data` | Plan + a bounded inline sample of the dataset → JSON reply (no code) |
| `code_free` | Plan + data path + Python execution; method is the model's choice |
| `code_dml` | Same, plus double-ML routing instructions |
| `scaffolded` | `oci-agent run` → `notebooks/econml-hte.ipynb` (DRLearner AIPW → school-fixed-effects OLS with cluster-robust SEs) |

Two datasets are selectable via `--dataset`:

- **`mindset`** (default) — the bundled ACIC-2018 "Learning Mindsets" study.
  Its within-school C1 contrast is exactly known analytically (see the module
  docstring in `baseline_vs_scaffolded.py`), but 11 of 14 true contrasts are
  exactly 0 and the rest are only −0.08 — near the noise floor, so a
  "guess ≈ 0" prompt baseline is close to unbeatable and scaffolding doesn't
  show its value.
- **`synthetic`** — `generate_synthetic_hte.py` builds a clustered DGP with a
  strong, exactly-known within-group contrast (±0.5) and confounding via both
  covariates and the group effect, so the arms are actually distinguishable.

## Prerequisites

Export model credentials before running (nothing is hardcoded in the harness):

```bash
export ANTHROPIC_BASE_URL=...   # gateway or https://api.anthropic.com
export ANTHROPIC_API_KEY=...
```

## Run

```bash
# Bundled mindset dataset (default).
python -m evals.hte.baseline_vs_scaffolded

# Synthetic dataset with a strong, known contrast.
python -m evals.hte.generate_synthetic_hte
python -m evals.hte.baseline_vs_scaffolded --dataset synthetic

# Re-run one arm only (cached results for the rest).
python -m evals.hte.baseline_vs_scaffolded --dataset synthetic --arms scaffolded --refresh-scaffolded

# Render the forest + interval-score plots from the run.
python -m evals.hte.plot --dataset synthetic   # plot_synthetic.png, plot_synthetic_forests.png, ...
```

Pass `--help` for `--model`, `--out-dir`, `--arms`, and other flags.

## Results

Forest plot rows are C1 levels vs. the reference category, with black truth
ticks; markers are filled iff their 95% CI covers the truth. On the synthetic
dataset (`plot_synthetic.png`), accuracy and interval score improve
monotonically with capability and the fully scaffolded notebook is best (or
tied) on both RMSE and interval score. On the bundled mindset dataset
(`plot.png`), the near-zero ground truth compresses the gap between arms —
see the module docstring for why that dataset understates scaffolding's
value.
