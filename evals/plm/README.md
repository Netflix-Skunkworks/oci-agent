# PLM capability ablation

Five-arm comparison of ways to estimate partially-linear-model θ on
synthetic datasets. Every unscaffolded arm receives the *identical* rendered
plan (`plans/plm.md`, populated per config with schema, row count, and a
5-row head); capability increases from prompt-only through full scaffolding.

| Arm | What the model gets |
|-----|---------------------|
| `prompt_only` | Plan + 5-row sample → JSON reply (no code) |
| `prompt_data` | Plan + a bounded inline sample of the dataset → JSON reply (no code) |
| `code_free` | Plan + data path + Python execution; method is the model's choice |
| `code_dml` | Same, plus double-ML routing instructions (PLR / LPLR) |
| `scaffolded` | `oci-agent run` → `notebooks/plm.ipynb` |

Ground truth is θ in each config JSON (`evals/plm/configs/`). Outputs land in
`output/plm_baseline_vs_scaffolded/<config>/` as per-arm `result.json` and a
combined `contrast.json`; the plots are written by `python -m evals.plm.plot`.

## Prerequisites

Export model credentials before running (nothing is hardcoded in the harness):

```bash
export ANTHROPIC_BASE_URL=...   # gateway or https://api.anthropic.com
export ANTHROPIC_API_KEY=...
```

If your environment presets `OPENAI_BASE_URL` (an OpenAI-compatible proxy),
unset it for these runs so calls route to Anthropic — e.g. `env -u
OPENAI_BASE_URL python -m ...`.

## Run

```bash
# Materialize CSVs from committed configs (gitignored under evals/plm/data/).
python -m evals.plm.materialize

# Full replication: all 11 configs × five arms, no cache (~1–2 h).
python -m evals.plm.baseline_vs_scaffolded --fresh

# Re-run one arm only (cached results for the rest).
python -m evals.plm.baseline_vs_scaffolded --arms all --refresh-arms prompt_data

# Render the forest + interval-score plots from the run.
python -m evals.plm.plot            # plot.png, plot_forests.png, plot_scatter.png
```

Pass `--help` for `--model`, `--out-dir`, `--arms`, and other flags.

### Optional shell wrapper

`evals/plm/run_replication.sh` is a convenience script (not used elsewhere in
the repo) that checks env vars, runs `materialize` + `--fresh`, renders the
plots, and tees a timestamped log under `output/plm_replication/`:

```bash
export ANTHROPIC_BASE_URL=...
export ANTHROPIC_API_KEY=...
bash evals/plm/run_replication.sh
```

The canonical entry point is still `python -m evals.plm.baseline_vs_scaffolded`.

## Headline (11 configs, 20 θ coordinates, claude-sonnet-4-6)

| Arm | N (θ coords) | mean \|bias\| | RMSE | coverage @ 95% |
|-----|-------------:|--------------:|-----:|---------------:|
| Prompt only | 20 | 0.818 | 1.084 | 1/20 |
| Prompt + data | 20 | 0.636 | 0.789 | 3/20 |
| Prompt + code | 18 | 0.122 | 0.222 | 10/18 |
| Prompt + code + DML | 14 | 0.391 | 0.658 | 6/14 |
| **Scaffolded** | 20 | **0.040** | **0.058** | **18/20** |

Two `code_dml` scripts and a couple of `code_free` scripts fail to compute
(hand-rolled DML edge cases / library import clashes), which thins those arms'
N; failures are shown as ✗ markers in the forest panel and excluded from the
arm's metrics. Aggregate lines are also in
`output/plm_baseline_vs_scaffolded/summary.json`.

The per-config breakdown is in `evals/plm/plot.png` (regenerable from
`output/plm_baseline_vs_scaffolded/plm_config_*/contrast.json`).
