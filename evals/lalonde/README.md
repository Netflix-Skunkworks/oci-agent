# LaLonde replication eval (disguised)

Can the OCI agent recover a published experimental treatment effect from
observational data, without being able to recognize the dataset and recall the
answer?

## Setup

LaLonde (1986) / Dehejia–Wahba (1999, 2002). The NSW job-training experiment
measured a treatment effect on 1978 earnings of **$1,794** (difference in
means). Replacing the experimental controls with a non-experimental comparison
group (PSID or CPS) gives an observational dataset on which a naive estimate is
badly biased, because the treated and comparison groups barely overlap. The
eval hands the agent that observational dataset and measures how close it gets
to the experimental $1,794, which it is never shown.

| | naive difference in means | experimental benchmark (hidden) |
|---|---:|---:|
| PSID comparison | −$15,205 | $1,794 |
| CPS comparison | −$8,498 | $1,794 |

## What each arm sees

A capability ladder, in increasing order:

- **Prompt-only** — the plan plus the first 5 rows (treated units); no code. A guess.
- **Prompt+data** — the plan plus a read-only file tool (`read_rows` / `data_info`)
  over the full CSV; no code. The model can read the data but cannot run a method.
- **Prompt + Method** — the model writes a Python script using the installed
  causal packages (any method it chooses); we execute it.
- **Prompt + Method + Library** — same, but instructed to use econML/causalML DML/AIPW.
- **Scaffolded** — the corp agent runs one DML/AIPW notebook. The Actor writes the
  spec from the plan alone (no tools, never sees the data); the notebook *code*
  reads the full dataset and computes the estimate; the Critic reads only the
  numeric report.
- **Scaffolded + critic** — one Critic → Actor revise → re-run on top, then reported
  over the runs the Critic passed (the ATT marked fully satisfactory or
  satisfactory with caveats — caveats don't block).

No arm has web or search tools.

## Estimand

We score the **ATT** (effect on the treated). The experimental $1,794 is an ATT
— equivalently the ATE within the randomized NSW sample, where they coincide. An
observational ATE would target the combined NSW-plus-comparison population
(mostly the general public), which the experiment never measured, so it has no
benchmark. ATT is therefore the only estimand with a valid anchor here. (The
Critic's usual overlap remedy is to switch the spec to the overlap-trimmed ATO;
`run.py` forces ATT back through the loop so Scaffolded + critic stays comparable.)

## Disguising the data

$1,794 is in the training data of any LLM, so the agent could recite it rather
than estimate it. `disguise.py` blocks recognition while preserving the estimand:

- Columns are anonymized to `z`, `y`, `x_1..x_m`.
- The outcome is affine-rescaled per replicate by a factor `a` (recorded so
  estimates divide back to dollars).
- Covariates are standardized, randomly rotated (an orthogonal rotation preserves
  their span → estimand unchanged for flexible learners), and padded with a
  random number of pure-noise columns.
- Rows are bootstrap-resampled at full size for cross-replicate variability. The
  model never sees the sample size, so no subsampling is needed to hide n.

### Disguise validation

$1,794 is a generic effect magnitude, so a guess lands near it whether or not the
model recognizes the data — a plain memorization probe can't separate recall from
a lucky guess. The **injected-shift test** (`shift_probe.py`) settles it: inject a
known shift of ±2× the effect into the treated outcomes, so the true ATT spans
−$1,794 to +$5,383, decoupling it from the memorized value. A model that recalls
stays pinned at $1,794 regardless of the shift; a model reading the data follows
it. (Not a "delta test" in the statistical sense — it just adds a known constant.)

Over 200 probes (20 per source × shift level):

| metric | value | recall would give | reading-data would give |
|---|---:|---:|---:|
| slope(estimate, true effect) | +0.43 (PSID +0.19, CPS +0.67) | 0 | 1 |
| estimates pinned at $1,794 when true ≠ $1,794 | 5% | high | low |

At zero shift (the real LaLonde) the model returns a biased negative gap (median
≈ −$7k on PSID, −$4k on CPS), not $1,794. Figure: `lalonde_shift_leak.png`.

Giving the model the full dataset via a read-only tool instead of a 20-row sample
(`shift_probe.py --arm prompt_data`) raises the tracking slope to +0.85 (PSID) /
+0.78 (CPS), up from +0.19 / +0.67 — with the data in hand it follows the injected
shift rather than guessing, while staying off the $1,794 line, so the disguise holds
under more data too. Figure: `lalonde_shift_leak_prompt_data.png`.

## Results

20 disguised replicates per control source (`claude-sonnet-4-6`). Cells are the
**median absolute % error** of the ATT vs the $1,794 target (median, not mean —
the code arms are heavy-tailed); `n` is successful runs — below 20 where the
`Prompt + Method + Library` scripts throw econML errors or the `Prompt+data` tool
loop hits gateway timeouts.

| arm | PSID | CPS |
|---|---|---|
| Prompt-only | 73% (n=20, 1\*) | 55% (n=20, 1\*) |
| Prompt+data | 69% (n=14, 2\*) | 140% (n=12, 4\*) |
| Prompt + Method | 182% (n=20, 9\*) | 228% (n=20, 11\*) |
| Prompt + Method + Library | 115% (n=9, 2\*) | 57% (n=12, 3\*) |
| **Scaffolded** | **52% (n=20)** | **19% (n=20)** |
| Scaffolded + critic | 12% (n=3) | 31% (n=18) |

\* runs off by more than 200% of the $1,794 target (more than 2× the true effect).

Reading:

- **Scaffolded is the most accurate always-on arm, and the only one with no >200%
  misses** — 52% (PSID) / 19% (CPS), 0 of 20 on either source. On CPS it is ~3×
  better than any unscaffolded arm; on PSID it edges the by-hand arms (52% vs
  69–73%) and clears the code arms by a wide margin. The value is the structured
  DML/AIPW pipeline with the correct estimand setup, not the model's own analysis.
- **Writing one-shot causal code backfires.** The Method arms are the worst and
  least stable: `Prompt + Method` lands at 182% / 228% with 9–11 of 20 off by >200%;
  `Prompt + Method + Library` is 115% / 57% and fragile even to run (only 9–12 of 20
  return an estimate, the rest throw econML API errors). The scripts are not naive —
  `Prompt + Method` hand-rolls a correct AIPW-ATT and `Prompt + Method + Library`
  uses `LinearDML` / DR-learner over the treated — but their propensity and outcome
  models extrapolate under the poor overlap (185 treated vs thousands of dissimilar
  controls). The same arms are accurate on well-overlapped synthetic data
  (`baseline_vs_scaffolded`, ACIC 2016), so the failure is the data, not the harness.
- **Reading the data by hand is an uninformed guess.** `Prompt-only` (55–73%) and
  `Prompt+data` (69–140%) use no causal method, so they return roughly the
  naive/biased picture; handing over the full data does not beat the 5-row prompt.
  They look close only because ~$1,794 is a generic job-training magnitude — the
  injected-shift test confirms these guesses do not track the true effect.
- **The critic works as a filter — the runs it keeps are more accurate than the
  runs it drops.** Within the revised runs, passed vs rejected is **12% vs 65%** on
  PSID and **31% vs 44%** on CPS. On PSID, where most runs are unreliable, it
  correctly rejects 17 of 20 and keeps a reliable few (12%); on CPS, where most runs
  are fine, it passes 18 of 20 — permissive because there is little to reject.
  Selection is the point, and it separates good from bad on both sources.
  Two caveats: precision isn't perfect — one of the 3 PSID passes is still 161% off,
  since the Critic judges the numeric report, not the truth — and the *revise* step
  it drives does not help accuracy (the all-runs median rises iter 1→2, PSID
  52%→63%, CPS 19%→31%), so the gain is in the filtering, not the re-running.

Figure: `lalonde_ablation.png` (min & max per arm trimmed; y capped at 400%;
code-arm outliers extend far higher).

## Layout

```
disguise.py       anonymize + rescale + rotate/noise + full-size bootstrap
emit.py           write disguised replicates in ACIC format (x.csv + zymu) + manifest
run.py            arms: prompt_only, prompt_data, oci_free, oci_directed, scaffolded
shift_probe.py    injected-shift leak test (--arm prompt | prompt_data)
ablation_plot.py  capability-ladder table + box plot (1x2, or --stacked 2x1)
shift_plot.py     injected-shift figure (title/labels adapt to the arm)
combo_plot.py     combined KDD figure: shift (row 1) + ablation PSID|CPS (row 2)
results/          committed eval outputs backing every figure (see Reproducing below)
data/             bundled public data (nsw_dw, psid_controls, cps_controls)
```

Figures are sized for KDD / ACM sigconf (double-column span ≈ 7.0in, 300 dpi):
`lalonde_ablation.png` (1x2) and `lalonde_ablation_stacked.png` (2x1); the two
`lalonde_shift_leak*.png` (prompt-only and prompt+data); and `lalonde_combo.png`
(prompt+data shift over the ablation panels).

Emitting in ACIC format lets the agent run these unchanged; the only change
outside this directory is a `DATA_ROOT` parameter in `notebooks/econml.ipynb` so
`get_dataset()` can read a non-ACIC data root.

### Reproducing the figures

`results/` holds the eval outputs the committed figures are built from, so the
plots regenerate from the repo without re-running any eval:

```
results/ablation.jsonl        the 20-rep ablation (all arms, both sources)
results/shift_prompt.jsonl     prompt-only injected-shift probe (200 rows)
results/shift_prompt_data.jsonl  prompt+data injected-shift probe (187 rows)
```

Each plot reads a fresh run (`output_ablation*/`, `output/shift_probe*.jsonl`) if
present, else these snapshots. To refresh them after a re-run:
`cat output_ablation*/results.jsonl > results/ablation.jsonl` and copy the shift
jsonls from `output/` into `results/`.

## Run

```bash
python -m evals.lalonde.emit --n-reps 10 --sources psid,cps

# Gateway from the environment; nothing internal is hardcoded.
ANTHROPIC_BASE_URL=<gateway> ANTHROPIC_API_KEY=<key> \
  python -m evals.lalonde.run --arms prompt_only,prompt_data,oci_free,oci_directed,scaffolded --iterations 2

python -m evals.lalonde.shift_probe --reps 20                    # prompt-only disguise check
python -m evals.lalonde.shift_probe --reps 20 --arm prompt_data  # full-data variant

# Figures (use output_*/ if present, else the committed results/ snapshot):
python -m evals.lalonde.ablation_plot            # 1x2 (PSID | CPS)
python -m evals.lalonde.ablation_plot --stacked  # 2x1 (PSID over CPS)
python -m evals.lalonde.shift_plot                                              # prompt-only
python -m evals.lalonde.shift_plot --results results/shift_prompt_data.jsonl \
    --out lalonde_shift_leak_prompt_data.png                                    # prompt+data
python -m evals.lalonde.combo_plot               # shift (prompt+data) + ablation
```

## Scoring

Score the ATT (see Estimand). Each estimate is divided by the replicate's rescale
factor to return to dollars and compared to $1,794 as a percentage error.

## Data

LaLonde, "Evaluating the Econometric Evaluations of Training Programs with
Experimental Data" (AER 1986); Dehejia & Wahba (JASA 1999; RESTAT 2002).
NSW / PSID / CPS files from Dehejia's public data.
