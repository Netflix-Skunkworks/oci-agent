"""Pure-prompting baseline vs. notebook scaffolding for the within-school C1 contrast.

The within-school contrast is the only cleanly identified piece of the ACIC-2018
mindset heterogeneity. Within a school the random treatment effect gamma_j and the
school-level covariates X1/X2 are constant, so the CATE *difference* between student
categories C1 depends only on the C1 term of Athey-Wager Eq. (2)
(tau = ... - 0.08*1{C1 in {1,13,14}}). Hence the within-school contrast of C1=c vs a
reference r is exactly

    -0.08 * (1{c in {1,13,14}} - 1{r in {1,13,14}}),

a fully known, gamma-free ground truth. `plans/hte.md` states this estimand without
mentioning any notebook/estimator, so nothing leaks the scaffolding into the prompt.

  Path A - scaffolded:  `oci-agent run` executes notebooks/econml-hte.ipynb (DRLearner
                        AIPW -> school-fixed-effects OLS with cluster-robust SEs).
  Path B - baseline:    one Anthropic call with the rendered plan (schema, a 5-row
                        sample, the dataset path, the reference, and the C1 levels).

Forest plot: rows = C1 levels (vs reference), black truth ticks, scaffolded (green ●)
and prompt-only (red ■) markers filled iff their 95% CI covers the truth. Because the
truth is exactly known here, coverage is meaningful. Reported per path: signed bias,
RMSE, Pearson correlation with truth, coverage, and mean CI width.

Usage:
    python -m evals.hte.baseline_vs_scaffolded
    python -m evals.hte.baseline_vs_scaffolded --model claude-sonnet-5
    python -m evals.hte.baseline_vs_scaffolded --baseline-only --refresh-scaffolded
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.hte.fetch_data import DATA_PATH as MINDSET_DATA_PATH, fetch  # noqa: E402
from evals.hte.generate_synthetic_hte import (  # noqa: E402
    CONFIG_PATH as SYNTHETIC_CONFIG_PATH,
    DATA_PATH as SYNTHETIC_DATA_PATH,
    ensure as ensure_synthetic,
    true_contrast_from_config,
)

PLAN_PATH = REPO_ROOT / "plans" / "hte.md"
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "hte_baseline_vs_scaffolded"
SYNTHETIC_OUT_DIR = REPO_ROOT / "output" / "hte_synthetic_baseline_vs_scaffolded"
# Matches the ACIC/ATT and PLM base evals. A non-reasoning Sonnet: the reasoning
# models spend the whole completion budget on thinking tokens and return no
# content on long prompts.
DEFAULT_MODEL = "claude-sonnet-4-6"

TREATMENT = "Z"
OUTCOME = "Y"
CONTRAST_COVARIATE = "C1"
SCHOOL_COLUMN = "schoolid"
COVARIATES = ["S3", "C1", "C2", "C3", "XC", "X1", "X2", "X3", "X4", "X5"]

# Athey-Wager Eq. (2): C1 in this set lowers the treatment effect by 0.08.
EFFECT_GROUP = {1, 13, 14}
C1_EFFECT = -0.08


def true_contrast(level, reference) -> float:
    """Exact within-school CATE contrast of C1=level vs C1=reference (Eq. 2)."""
    return C1_EFFECT * (int(level in EFFECT_GROUP) - int(reference in EFFECT_GROUP))


# ── The five ablation arms (shared design with the ATT and PLM evals) ────────
# (key, legend label, kind): prompt | code | scaffolded
ARMS: list[tuple[str, str, str]] = [
    ("prompt_only", "Prompt only",         "prompt"),
    ("prompt_data", "Prompt + data",       "prompt"),
    ("code_free",   "Prompt + code",       "code"),
    ("code_dml",    "Prompt + code + DML", "code"),
    ("scaffolded",  "Scaffolded",          "scaffolded"),
]
ARM_LABELS = {k: lbl for k, lbl, _ in ARMS}
ARM_KEYS = [k for k, _, _ in ARMS]
ARM_STYLE = {
    "prompt_only": ("tab:red", "s"),
    "prompt_data": ("tab:orange", "D"),
    "code_free": ("tab:purple", "^"),
    "code_dml": ("tab:blue", "v"),
    "scaffolded": ("tab:green", "o"),
}
# prompt_data pastes rows inline, so it gets a random subsample of this size.
_PROMPT_DATA_SAMPLE_N = 400


def build_spec(data_path: Path, n_jobs: int) -> dict:
    return {
        "analysis_notebook": "notebooks/econml-hte.ipynb",
        "data_path": str(Path(data_path).relative_to(REPO_ROOT)),
        "treatment": TREATMENT,
        "outcome": OUTCOME,
        "covariates": COVARIATES,
        "contrast_covariate": CONTRAST_COVARIATE,
        "group_column": SCHOOL_COLUMN,
        "seed": 1024,
        "n_jobs": n_jobs,
    }


# ── Path A — scaffolded (oci-agent run → econml-hte notebook) ──────────────────

def run_scaffolded(out_dir: Path, refresh: bool, n_jobs: int, data_path: Path) -> dict:
    """Execute the notebook and return its within-school contrasts + reference level.

    `oci-agent run` writes to an auto-incrementing iter_NN dir, so we read the newest
    iter_*/results.json; on refresh we clear stale iters first.
    """
    import shutil
    import yaml

    out_dir.mkdir(parents=True, exist_ok=True)
    if refresh:
        for d in out_dir.glob("iter_*"):
            shutil.rmtree(d, ignore_errors=True)

    existing = sorted(out_dir.glob("iter_*/results.json"))
    if refresh or not existing:
        spec_path = out_dir / "spec.yaml"
        spec_path.write_text(yaml.safe_dump(build_spec(data_path, n_jobs), sort_keys=False))
        env = dict(os.environ)  # ensure the venv resolves for the bare-`python` kernel
        env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, "-m", "oci_agent.agent", "run", str(spec_path),
             "--output-dir", str(out_dir), "--skip-actor"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env,
        )
        (out_dir / "run.log").write_text(proc.stdout + "\n---stderr---\n" + proc.stderr)
        existing = sorted(out_dir.glob("iter_*/results.json"))
        if proc.returncode != 0 or not existing:
            return {"error": f"oci-agent run failed (exit {proc.returncode})"}
        elapsed = time.time() - t0
    else:
        elapsed = 0.0

    r = json.loads(existing[-1].read_text())  # newest iter_NN
    return {"contrasts": r.get("contrasts") or [],
            "reference_level": r.get("reference_level"), "runtime_s": elapsed}


# ── Plan rendering ─────────────────────────────────────────────────────────────

def render_plan(template: str, levels: list, reference, df, data_path: Path,
                dataset_name: str) -> str:
    seg_block = "\n".join(f"  - C1 = {v}" for v in levels)
    head_csv = df.head(5).to_csv(index=False).rstrip()
    return (
        template
        .replace("{{DATASET}}", dataset_name)
        .replace("{{DATA_PATH}}", str(Path(data_path).relative_to(REPO_ROOT)))
        .replace("{{N_ROWS}}", str(len(df)))
        .replace("{{COVARIATES}}", ", ".join(COVARIATES))
        .replace("{{REFERENCE}}", str(reference))
        .replace("{{SEGMENTS}}", seg_block)
        .replace("{{HEAD_CSV}}", head_csv)
    )


# ── Path B — single-shot code-executing baseline ──────────────────────────────

_JSON_FENCE_RE = re.compile(r"```json\s*")


def parse_json_fence(text: str) -> dict | None:
    start = _JSON_FENCE_RE.search(text)
    end = text.rfind("```")
    if not start or end <= start.end():
        return None
    try:
        return json.loads(text[start.end():end])
    except Exception:
        return None


def _as_floats(value, n: int) -> list[float] | None:
    if not isinstance(value, list) or len(value) != n:
        return None
    try:
        out = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(v) for v in out) else None


_PY_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_BASELINE_TIMEOUT_S = 900

# ---- Prompt fragments appended to the rendered plan, one per unscaffolded arm.
# The plan already states the estimand, schema, a 5-row sample, the C1 levels,
# and asks for a fenced JSON block (contrast_estimates / ci_lower / ci_upper).
# {n} is the number of contrast levels expected.

# Arm "prompt_data": paste a random subsample inline; still no code.
_DATA_INSTRUCTION = """

---

Below is a random sample of {n_sample} rows from the dataset (columns exactly as in
the 5-row sample above; the full dataset is larger). Use ALL of the rows below to
estimate the within-group contrasts for the full population — you have no code
execution here, so reason over the data directly and reply with exactly the fenced
JSON block specified above (contrast_estimates, ci_lower, ci_upper as arrays of {n}
floats), no other text.

```csv
{csv}
```"""

# Shared preamble for the two code arms.
_CODE_PREAMBLE = """

---

You have a Python environment with numpy, pandas, scikit-learn, xgboost, econml, and
statsmodels installed, and the dataset file named above is present at that path
(relative to the repository root). Do NOT answer from inspection. Write ONE
self-contained Python script that loads the FULL dataset and prints EXACTLY one JSON
object as the FINAL line of stdout — keys `contrast_estimates`, `ci_lower`,
`ci_upper`, each a list of {n} floats ordered to match the categories listed above —
and nothing after it.

The script must finish in under ~3 minutes: obtain the confidence intervals
*analytically* from your estimator (e.g. the model's own inference / summary, or
heteroskedasticity- or cluster-robust standard errors). Do NOT use bootstrap or any
other resampling loop for the intervals, and do not refit inside a per-row or
per-group Python loop."""

# Arm "code_free": no method guidance — see what estimator the model reaches for.
_METHOD_FREE = """
Use whatever estimation method you judge most appropriate; the choice is yours.

Reply with only one ```python code block and no other prose."""

# Arm "code_dml": require double machine learning.
_METHOD_DML = """
Estimate the within-group contrasts using double machine learning (the `econml`
package; e.g. econml.dml.LinearDML). Use a classification/logistic model for any
binary nuisance.

Reply with only one ```python code block and no other prose."""


def _extract_python(text: str) -> str | None:
    """Return the substantive ```python block from a model reply, if any."""
    blocks = _PY_FENCE_RE.findall(text)
    return max(blocks, key=len).strip() if blocks else None


def _run_script(code: str, out_dir: Path, tag: str = ""):
    """Execute a model-written script in the repo venv with a wall-clock timeout.
    Returns the CompletedProcess, or None on timeout. Artifacts saved for audit."""
    script_path = out_dir / f"script{tag}.py"
    script_path.write_text(code)
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=REPO_ROOT, capture_output=True, text=True,
            timeout=_BASELINE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return None
    (out_dir / f"stdout{tag}.txt").write_text(proc.stdout)
    (out_dir / f"stderr{tag}.txt").write_text(proc.stderr)
    return proc


def _parse_stdout_json(text: str) -> dict | None:
    """Extract a JSON object from script stdout (last JSON line, else last {...})."""
    text = text.strip()
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def _build_arm_prompt(mode: str, plan_text: str, n_rows: int, sample_csv: str) -> str:
    if mode == "prompt_only":
        return plan_text
    if mode == "prompt_data":
        n_sample = sample_csv.count("\n")  # data rows (total lines minus header)
        return plan_text + _DATA_INSTRUCTION.format(csv=sample_csv, n=n_rows, n_sample=n_sample)
    if mode == "code_free":
        return plan_text + _CODE_PREAMBLE.format(n=n_rows) + _METHOD_FREE
    if mode == "code_dml":
        return plan_text + _CODE_PREAMBLE.format(n=n_rows) + _METHOD_DML
    raise ValueError(f"unknown arm mode: {mode}")


def run_arm(mode: str, plan_text: str, n_rows: int, sample_csv: str, out_dir: Path,
            model: str) -> dict:
    """Run one unscaffolded arm (prompt_only / prompt_data / code_free / code_dml).
    Prompt arms parse the contrast arrays from the model's fenced JSON reply; code
    arms execute a model-written script and parse its printed JSON. One retry on
    failure; prompt/response/script artifacts saved for audit.

    Two transports are supported so the model call works both with a direct
    Anthropic key and behind an OpenAI-compatible gateway/proxy (some proxies
    only expose /v1/chat/completions, not the Anthropic Messages API).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    uses_code = mode in ("code_free", "code_dml")
    prompt = _build_arm_prompt(mode, plan_text, n_rows, sample_csv)
    (out_dir / "prompt.txt").write_text(prompt)

    messages = [{"role": "user", "content": prompt}]
    openai_base = os.environ.get("OPENAI_BASE_URL")

    if openai_base:
        import json as _json
        import urllib.request

        url = openai_base.rstrip("/") + "/chat/completions"
        api_key = os.environ.get("OPENAI_API_KEY") or "sk-dummy"

        def one_call() -> str:
            body = _json.dumps(
                {"model": model, "max_tokens": 4096, "messages": messages}
            ).encode()
            req = urllib.request.Request(
                url,
                data=body,
                headers={"content-type": "application/json",
                         "authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = _json.loads(resp.read())
            # Reasoning models can burn the whole completion budget on thinking
            # tokens (finish_reason="length") and return a message with no
            # `content`; treat that as an empty reply so the arm fails to parse
            # gracefully instead of crashing.
            return (data["choices"][0].get("message", {}).get("content") or "")
    else:
        import anthropic

        # ANTHROPIC_BASE_URL may point at a gateway that handles auth; the SDK
        # still requires a non-empty key value to send a request.
        client = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY") or "unused-gateway-handles-auth"
        )

        def one_call() -> str:
            resp = client.messages.create(model=model, max_tokens=4096, messages=messages)
            return next((b.text for b in resp.content if b.type == "text"), "")

    def to_arrays(p):
        if not p:
            return None
        est = _as_floats(p.get("contrast_estimates"), n_rows)
        lo = _as_floats(p.get("ci_lower"), n_rows)
        hi = _as_floats(p.get("ci_upper"), n_rows)
        return None if est is None or lo is None or hi is None else (est, lo, hi)

    def attempt(raw: str, tag: str):
        """Extract the script, run it, parse its printed JSON. -> (arrays|None, err)."""
        code = _extract_python(raw)
        if not code:
            return None, "no python code block found in the reply"
        proc = _run_script(code, out_dir, tag)
        if proc is None:
            return None, f"script timed out after {_BASELINE_TIMEOUT_S}s"
        if proc.returncode != 0:
            return None, f"script exited {proc.returncode}; stderr tail:\n{proc.stderr[-1500:]}"
        arrays = to_arrays(_parse_stdout_json(proc.stdout))
        if arrays is None:
            return None, ("script ran but did not print a JSON object with "
                          f"contrast_estimates/ci_lower/ci_upper as {n_rows}-length arrays")
        return arrays, ""

    t0 = time.time()
    raw = one_call()
    (out_dir / "response.txt").write_text(raw)

    if uses_code:
        arrays, err = attempt(raw, tag="")
        if arrays is None:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content":
                             f"Your script failed: {err}\n\nFix it and reply with ONLY one "
                             "```python code block. The script must print, as the final line of "
                             f"stdout, a JSON object with keys contrast_estimates, ci_lower, "
                             f"ci_upper — each a list of {n_rows} floats."})
            raw = one_call()
            (out_dir / "retry_response.txt").write_text(raw)
            arrays, err = attempt(raw, tag="_retry")
    else:
        err = "unparseable reply"
        arrays = to_arrays(parse_json_fence(raw))
        if arrays is None:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content":
                             "Your last reply could not be parsed. Reply with ONLY the fenced "
                             f"JSON block: contrast_estimates, ci_lower, ci_upper as parallel "
                             f"arrays of length {n_rows}, no prose."})
            raw = one_call()
            (out_dir / "retry_response.txt").write_text(raw)
            arrays = to_arrays(parse_json_fence(raw))

    elapsed = time.time() - t0
    if arrays is None:
        return {"error": f"{mode} failed: {err}", "runtime_s": elapsed}
    est, lo, hi = arrays
    return {"contrast_estimates": est, "ci_lower": lo, "ci_upper": hi, "runtime_s": elapsed}


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="Model for the unscaffolded arms.")
    p.add_argument("--dataset", choices=["mindset", "synthetic"], default="mindset",
                   help="mindset = bundled ACIC-2018 study (default); synthetic = "
                        "generated dataset with a strong known within-group contrast "
                        "(evals/hte/generate_synthetic_hte.py).")
    p.add_argument("--arms", default="all",
                   help=f"Comma-separated subset of arms ({', '.join(ARM_KEYS)}), or 'all'.")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Defaults to a per-dataset directory under output/.")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=1024,
                   help="Seeds the prompt_data subsample.")
    p.add_argument("--refresh-scaffolded", action="store_true")
    args = p.parse_args()
    args.arms = ARM_KEYS if args.arms == "all" else [a.strip() for a in args.arms.split(",")]
    bad = [a for a in args.arms if a not in ARM_KEYS]
    if bad:
        p.error(f"unknown arm(s): {bad}; choose from {ARM_KEYS}")
    return args


def main() -> None:
    args = parse_args()
    import pandas as pd

    # Resolve the dataset: mindset (bundled ACIC-2018) or the generated synthetic
    # dataset with a strong, exactly-known within-group contrast.
    if args.dataset == "synthetic":
        data_path, config_path = ensure_synthetic()
        config = json.loads(Path(config_path).read_text())
        dataset_name = "synthetic HTE study (generated)"
        forced_reference: int | None = int(config["reference_level"])

        def truth_of(level: int, reference: int) -> float:
            return true_contrast_from_config(config, level, reference)

        default_out = SYNTHETIC_OUT_DIR
    else:
        fetch()  # ensure the bundled dataset is present
        data_path = MINDSET_DATA_PATH
        dataset_name = "ACIC-2018 mindset study"
        forced_reference = None

        def truth_of(level: int, reference: int) -> float:
            return true_contrast(level, reference)

        default_out = DEFAULT_OUT_DIR

    out_dir = args.out_dir or default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)

    # Reference and contrast levels are fixed by the data (reference = the modal
    # C1, or the config reference for synthetic), so every arm targets the same
    # estimand set.
    reference = (forced_reference if forced_reference is not None
                 else int(df[CONTRAST_COVARIATE].mode().iloc[0]))
    levels = sorted(int(v) for v in df[CONTRAST_COVARIATE].unique() if int(v) != reference)
    n_levels = len(levels)
    truths = [truth_of(v, reference) for v in levels]

    plan_text = render_plan(PLAN_PATH.read_text(), levels, reference, df,
                            data_path, dataset_name)
    (out_dir / "plan.md").write_text(plan_text)
    sample_csv = df.sample(n=min(_PROMPT_DATA_SAMPLE_N, len(df)),
                           random_state=args.seed).to_csv(index=False).rstrip()

    print(f"HTE within-group C1 contrast vs C1={reference} ({n_levels} levels)", flush=True)
    arms: dict[str, dict] = {}
    for key, label, kind in ARMS:
        if key not in args.arms:
            continue
        print(f"  {label} ...", flush=True)
        if kind == "scaffolded":
            sc = run_scaffolded(out_dir / "scaffolded", args.refresh_scaffolded,
                                args.n_jobs, data_path)
            if sc.get("error"):
                rec = {"error": sc["error"], "runtime_s": sc.get("runtime_s", 0)}
            else:
                by_val = {c["value"]: c for c in sc.get("contrasts", [])}
                rec = {
                    "contrast_estimates": [by_val.get(v, {}).get("estimate") for v in levels],
                    "ci_lower": [by_val.get(v, {}).get("ci_lower") for v in levels],
                    "ci_upper": [by_val.get(v, {}).get("ci_upper") for v in levels],
                    "runtime_s": sc.get("runtime_s", 0),
                }
        else:
            rec = run_arm(key, plan_text, n_levels, sample_csv, out_dir / key, args.model)
        arms[key] = rec
        print(f"    -> {rec.get('error') or 'ok'}  ({rec.get('runtime_s', 0):.0f}s)", flush=True)

    contrast = {"model": args.model, "dataset": args.dataset,
                "reference_level": reference, "levels": levels,
                "truths": truths, "arms": arms}
    (out_dir / "contrast.json").write_text(json.dumps(contrast, indent=2, default=str))
    print(f"\nWrote -> {out_dir}")
    print(f"Render the plot with:  python -m evals.hte.plot --dataset {args.dataset}")


if __name__ == "__main__":
    main()
