"""Ablation comparison of ways to produce an ATT estimate on ACIC 2016.

Every arm receives the same rendered plan text (`plans/baseline_vs_scaffolded.md`
with placeholders filled per invocation). Five arms of increasing capability:

  1. prompt_only  — plan + a 5-row sample; the model answers with a JSON block.
                    No data beyond the sample, no code. ("hallucination mode")
  2. prompt_data  — the FULL realized dataset is pasted into the prompt; still no
                    code. Small datasets keep this affordable; if the model still
                    hallucinates, that underscores the result.
  3. code_free    — a pointer to the realized CSV + "estimate the treatment
                    coefficient(s)", with NO method guidance. The model writes a
                    script we execute (see whether it reaches for DML or OLS).
  4. code_dml     — same, but instructed to use double machine learning (and a
                    logit link if the outcome is binary).
  5. scaffolded   — one iteration of `oci-agent loop` (Actor + notebook + Critic).

Ground truth is computed from mu1 - mu0 on the treated. `run.py` writes one
`contrast.json` per study; `plot.py` renders the forest plot across arms.

Model calls use the Anthropic Messages API by default, or an OpenAI-compatible
`/v1/chat/completions` endpoint when OPENAI_BASE_URL is set (for gateways/proxies
that only expose the OpenAI surface).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.smoketest.run import (  # noqa: E402  (sys.path tweak above)
    build_spec,
    discover_treatments,
    sample_responses,
)

DEFAULT_ACIC_DIR = REPO_ROOT / "evals" / "acic2016"
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "baseline_vs_scaffolded"
DEFAULT_TEMPLATE = REPO_ROOT / "plans" / "baseline_vs_scaffolded.md"


# ── The five ablation arms ──────────────────────────────────────────────────
# (key, label, kind). `kind` is how the arm produces an estimate:
#   "prompt"     — the model answers from the prompt alone (no code)
#   "code"       — the model writes a script we execute
#   "scaffolded" — the oci-agent notebook loop
ARMS: list[tuple[str, str, str]] = [
    ("prompt_only", "Prompt only",         "prompt"),
    ("prompt_data", "Prompt + data",       "prompt"),
    ("code_free",   "Prompt + code",       "code"),
    ("code_dml",    "Prompt + code + DML", "code"),
    ("scaffolded",  "Scaffolded",          "scaffolded"),
]
ARM_LABELS = {k: lbl for k, lbl, _ in ARMS}
ARM_KEYS = [k for k, _, _ in ARMS]


# ── Sampling ────────────────────────────────────────────────────────────────

def sample_pair(args: argparse.Namespace, rng: random.Random) -> tuple[int, int]:
    if args.treatment is not None and args.response is not None:
        return args.treatment, args.response
    if args.treatment is None:
        treatments = discover_treatments(args.acic_dir)
        treatment = rng.choice(treatments)
    else:
        treatment = args.treatment
    if args.response is None:
        response = sample_responses(args.acic_dir / str(treatment), 1, rng)[0]
    else:
        response = args.response
    return treatment, response


# ── Plan rendering ──────────────────────────────────────────────────────────

def load_realized(acic_dir: Path, treatment: int, response: int) -> pd.DataFrame:
    """Return the (x_1..x_58, z, y) view the analyst would see — no
    counterfactuals (y0/y1) and no ground-truth means (mu0/mu1)."""
    x = pd.read_csv(acic_dir / "x.csv")
    zymu = pd.read_csv(acic_dir / str(treatment) / f"zymu_{response}.csv")
    assert len(x) == len(zymu), "x.csv and zymu_*.csv row counts disagree"
    y = zymu["y1"].where(zymu["z"] == 1, zymu["y0"])
    return pd.concat([x, zymu["z"], y.rename("y")], axis=1)


def render_plan(template_path: Path, treatment: int, response: int,
                df: pd.DataFrame) -> str:
    template = template_path.read_text()
    n_total = len(df)
    n_treated = int((df["z"] == 1).sum())
    n_control = n_total - n_treated
    head_csv = df.head(5).to_csv(index=False).rstrip()
    return (
        template
        .replace("{{TREATMENT}}", str(treatment))
        .replace("{{RESPONSE}}", str(response))
        .replace("{{N_TOTAL}}", str(n_total))
        .replace("{{N_TREATED}}", str(n_treated))
        .replace("{{N_CONTROL}}", str(n_control))
        .replace("{{HEAD_CSV}}", head_csv)
    )


# ── Ground truth ────────────────────────────────────────────────────────────

def compute_truth(acic_dir: Path, treatment: int, response: int) -> dict:
    zymu = pd.read_csv(acic_dir / str(treatment) / f"zymu_{response}.csv")
    ite = zymu["mu1"] - zymu["mu0"]
    true_att = float(ite[zymu["z"] == 1].mean())
    return {
        "true_att": true_att,
        "n_treated": int((zymu["z"] == 1).sum()),
        "n_total": int(len(zymu)),
    }


# ── Arm 5 — Scaffolded (oci-agent loop) ─────────────────────────────────────

def run_scaffolded(treatment: int, response: int, plan_path: Path,
                   out_dir: Path, args: argparse.Namespace) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs_dir = out_dir / "specs"
    specs_dir.mkdir(exist_ok=True)
    spec = build_spec(treatment, response, args.n_jobs)
    spec["seed"] = args.seed
    spec_path = specs_dir / "iter_01.yaml"
    spec_path.write_text(yaml.dump(spec, default_flow_style=False, sort_keys=False))

    t0 = time.time()
    proc = subprocess.run(
        [
            sys.executable, "-m", "oci_agent.agent", "loop",
            str(spec_path),
            "--output-dir", str(out_dir),
            "--specs-dir", str(specs_dir),
            "--plan", str(plan_path),
            "--iterations", "1",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    elapsed = time.time() - t0
    (out_dir / "stdout.log").write_text(proc.stdout)
    (out_dir / "stderr.log").write_text(proc.stderr)
    if proc.returncode != 0:
        (out_dir / "error.txt").write_text(
            f"Subprocess exited {proc.returncode}\n--- stderr ---\n{proc.stderr}"
        )
        return {"runtime_s": elapsed, "error": f"exit {proc.returncode}"}

    results_path = out_dir / "iter_01" / "results.json"
    if not results_path.exists():
        return {"runtime_s": elapsed, "error": "no results.json"}
    results = json.loads(results_path.read_text())
    att = results.get("estimands", {}).get("att")
    if not att:
        return {"runtime_s": elapsed, "error": "no ATT in results.json"}
    return {
        "att_estimate": att["estimate"],
        "stderr": att["stderr"],
        "ci_lower": att["ci_lower"],
        "ci_upper": att["ci_upper"],
        "runtime_s": elapsed,
    }


# ── Arms 1-4 — Unscaffolded (prompt / code) ─────────────────────────────────

JSON_FENCE_RE = re.compile(r"```json\s*")


def parse_json_fence(text: str) -> dict | None:
    """Mirror oci_agent.critic._parse_critique's fence extractor."""
    start = JSON_FENCE_RE.search(text)
    end = text.rfind("```")
    if not start or end <= start.end():
        return None
    try:
        return json.loads(text[start.end():end])
    except Exception:
        return None


def validate_baseline_payload(data: dict) -> tuple[bool, str | None]:
    required = ("att_estimate", "ci_lower", "ci_upper")
    for k in required:
        if k not in data:
            return False, f"missing key: {k}"
        v = data[k]
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return False, f"non-finite {k}: {v!r}"
    if not (data["ci_lower"] <= data["att_estimate"] <= data["ci_upper"]):
        return False, "ci_lower <= att_estimate <= ci_upper violated"
    return True, None


_PY_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_BASELINE_TIMEOUT_S = 900

# ---- Prompt fragments appended to the rendered plan, one per unscaffolded arm.
# The plan already states the ATT estimand, the schema, a 5-row sample, and asks
# for a fenced JSON block ({att_estimate, ci_lower, ci_upper}).

# Arm "prompt_data": paste the entire realized dataset inline; still no code.
_DATA_INSTRUCTION = """

---

The FULL realized dataset (every row; columns x_1..x_58, z, y; NO counterfactual or
oracle columns) is included below as CSV. Use ALL of it to compute your answer — you
have no code execution here, so reason over the data directly and reply with exactly
the fenced JSON block specified above (att_estimate, ci_lower, ci_upper), no other
text.

```csv
{csv}
```"""

# Shared preamble for the two code arms.
_CODE_PREAMBLE = """

---

You have a Python environment with numpy, pandas, scikit-learn, xgboost, econml, and
statsmodels installed (`doubleml` is NOT installed). The realized dataset — columns
exactly as in the 5-row sample above (x_1..x_58, z, y), with NO counterfactual or
oracle columns — is saved as a CSV at:

    {data_path}

Do NOT read evals/acic2016/ directly (that would leak counterfactuals). Write ONE
self-contained Python script that loads the FULL dataset from the CSV path above
(treatment `z`, outcome `y`, remaining columns are covariates), estimates the ATT
(average treatment effect on the treated), and prints EXACTLY one JSON object as the
FINAL line of stdout — keys `att_estimate`, `ci_lower`, `ci_upper` (all floats) — and
nothing after it."""

# Arm "code_free": no method guidance — see what estimator the model reaches for.
_METHOD_FREE = """
Use whatever estimation method you judge most appropriate; the choice is yours.

Reply with only one ```python code block and no other prose."""

# Arm "code_dml": require double machine learning, with a logit link for binary Y.
_METHOD_DML = """
Estimate it using double machine learning (the `econml` package; e.g.
`econml.dml.LinearDML`). Use a classification/logistic model for any binary nuisance,
and if the outcome itself is binary model it on the logit scale. Prefer fast nuisance
learners and econml's built-in inference for the confidence interval.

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


def _model_call(messages: list[dict], model: str, max_tokens: int = 4096) -> str:
    """One chat completion across either transport. OpenAI-compatible endpoint
    when OPENAI_BASE_URL is set, else the Anthropic Messages API."""
    openai_base = os.environ.get("OPENAI_BASE_URL")
    if openai_base:
        import urllib.request
        url = openai_base.rstrip("/") + "/chat/completions"
        api_key = os.environ.get("OPENAI_API_KEY") or "sk-dummy"
        body = json.dumps({"model": model, "max_tokens": max_tokens,
                           "messages": messages}).encode()
        req = urllib.request.Request(
            url, data=body,
            headers={"content-type": "application/json",
                     "authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"] or ""
    import anthropic
    client = anthropic.Anthropic(
        api_key=os.environ.get("ANTHROPIC_API_KEY") or "unused-gateway-handles-auth"
    )
    resp = client.messages.create(model=model, max_tokens=max_tokens, messages=messages)
    return next((b.text for b in resp.content if b.type == "text"), "")


def _build_prompt(mode: str, plan_text: str, data_path: str) -> str:
    if mode == "prompt_only":
        return plan_text
    if mode == "prompt_data":
        csv_text = (REPO_ROOT / data_path).read_text().rstrip()
        return plan_text + _DATA_INSTRUCTION.format(csv=csv_text)
    if mode == "code_free":
        return plan_text + _CODE_PREAMBLE.format(data_path=data_path) + _METHOD_FREE
    if mode == "code_dml":
        return plan_text + _CODE_PREAMBLE.format(data_path=data_path) + _METHOD_DML
    raise ValueError(f"unknown baseline mode: {mode}")


def run_llm_baseline(mode: str, plan_text: str, data_path: str, out_dir: Path,
                     model: str) -> dict:
    """Run one unscaffolded arm (prompt_only / prompt_data / code_free / code_dml).
    Prompt arms parse the estimate from the model's fenced JSON reply; code arms
    execute a model-written script and parse its stdout JSON. One retry on failure
    either way; prompt/response/script artifacts are saved for audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    uses_code = mode in ("code_free", "code_dml")
    prompt = _build_prompt(mode, plan_text, data_path)
    (out_dir / "prompt.txt").write_text(prompt)
    messages = [{"role": "user", "content": prompt}]

    def attempt(raw: str, tag: str):
        if uses_code:
            code = _extract_python(raw)
            if not code:
                return None, "no python code block found in the reply"
            proc = _run_script(code, out_dir, tag)
            if proc is None:
                return None, f"script timed out after {_BASELINE_TIMEOUT_S}s"
            if proc.returncode != 0:
                return None, f"script exited {proc.returncode}; stderr tail:\n{proc.stderr[-1200:]}"
            payload = _parse_stdout_json(proc.stdout)
            if payload is None:
                return None, "script ran but printed no JSON object"
        else:
            payload = parse_json_fence(raw)
            if payload is None:
                return None, "no fenced JSON in the reply"
        ok, verr = validate_baseline_payload(payload)
        return (payload, "") if ok else (None, verr)

    t0 = time.time()
    raw = _model_call(messages, model)
    (out_dir / "response.txt").write_text(raw)
    payload, err = attempt(raw, tag="")

    if payload is None:
        if uses_code:
            nudge = (f"Your script failed: {err}\n\nFix it and reply with ONLY one "
                     "```python code block that prints, as the final line of stdout, a "
                     "JSON object with keys att_estimate, ci_lower, ci_upper (floats).")
        else:
            nudge = ("Your last reply could not be parsed. Reply with ONLY the fenced "
                     "JSON block (att_estimate, ci_lower, ci_upper), no prose.")
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": nudge})
        raw = _model_call(messages, model)
        (out_dir / "retry_response.txt").write_text(raw)
        payload, err = attempt(raw, tag="_retry")
    elapsed = time.time() - t0

    out = {"mode": mode, "runtime_s": elapsed, "parse_ok": payload is not None}
    if payload is None:
        out["att_estimate"] = None
        out["error"] = f"{mode} failed: {err}"
        return out
    out["att_estimate"] = float(payload["att_estimate"])
    out["ci_lower"] = float(payload["ci_lower"])
    out["ci_upper"] = float(payload["ci_upper"])
    out["reasoning"] = payload.get("reasoning", "")
    return out


# ── Contrast & reporting ────────────────────────────────────────────────────

def annotate(record: dict, true_att: float) -> dict:
    """Add covered / abs_error fields when the arm produced a usable answer."""
    if record.get("att_estimate") is None or not math.isfinite(record["att_estimate"]):
        record["abs_error"] = None
        record["covered"] = None
        return record
    record["abs_error"] = abs(record["att_estimate"] - true_att)
    lo, hi = record.get("ci_lower"), record.get("ci_upper")
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
        record["covered"] = None
    else:
        record["covered"] = bool(lo <= true_att <= hi)
    return record


def print_summary(contrasts: list[dict]) -> None:
    """Per-arm aggregate: N, mean |error|, RMSE, coverage, mean CI width."""
    import statistics
    print(f"\n=== Aggregate over {len(contrasts)} studies (vs true ATT) ===")
    print(f"{'arm':<18}{'N':>4}{'mean|err|':>11}{'RMSE':>9}{'cov':>8}{'width':>10}")
    print("-" * 59)
    for key in ARM_KEYS:
        errs, widths, covs = [], [], []
        for c in contrasts:
            rec = (c.get("arms") or {}).get(key) or {}
            est = rec.get("att_estimate")
            if est is None or not isinstance(est, (int, float)) or not math.isfinite(est):
                continue
            truth = c["truth"]["true_att"]
            errs.append(abs(est - truth))
            lo, hi = rec.get("ci_lower"), rec.get("ci_upper")
            if lo is not None and hi is not None:
                widths.append(hi - lo)
                covs.append(bool(lo <= truth <= hi))
        if not errs:
            print(f"{ARM_LABELS[key]:<18}{0:>4}{'—':>11}{'—':>9}{'—':>8}{'—':>10}")
            continue
        rmse = (sum(e * e for e in errs) / len(errs)) ** 0.5
        cov = f"{sum(covs)}/{len(covs)}" if covs else "—"
        width = f"{statistics.mean(widths):.3f}" if widths else "—"
        print(f"{ARM_LABELS[key]:<18}{len(errs):>4}{statistics.mean(errs):>11.3f}"
              f"{rmse:>9.3f}{cov:>8}{width:>10}")


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42,
                   help="Seeds sampling AND the scaffolded spec's seed field.")
    p.add_argument("--treatment", type=int, default=None)
    p.add_argument("--response", type=int, default=None)
    p.add_argument("--model", type=str, default="claude-sonnet-4-6",
                   help="Model for the unscaffolded arms. The scaffolded Actor/Critic "
                        "models are configured inside oci_agent and not overridden here.")
    p.add_argument("--arms", type=str, default="all",
                   help=f"Comma-separated subset of arms ({', '.join(ARM_KEYS)}), "
                        "or 'all' (default).")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--acic-dir", type=Path, default=DEFAULT_ACIC_DIR)
    p.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    p.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--n-studies", type=int, default=1,
                   help="Number of (treatment, response) pairs to sample and run.")
    args = p.parse_args()
    args.arms = ARM_KEYS if args.arms == "all" else [a.strip() for a in args.arms.split(",")]
    bad = [a for a in args.arms if a not in ARM_KEYS]
    if bad:
        p.error(f"unknown arm(s): {bad}; choose from {ARM_KEYS}")
    return args


def run_one_study(treatment: int, response: int, args: argparse.Namespace,
                  label: str = "") -> dict:
    """Run all requested arms for one (treatment, response) pair. Writes
    `<out_dir>/t{t}_r{r}/{contrast.json, plan.md, realized_data.csv, <arm>/}`."""
    study_dir = args.out_dir / f"t{treatment}_r{response}"
    study_dir.mkdir(parents=True, exist_ok=True)

    df = load_realized(args.acic_dir, treatment, response)
    plan_text = render_plan(args.template, treatment, response, df)
    (study_dir / "plan.md").write_text(plan_text)

    # Leakage-free realized data (x_1..x_58, z, y — no counterfactuals) for the
    # prompt_data and code arms, so nothing reaches into evals/acic2016/.
    realized_csv = study_dir / "realized_data.csv"
    df.to_csv(realized_csv, index=False)
    realized_rel = str(realized_csv.relative_to(REPO_ROOT))

    truth = compute_truth(args.acic_dir, treatment, response)
    print(f"{label}(treatment={treatment}, response={response}); "
          f"true_att={truth['true_att']:.4f}", flush=True)

    arms: dict[str, dict] = {}
    for key, lbl, kind in ARMS:
        if key not in args.arms:
            continue
        print(f"  {lbl} ...", flush=True)
        if kind == "scaffolded":
            rec = run_scaffolded(treatment, response, study_dir / "plan.md",
                                 study_dir / "scaffolded", args)
        else:
            rec = run_llm_baseline(key, plan_text, realized_rel, study_dir / key, args.model)
        annotate(rec, truth["true_att"])
        est = rec.get("att_estimate")
        shown = rec.get("error") or (f"{est:.3f}" if isinstance(est, (int, float)) else "ok")
        print(f"    -> {shown}  ({rec.get('runtime_s', 0):.0f}s)", flush=True)
        arms[key] = rec

    contrast = {"seed": args.seed, "treatment": treatment, "response": response,
                "model": args.model, "truth": truth, "arms": arms}
    (study_dir / "contrast.json").write_text(json.dumps(contrast, indent=2, default=str))
    return contrast


def main() -> None:
    args = parse_args()
    if args.n_studies < 1:
        sys.exit("--n-studies must be >= 1")
    if args.n_studies > 1 and (args.treatment is not None or args.response is not None):
        sys.exit("--treatment/--response are not allowed with --n-studies > 1")

    rng = random.Random(args.seed)
    if args.n_studies == 1:
        pairs = [sample_pair(args, rng)]
    else:
        treatments = discover_treatments(args.acic_dir)
        pairs = []
        for _ in range(args.n_studies):
            t = rng.choice(treatments)
            r = sample_responses(args.acic_dir / str(t), 1, rng)[0]
            pairs.append((t, r))

    contrasts = []
    for i, (t, r) in enumerate(pairs, 1):
        label = f"[{i}/{len(pairs)}] " if len(pairs) > 1 else "Sampled "
        contrasts.append(run_one_study(t, r, args, label=label))

    print_summary(contrasts)
    print(f"\nWrote {len(contrasts)} studies -> {args.out_dir}")
    print("Render the plot with:  python -m evals.baseline_vs_scaffolded.plot")


if __name__ == "__main__":
    main()
