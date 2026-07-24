"""PLM θ estimation — five-arm capability ablation on synthetic datasets.

Every unscaffolded arm receives the same rendered plan (`plans/plm.md`), which
states the partially linear-model estimand (identity vs log-odds θ) but names no
notebook or estimator class. Five arms of increasing capability:

  1. prompt_only  — plan + 5-row sample; model replies with JSON (no code)
  2. prompt_data  — plan + a bounded inline sample of the dataset; no code
  3. code_free    — data path + write/run Python; method is the model's choice
  4. code_dml     — same, plus explicit PLM double-ML routing (PLR / LPLR)
  5. scaffolded   — `oci-agent run` → notebooks/plm.ipynb

Ground truth is θ in each dataset config JSON. `contrast.json` stores per-arm
results under `arms`; the forest plot is written to `evals/plm/plot.png`.

See ``evals/plm/README.md`` for run commands, prerequisites, and headline results.
Pass ``--help`` for flags (``--fresh``, ``--arms``, ``--refresh-arms``, etc.).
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
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIG_DIR = REPO_ROOT / "evals" / "plm" / "configs"
DATA_DIR = REPO_ROOT / "evals" / "plm" / "data"
PLAN_PATH = REPO_ROOT / "plans" / "plm.md"
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "plm_baseline_vs_scaffolded"
DEFAULT_MODEL = "claude-sonnet-4-6"  # matches the ACIC/ATT base eval; a
# non-reasoning Sonnet so the completion budget is spent on the answer rather
# than thinking tokens (claude-sonnet-5 returns content=None on long prompts).

# (key, legend label, kind). kind: prompt | code | scaffolded
ARMS: list[tuple[str, str, str]] = [
    ("prompt_only", "Prompt only", "prompt"),
    ("prompt_data", "Prompt + data", "prompt"),
    ("code_free", "Prompt + code", "code"),
    ("code_dml", "Prompt + code + DML", "code"),
    ("scaffolded", "Scaffolded", "scaffolded"),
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


# ── Dataset helpers ───────────────────────────────────────────────────────────

def columns_for(config: dict) -> tuple[list[str], list[str]]:
    q, p = config["n_treatments"], config["p"]
    x_cols = [f"X{j}" for j in range(p)]
    t_cols = ["T"] if q == 1 else [f"T{j}" for j in range(q)]
    return x_cols, t_cols


def data_rel_path(stem: str) -> str:
    return f"evals/plm/data/{stem}.csv"


def render_plan(template: str, config: dict, stem: str) -> str:
    import pandas as pd

    x_cols, t_cols = columns_for(config)
    df = pd.read_csv(DATA_DIR / f"{stem}.csv")
    head_csv = df.head(5).to_csv(index=False).rstrip()
    return (
        template
        .replace("{{DATASET}}", stem)
        .replace("{{DATA_PATH}}", data_rel_path(stem))
        .replace("{{COVARIATES}}", ", ".join(x_cols))
        .replace("{{TREATMENTS}}", ", ".join(t_cols))
        .replace("{{OUTCOME}}", "Y")
        .replace("{{N_ROWS}}", str(len(df)))
        .replace("{{N_TREATMENTS}}", str(config["n_treatments"]))
        .replace("{{HEAD_CSV}}", head_csv)
    )


def build_spec(config: dict, stem: str) -> dict:
    x_cols, t_cols = columns_for(config)
    return {
        "analysis_notebook": "notebooks/plm.ipynb",
        "data_path": data_rel_path(stem),
        "treatments": t_cols,
        "outcome": "Y",
        "covariates": x_cols,
        "seed": 1024,
        "n_jobs": 4,
    }


# ── Scaffolded arm ────────────────────────────────────────────────────────────

def run_scaffolded(config: dict, stem: str, out_dir: Path, refresh: bool) -> dict:
    """Execute notebooks/plm.ipynb via oci-agent and return its per-treatment θ."""
    import yaml

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "iter_01" / "results.json"

    if refresh or not results_path.exists():
        spec_path = out_dir / "spec.yaml"
        spec_path.write_text(yaml.safe_dump(build_spec(config, stem), sort_keys=False))
        env = dict(os.environ)
        env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, "-m", "oci_agent.agent", "run", str(spec_path),
             "--output-dir", str(out_dir), "--skip-actor"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env,
        )
        (out_dir / "run.log").write_text(proc.stdout + "\n---stderr---\n" + proc.stderr)
        if proc.returncode != 0 or not results_path.exists():
            return {"error": f"oci-agent run failed (exit {proc.returncode})"}
        elapsed = time.time() - t0
    else:
        elapsed = 0.0

    results = json.loads(results_path.read_text())
    theta = [
        {"treatment": t["treatment"], "estimate": t["estimate"],
         "ci_lower": t["ci_lower"], "ci_upper": t["ci_upper"]}
        for t in results.get("theta", [])
    ]
    return {"theta": theta, "estimator": results.get("estimator"),
            "link": results.get("link"), "runtime_s": elapsed}


# ── Unscaffolded arms ─────────────────────────────────────────────────────────

_JSON_FENCE_RE = re.compile(r"```json\s*")
_PY_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_BASELINE_TIMEOUT_S = 900

# Arm "prompt_data": paste a bounded inline sample of the realized dataset (no
# code, no tools). This mirrors the ATT/HTE prompt_data arms so it runs through
# the OpenAI-compatible gateway (plain chat completions, no Anthropic tool-use).
# The full datasets are a few thousand rows, so we cap the inline sample to keep
# the prompt within context.
_PROMPT_DATA_MAX_ROWS = 400
_DATA_INSTRUCTION = """

---

A random sample of {n_rows} rows from the realized dataset (columns exactly as in
the 5-row sample above; NO counterfactual or oracle columns) is included below as
CSV. You have no code execution here, so reason over the data directly and reply
with exactly the fenced JSON block specified above (`theta_estimates`, `ci_lower`,
`ci_upper`), no other text.

```csv
{csv}
```"""

_CODE_PREAMBLE = """

---

You have a Python environment with numpy, pandas, scikit-learn, xgboost, econml,
statsmodels, and doubleml installed. The realized dataset — columns exactly as in the
5-row sample above — is saved as a CSV at:

    {data_path}

(relative to the repository root). Do NOT answer from inspection or guess the numbers.
Write ONE self-contained Python script that:
  - loads the FULL dataset from that path,
  - estimates the treatment coefficient(s) θ defined in the plan (identity link if Y is
    continuous; log-odds θ if Y is binary),
  - prints EXACTLY one JSON object as the FINAL line of stdout — keys
    `theta_estimates`, `ci_lower`, `ci_upper`, each a list of {n} floats ordered to
    match the treatment column(s) listed above — and prints nothing after it."""

_METHOD_FREE = """
Use whatever statistical method and Python packages you judge most appropriate; the
estimator choice is yours.

Reply with only one ```python code block and no other prose."""

_METHOD_PLM = """
Estimator routing (follow exactly):
- Inspect whether outcome Y is binary (only values 0 and 1).
- **Binary Y:** use `doubleml.DoubleMLLPLR` — θ is on the **log-odds** scale.
  Nuisance learners: `ml_M` = classifier (P[Y=1|D,X]), `ml_t` = regressor,
  `ml_m` = classifier if every treatment column is binary {{0,1}}, else regressor.
  Do **not** use `DoubleMLPLR` when Y is binary.
- **Continuous Y:** use `doubleml.DoubleMLPLR` with `ml_l` = regressor and `ml_m` as above.
- For multiple treatment columns, pass `use_other_treat_as_covariate=True` to `DoubleMLData`.
- `theta_estimates` must match the link above (log-odds for binary Y, identity for continuous Y).

Reply with only one ```python code block and no other prose."""


def parse_json_fence(text: str) -> dict | None:
    start = _JSON_FENCE_RE.search(text)
    end = text.rfind("```")
    if not start or end <= start.end():
        return None
    try:
        return json.loads(text[start.end():end])
    except Exception:
        return None


def _as_list(value, n: int) -> list[float] | None:
    if value is None:
        return None
    seq = value if isinstance(value, list) else [value]
    if len(seq) != n:
        return None
    try:
        out = [float(v) for v in seq]
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(v) for v in out) else None


def _payload_to_theta(payload: dict | None, t_cols: list[str]) -> list[dict] | None:
    n = len(t_cols)
    if not payload:
        return None
    est = _as_list(payload.get("theta_estimates"), n)
    lo = _as_list(payload.get("ci_lower"), n)
    hi = _as_list(payload.get("ci_upper"), n)
    if est is None or lo is None or hi is None:
        return None
    return [{"treatment": t_cols[k], "estimate": est[k],
             "ci_lower": lo[k], "ci_upper": hi[k]} for k in range(n)]


def _extract_python(text: str) -> str | None:
    blocks = _PY_FENCE_RE.findall(text)
    return max(blocks, key=len).strip() if blocks else None


def _run_script(code: str, out_dir: Path, tag: str = ""):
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


def _inline_data_csv(stem: str) -> tuple[str, int]:
    """Random ≤_PROMPT_DATA_MAX_ROWS-row sample of the realized dataset as CSV."""
    import pandas as pd

    df = pd.read_csv(DATA_DIR / f"{stem}.csv")
    if len(df) > _PROMPT_DATA_MAX_ROWS:
        df = df.sample(n=_PROMPT_DATA_MAX_ROWS, random_state=1024)
    return df.to_csv(index=False).rstrip(), len(df)


def _model_call(messages: list[dict], model: str, max_tokens: int = 4096,
                retries: int = 3) -> str:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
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
                with urllib.request.urlopen(req, timeout=600) as resp:
                    data = json.loads(resp.read())
                # Reasoning models can spend the whole completion budget on
                # thinking tokens (finish_reason="length") and return a message
                # with no `content`; treat that as an empty reply so the arm
                # fails to parse gracefully rather than crashing the run.
                return (data["choices"][0].get("message", {}).get("content")
                        or "")
            import anthropic
            client = anthropic.Anthropic(
                api_key=os.environ.get("ANTHROPIC_API_KEY") or "unused"
            )
            resp = client.messages.create(model=model, max_tokens=max_tokens,
                                          messages=messages)
            return next((b.text for b in resp.content if b.type == "text"), "")
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(30 * (attempt + 1))
    raise last_err  # type: ignore[misc]


def _build_prompt(mode: str, plan_text: str, stem: str, t_cols: list[str]) -> str:
    data_path = data_rel_path(stem)
    if mode == "prompt_only":
        return plan_text
    if mode == "prompt_data":
        csv_text, n_rows = _inline_data_csv(stem)
        return plan_text + _DATA_INSTRUCTION.format(csv=csv_text, n_rows=n_rows)
    n = len(t_cols)
    preamble = _CODE_PREAMBLE.format(data_path=data_path, n=n)
    if mode == "code_free":
        return plan_text + preamble + _METHOD_FREE
    if mode == "code_dml":
        return plan_text + preamble + _METHOD_PLM
    raise ValueError(f"unknown arm mode: {mode}")


def run_llm_arm(mode: str, plan_text: str, stem: str, t_cols: list[str],
                out_dir: Path, model: str) -> dict:
    """Run one unscaffolded arm. Returns {theta, runtime_s} or {error, runtime_s}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    uses_code = mode in ("code_free", "code_dml")
    n = len(t_cols)
    prompt = _build_prompt(mode, plan_text, stem, t_cols)
    (out_dir / "prompt.txt").write_text(prompt)

    def attempt(raw: str, tag: str):
        if uses_code:
            code = _extract_python(raw)
            if not code:
                return None, "no python code block found in the reply"
            proc = _run_script(code, out_dir, tag)
            if proc is None:
                return None, f"script timed out after {_BASELINE_TIMEOUT_S}s"
            if proc.returncode != 0:
                return None, f"script exited {proc.returncode}; stderr tail:\n{proc.stderr[-1500:]}"
            theta = _payload_to_theta(_parse_stdout_json(proc.stdout), t_cols)
            if theta is None:
                return None, ("script ran but did not print a JSON object with "
                              f"theta_estimates/ci_lower/ci_upper as {n}-length arrays")
            return theta, ""
        theta = _payload_to_theta(parse_json_fence(raw), t_cols)
        if theta is None:
            return None, "no fenced JSON with valid theta_estimates/ci_lower/ci_upper"
        return theta, ""

    t0 = time.time()
    raw = _model_call([{"role": "user", "content": prompt}], model)
    (out_dir / "response.txt").write_text(raw)
    theta, err = attempt(raw, tag="")

    if theta is None:
        if uses_code:
            nudge = (f"Your script failed: {err}\n\nFix it and reply with ONLY one "
                     "```python code block. The script must print, as the final line of "
                     f"stdout, a JSON object with keys theta_estimates, ci_lower, "
                     f"ci_upper — each a list of {n} floats.")
        else:
            nudge = ("Your last reply could not be parsed. Reply with ONLY the fenced "
                     "JSON block (theta_estimates, ci_lower, ci_upper as parallel arrays "
                     f"of length {n}), no prose.")
        retry_messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": raw},
            {"role": "user", "content": nudge},
        ]
        raw = _model_call(retry_messages, model)
        (out_dir / "retry_response.txt").write_text(raw)
        theta, err = attempt(raw, tag="_retry")

    elapsed = time.time() - t0
    if theta is None:
        return {"error": f"{mode} failed: {err}", "runtime_s": elapsed}
    return {"theta": theta, "runtime_s": elapsed}


def _load_cached_arm(out_dir: Path) -> dict | None:
    path = out_dir / "result.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return None if data.get("error") else data


def _save_arm_result(out_dir: Path, result: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))


def run_arm_cached(mode: str, plan_text: str, stem: str, t_cols: list[str],
                   out_dir: Path, model: str, refresh: bool) -> dict:
    if not refresh:
        cached = _load_cached_arm(out_dir)
        if cached is not None:
            return cached
    if mode == "scaffolded":
        raise ValueError("use run_scaffolded for the scaffolded arm")
    result = run_llm_arm(mode, plan_text, stem, t_cols, out_dir, model)
    if not result.get("error"):
        _save_arm_result(out_dir, result)
    return result


# ── Scoring ────────────────────────────────────────────────────────────────────

def score(path_result: dict, theta_true: list[float]) -> list[dict]:
    if path_result.get("error") or not path_result.get("theta"):
        return []
    rows = []
    for k, th in enumerate(path_result["theta"]):
        true = float(theta_true[k])
        est, lo, hi = th["estimate"], th["ci_lower"], th["ci_upper"]
        rows.append({
            "coord": th["treatment"], "theta_true": true, "theta_hat": est,
            "bias": est - true, "covered": bool(lo <= true <= hi),
            "ci_width": hi - lo,
        })
    return rows


def summarize(rows: list[dict], label: str) -> str:
    if not rows:
        return f"{label:<28} no usable estimates"
    n = len(rows)
    mean_abs = sum(abs(r["bias"]) for r in rows) / n
    rmse = (sum(r["bias"] ** 2 for r in rows) / n) ** 0.5
    cov = sum(r["covered"] for r in rows)
    width = sum(r["ci_width"] for r in rows) / n
    return (f"{label:<28} N={n}  mean|bias|={mean_abs:.3f}  RMSE={rmse:.3f}  "
            f"coverage={cov}/{n}  mean CI width={width:.3f}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Model for unscaffolded arms (default: {DEFAULT_MODEL}).")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--arms", default="all",
                   help=f"Comma-separated subset of {', '.join(ARM_KEYS)}, or 'all'.")
    p.add_argument("--fresh", action="store_true",
                   help="Re-run every selected arm from scratch (ignore cached results).")
    p.add_argument("--refresh-arms", default="",
                   help="Comma-separated arms to re-run even if result.json is cached.")
    p.add_argument("--refresh-scaffolded", action="store_true",
                   help="Re-run scaffolded notebook even if cached.")
    args = p.parse_args()
    args.arms = ARM_KEYS if args.arms == "all" else [a.strip() for a in args.arms.split(",")]
    bad = [a for a in args.arms if a not in ARM_KEYS]
    if bad:
        p.error(f"unknown arm(s): {bad}; choose from {ARM_KEYS}")
    if args.fresh:
        args.refresh_arms = set(args.arms)
    else:
        args.refresh_arms = (
            set(ARM_KEYS) if args.refresh_arms == "all"
            else {a.strip() for a in args.refresh_arms.split(",") if a.strip()}
        )
        bad_refresh = args.refresh_arms - set(ARM_KEYS)
        if bad_refresh:
            p.error(f"unknown refresh arm(s): {sorted(bad_refresh)}")
        if args.refresh_scaffolded:
            args.refresh_arms.add("scaffolded")
    return args


def main() -> None:
    args = parse_args()
    template = PLAN_PATH.read_text()
    config_paths = sorted(CONFIG_DIR.glob("plm_config_*.json"))

    contrasts = []
    all_rows: dict[str, list[dict]] = {k: [] for k in args.arms}

    for cfg_path in config_paths:
        stem = cfg_path.stem
        config = json.loads(cfg_path.read_text())
        theta_true = config["theta"]
        _, t_cols = columns_for(config)
        plan_text = render_plan(template, config, stem)
        study_dir = args.out_dir / stem
        study_dir.mkdir(parents=True, exist_ok=True)
        (study_dir / "plan.md").write_text(plan_text)
        print(f"=== {stem} ({config['model']}/{config['treatment']!r}, "
              f"true theta={theta_true}) ===", flush=True)

        arms: dict[str, dict] = {}
        for key, label, kind in ARMS:
            if key not in args.arms:
                continue
            print(f"  {label} ...", flush=True)
            out_dir = study_dir / key
            refresh = key in args.refresh_arms
            if kind == "scaffolded":
                result = run_scaffolded(config, stem, out_dir, refresh)
            else:
                result = run_arm_cached(key, plan_text, stem, t_cols, out_dir,
                                        args.model, refresh)
            arms[key] = result
            rows = score(result, theta_true)
            all_rows[key] += rows
            shown = result.get("error") or (
                result.get("estimator") if kind == "scaffolded" else "ok")
            print(f"    -> {shown}  ({result.get('runtime_s', 0):.0f}s)", flush=True)

        contrast = {
            "dataset": stem,
            "model_family": config["model"],
            "theta_true": theta_true,
            "arms": arms,
        }
        for key in args.arms:
            contrast[f"{key}_rows"] = score(arms.get(key, {}), theta_true)
        contrasts.append(contrast)
        (study_dir / "contrast.json").write_text(json.dumps(contrast, indent=2, default=str))

    print("\n=== Aggregate (vs. config theta) ===")
    for key in args.arms:
        print(summarize(all_rows[key], ARM_LABELS[key]))

    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "fresh": args.fresh,
        "model": args.model,
        "arms_run": args.arms,
        "refresh_arms": sorted(args.refresh_arms),
        **{k: summarize(all_rows[k], ARM_LABELS[k]) for k in args.arms},
        "contrasts": contrasts,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nWrote -> {args.out_dir}")
    print("Render the plot with:  python -m evals.plm.plot")


if __name__ == "__main__":
    main()
