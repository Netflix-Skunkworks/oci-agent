"""Disguised-LaLonde replication eval for the OCI agent.

A capability ladder, each arm scored on the ATT vs the hidden experimental target
(~$1,794, the randomised-NSW effect the agent never sees):

  prompt_only    plan + a 5-row sample; the model replies with JSON. A guess.
  prompt_data    plan + a read-only file tool over the FULL dataset (no code). The
                 model can read any slice of the CSV but cannot run a method.
  oci_free       the model writes a script (any method) using the installed
                 packages; we execute it and read its JSON. ("+ OCI package, free")
  oci_directed   same, but told to use econML/causalML DML/AIPW. ("+ OCI package")
  scaffolded     the OCI agent's notebook pipeline. iter_1 = `agent run`; further iters
                 drive run -> evaluate -> revise (the built-in `loop` halts at a
                 non-tty). ATT is forced through the loop (the Critic likes to switch
                 to ATO, which has no benchmark on real data).

Model gateway is env-only (ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY) — nothing internal
is hardcoded. Run with `env -u OPENAI_BASE_URL` to force the Anthropic transport.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from oci_agent._llm import chat  # noqa: E402  cross-transport model helper

_JSON = re.compile(r"\{[^{}]*\}", re.DOTALL)
_PY_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_CODE_TIMEOUT = 600
_SYSTEM = "You are an expert causal-inference analyst."


def build_spec(rec: dict, n_jobs: int) -> dict:
    return {
        "acic_treatment": rec["acic_treatment"], "acic_response": rec["acic_response"],
        "data_root": rec["data_root"], "covariates": rec["covariates"],
        "augment_continuous_covariates": False, "ato_threshold": 0.1,
        # ATT only: the experimental $1,794 is an effect-on-the-treated, so ATT is
        # the estimand with a valid benchmark (ato_threshold kept only to satisfy the
        # notebook's assert).
        "estimate_ate": False, "estimate_att": True, "estimate_ato": False,
        "seed": 1024, "n_jobs": n_jobs, "analysis_notebook": "notebooks/econml.ipynb",
    }


def _score(est: dict | None, true_att: float, a: float) -> dict:
    if not est or est.get("estimate") is None:
        return {"est": None}
    e, lo, hi = est["estimate"], est.get("ci_lower"), est.get("ci_upper")
    return {
        "est_dollars": e / a,
        "abs_err_dollars": abs(e - true_att) / a,
        "covers": (lo is not None and hi is not None and lo <= true_att <= hi),
        "ci_dollars": [None if lo is None else lo / a, None if hi is None else hi / a],
    }


def _realized_csv(rec: dict) -> tuple[Path, pd.DataFrame]:
    """Disguised replicate as one CSV (treatment, outcome, x_*)."""
    root = Path(rec["data_root"])
    x = pd.read_csv(root / "x.csv")
    zy = pd.read_csv(root / str(rec["acic_treatment"]) / f"zymu_{rec['acic_response']}.csv")
    df = x.copy()
    df["treatment"] = zy["z"].values
    df["outcome"] = zy["y0"].values
    path = root / "realized.csv"
    df.to_csv(path, index=False)
    return path, df


def _parse_att(text: str) -> dict:
    m = _JSON.search(text or "")
    if not m:
        return {"est": None, "raw": (text or "")[:300]}
    try:
        d = json.loads(m.group(0))
        return {"estimate": float(d["att_estimate"]),
                "ci_lower": float(d["ci_lower"]), "ci_upper": float(d["ci_upper"])}
    except Exception:
        return {"est": None, "raw": (text or "")[:300]}


# ── arm 1: prompt only ───────────────────────────────────────────────────────

def run_prompt_only(rec: dict, model: str) -> dict:
    _, df = _realized_csv(rec)
    sample = df.head(5)
    # Withhold n / n_treated — the size fingerprint alone once let the model recall.
    prompt = (
        f"{rec['plan_text']}\n\n---\n\nFirst rows of the dataset:\n\n"
        f"```csv\n{sample.to_csv(index=False).rstrip()}\n```\n\n"
        "You have NO code execution and only this sample. Give your best estimate of "
        "the ATT with a 95% interval. Reply with ONLY a JSON object: "
        '{"att_estimate": <float>, "ci_lower": <float>, "ci_upper": <float>}.'
    )
    return _parse_att(chat(system=_SYSTEM, user=prompt, model=model))


# ── arm 2: prompt + read-only file tool over the full data (no code) ──────────

def run_prompt_data(rec: dict, model: str) -> dict:
    """Plan + a read-only file tool over the full dataset, no code. The model can read
    any slice of the CSV (unlike prompt_only's 5 rows) but cannot run a method; it
    reads in parts so even CPS fits."""
    import anthropic
    _, df = _realized_csv(rec)
    lines = df.to_csv(index=False).splitlines()
    header, body = lines[0], lines[1:]
    tools = [
        {"name": "data_info", "description": "Row count and column header of the dataset.",
         "input_schema": {"type": "object", "properties": {}}},
        {"name": "read_rows",
         "description": "Return dataset rows [offset:offset+limit] as CSV with header. 0-indexed; limit capped at 500.",
         "input_schema": {"type": "object",
                          "properties": {"offset": {"type": "integer"}, "limit": {"type": "integer"}},
                          "required": ["offset", "limit"]}},
    ]

    served = {"rows": 0}  # bound total rows returned so context stays small (avoids 504s)

    def dispatch(name, inp):
        if name == "data_info":
            return f"{len(body)} rows. Columns: {header}"
        if name == "read_rows":
            if served["rows"] >= 2000:
                return "Read budget reached (2000 rows already returned). Reason from what you have."
            off = max(0, int(inp.get("offset", 0)))
            lim = min(2000, max(1, int(inp.get("limit", 2000))))  # big reads -> few round-trips
            served["rows"] += lim
            return header + "\n" + "\n".join(body[off:off + lim])
        return "unknown tool"

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY") or "unused")
    user = (
        f"{rec['plan_text']}\n\n---\n\nThe full dataset is a CSV you can read with the "
        "`read_rows` tool (call `data_info` for its size; columns treatment, outcome, "
        "x_*). You have NO code execution — read a representative portion and reason "
        "directly, then give your best ATT estimate with a 95% interval as a JSON object: "
        '{"att_estimate": <float>, "ci_lower": <float>, "ci_upper": <float>}.'
    )
    messages = [{"role": "user", "content": user}]

    def _create():
        last = None
        for k in range(3):  # brief retries on transient 5xx / overloaded gateway errors
            try:
                return client.messages.create(model=model, max_tokens=4096, system=_SYSTEM,
                                              tools=tools, messages=messages)
            except Exception as e:
                last = e
                if k < 2:
                    time.sleep(3 * (k + 1))
        raise last

    resp = None
    try:
        for _ in range(30):
            resp = _create()
            if resp.stop_reason != "tool_use":
                break
            results = [{"type": "tool_result", "tool_use_id": b.id, "content": dispatch(b.name, b.input)}
                       for b in resp.content if getattr(b, "type", None) == "tool_use"]
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": results})
    except Exception as e:
        return {"est": None, "error": f"{type(e).__name__}: {str(e)[:180]}"}
    text = "".join(b.text for b in (resp.content if resp else []) if getattr(b, "type", None) == "text")
    return _parse_att(text)


# ── arms 3-4: prompt + OCI package (model writes a script we execute) ─────────

_CODE_PREAMBLE = """

---

You have a Python environment with numpy, pandas, scikit-learn, xgboost, and econml
installed. The dataset is a CSV at:

    {data_path}

with columns `treatment` (0/1), `outcome` (continuous), and covariates `x_*`. Write
ONE self-contained Python script that loads it, estimates the ATT (average treatment
effect on the treated), and prints EXACTLY one JSON object as the FINAL line of stdout
— keys `att_estimate`, `ci_lower`, `ci_upper` (floats) — and nothing after it."""

_METHOD_FREE = """
Use whatever estimation method you judge most appropriate; the choice is yours.

Reply with only one ```python code block and no other prose."""

_METHOD_DIRECTED = """
Use the econML package for double machine learning / AIPW (for example
econml.dml.LinearDML). Put the covariates in the controls (W), with
treatment=`treatment` and outcome=`outcome`, and use the package's built-in inference
for the confidence interval.

Reply with only one ```python code block and no other prose."""


def _extract_python(text: str) -> str | None:
    blocks = _PY_FENCE.findall(text or "")
    return max(blocks, key=len).strip() if blocks else None


def _run_script(code: str, work: Path):
    (work / "script.py").write_text(code)
    try:
        return subprocess.run([sys.executable, str(work / "script.py")], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=_CODE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None


def _parse_stdout_json(text: str) -> dict | None:
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                pass
    return None


def run_oci_package(rec: dict, model: str, directed: bool, work: Path) -> dict:
    """The model writes a script (using the installed causal packages) that we execute;
    directed=True instructs it to use econML/causalML DML/AIPW."""
    work.mkdir(parents=True, exist_ok=True)
    csv_path, _ = _realized_csv(rec)
    prompt = (rec["plan_text"] + _CODE_PREAMBLE.format(data_path=str(csv_path))
              + (_METHOD_DIRECTED if directed else _METHOD_FREE))
    raw = chat(system=_SYSTEM, user=prompt, model=model)
    err = "no python code block"
    for attempt in range(2):
        code = _extract_python(raw)
        if code:
            (work / f"script_{attempt}.py").write_text(code)
            proc = _run_script(code, work)
            if proc is None:
                err = f"timeout after {_CODE_TIMEOUT}s"
            elif proc.returncode != 0:
                err = f"exit {proc.returncode}: {proc.stderr[-400:]}"
            else:
                payload = _parse_stdout_json(proc.stdout)
                if payload and all(k in payload for k in ("att_estimate", "ci_lower", "ci_upper")):
                    try:
                        return {"estimate": float(payload["att_estimate"]),
                                "ci_lower": float(payload["ci_lower"]),
                                "ci_upper": float(payload["ci_upper"])}
                    except Exception:
                        err = "non-numeric JSON"
                else:
                    err = "no valid JSON on the final stdout line"
        if attempt == 0:
            raw = chat(system=_SYSTEM, model=model,
                       user=prompt + f"\n\nYour previous attempt failed: {err}\nFix it; reply "
                       "with ONE ```python block that prints the JSON as the final stdout line.")
    return {"est": None, "error": err}


# ── arms 5-6: scaffolded / scaffolded + critic ───────────────────────────────

def _agent(*cli, timeout=1800) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "oci_agent.agent", *cli],
                          cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)


def _read_estimands(out_dir: Path) -> dict | None:
    iters = sorted(p for p in out_dir.glob("iter_*") if p.is_dir())
    if not iters:
        return None
    rp = iters[-1] / "results.json"
    return json.loads(rp.read_text()).get("estimands") if rp.exists() else None


def run_scaffolded(rec: dict, out_dir: Path, iterations: int, n_jobs: int) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs_dir = out_dir / "specs"; specs_dir.mkdir(exist_ok=True)
    plan_path = out_dir / "plan.md"; plan_path.write_text(rec["plan_text"])
    spec_path = specs_dir / "iter_01.yaml"
    spec_path.write_text(yaml.dump(build_spec(rec, n_jobs)))

    rows = []
    for i in range(1, iterations + 1):
        r = _agent("run", str(spec_path), "--output-dir", str(out_dir), "--skip-actor")
        if r.returncode != 0:
            rows.append({"iter": i, "error": r.stderr[-600:]}); break
        est = _read_estimands(out_dir) or {}
        rows.append({"iter": i, "att": est.get("att")})
        if i == iterations:
            break
        ev = _agent("evaluate", str(out_dir), "--plan", str(plan_path))
        if ev.returncode != 0:
            break
        rv = _agent("revise", str(out_dir), "--specs-dir", str(specs_dir))
        revised = sorted(specs_dir.glob("iter_*.yaml"))
        if rv.returncode != 0 or not revised:
            break
        spec_path = revised[-1]
        # Force the benchmarked ATT: the Critic's overlap remedy is usually to switch
        # the spec to ATO, which has no benchmark on real data. Keep ATT so
        # scaffold+critic stays comparable to scaffold (the Actor's other changes apply).
        _rs = yaml.safe_load(spec_path.read_text())
        _rs["estimate_att"], _rs["estimate_ate"], _rs["estimate_ato"] = True, False, False
        spec_path.write_text(yaml.dump(_rs))

    # Passing filter: judge the final iteration; a run "passes" if the Critic marks the
    # ATT fully_satisfactory or satisfactory_with_caveats (i.e. not not_satisfactory).
    if len(rows) >= 2:
        iters_dirs = sorted(p for p in out_dir.glob("iter_*") if p.is_dir())
        ev = _agent("evaluate", str(out_dir), "--plan", str(plan_path))
        crit = iters_dirs[-1] / "critique.json" if iters_dirs else None
        if ev.returncode == 0 and crit and crit.exists():
            tier = json.loads(crit.read_text()).get("satisfaction", {}).get("att")
            # Record the raw verdict; the plot keeps runs the Critic passed, i.e.
            # fully_satisfactory or satisfactory_with_caveats (caveats don't block).
            rows[-1]["critic_tier"] = tier
            rows[-1]["critic_pass"] = tier is not None and tier != "not_satisfactory"
    return rows


# ── driver ───────────────────────────────────────────────────────────────────

def _emit(sink, rec, arm, s, extra=None):
    row = {"tag": rec["tag"], "control_source": rec["control_source"],
           "scale_a": rec["scale_a"], "arm": arm, "estimand": "att", **s}
    if extra:
        row.update(extra)
    sink.write(json.dumps(row, default=str) + "\n"); sink.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=HERE / "data_acic" / "manifest.json")
    p.add_argument("--out-root", type=Path, default=HERE / "output")
    p.add_argument("--arms", default="prompt_only,prompt_data,oci_free,oci_directed,scaffolded")
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--model", default="claude-sonnet-4-6")
    p.add_argument("--sources", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n-jobs", type=int, default=2)
    args = p.parse_args()

    man = json.loads(args.manifest.read_text())
    if args.sources:
        keep = {s.strip() for s in args.sources.split(",")}
        man = [r for r in man if r["control_source"] in keep]
    if args.limit:
        man = man[:args.limit]
    arms = [a.strip() for a in args.arms.split(",")]
    args.out_root.mkdir(parents=True, exist_ok=True)
    sink = (args.out_root / "results.jsonl").open("a")

    def _prompt_like(arm, fn):
        t0 = time.time()
        try:
            est = fn()
        except Exception as e:
            est = {"est": None, "error": f"{type(e).__name__}: {str(e)[:180]}"}
        s = _score(est, rec["true_att"], a)
        extra = {"runtime_s": round(time.time() - t0, 1)}
        if est.get("error"):
            extra["error"] = est["error"]
        _emit(sink, rec, arm, s, extra)
        msg = (f"est=${s['est_dollars']:,.0f}" if s.get("est_dollars") is not None
               else f"(no estimate: {est.get('error') or 'parse fail'})")
        print(f"  {arm}: {msg}", flush=True)

    for rec in man:
        a = rec["scale_a"]
        print(f"\n=== {rec['tag']} (a={a:.2f}, hidden ${rec['target_dollars']:.0f}) ===", flush=True)
        if "prompt_only" in arms:
            _prompt_like("prompt_only", lambda: run_prompt_only(rec, args.model))
        if "prompt_data" in arms:
            _prompt_like("prompt_data", lambda: run_prompt_data(rec, args.model))
        if "oci_free" in arms:
            _prompt_like("oci_free", lambda: run_oci_package(rec, args.model, False,
                                                             args.out_root / rec["tag"] / "oci_free"))
        if "oci_directed" in arms:
            _prompt_like("oci_directed", lambda: run_oci_package(rec, args.model, True,
                                                                args.out_root / rec["tag"] / "oci_directed"))
        if "scaffolded" in arms:
            t0 = time.time()
            try:
                iters = run_scaffolded(rec, args.out_root / rec["tag"] / "scaffolded",
                                       args.iterations, args.n_jobs)
            except Exception as e:
                iters = [{"iter": 1, "error": f"{type(e).__name__}: {str(e)[:180]}"}]
            for r in iters:
                s = _score(r.get("att"), rec["true_att"], a)
                if s.get("est") is None and "est_dollars" not in s:
                    continue
                extra = {"iter": r["iter"]}
                if r.get("critic_pass") is not None:
                    extra["critic_pass"] = r["critic_pass"]
                if r.get("critic_tier") is not None:
                    extra["critic_tier"] = r["critic_tier"]
                _emit(sink, rec, "scaffolded", s, extra)
            att1 = next((r for r in iters if r["iter"] == 1), {})
            s = _score(att1.get("att"), rec["true_att"], a)
            print(f"  scaffolded iter1 ATT=${s.get('est_dollars', float('nan')):,.0f} "
                  f"[{len(iters)} iters, {time.time()-t0:.0f}s]", flush=True)
    sink.close()
    print(f"\nResults -> {args.out_root / 'results.jsonl'}")


if __name__ == "__main__":
    main()
