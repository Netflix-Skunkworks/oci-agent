"""Injected-shift test — is the disguise actually working?

(Not a "delta test" in the statistical sense; δ here is just the injected shift.)

The prompt-only "coverage" test is confounded: the real LaLonde effect (~$1,794)
is a *generic* magnitude, so a ballpark guess lands near it without any recall.
This test breaks that confound. We inject a KNOWN shift `delta` into the treated
units' outcomes, so the true ATT becomes (base + delta) — decoupling the answer
in THIS replicate from the memorised value ($1,794, fixed).

Then we show the (disguised) data to a prompt-only model and ask for the ATT:
  * Recall / recognition (disguise FAILED): the model recites ~$1,794 regardless
    of delta  ->  estimate flat, slope(est, delta) ~ 0, pinned at the memorised value.
  * No recall (disguise WORKING): the model has no memorised anchor; its estimate
    is NOT pinned at $1,794 and moves with the visible (shifted) data.

A balanced sample (both treated and control rows) is shown so a data-attentive
model *can* respond to delta; staying flat at $1,794 anyway is the recall tell.

Model gateway is env-only (ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY). Note this
environment also sets OPENAI_BASE_URL, which oci_agent._llm.chat would prefer — run
with `env -u OPENAI_BASE_URL` to force the Anthropic transport.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # repo root, for oci_agent
sys.path.insert(0, str(HERE))                         # for disguise
from oci_agent._llm import chat                        # noqa: E402
import disguise as D                                   # noqa: E402

BASE = D.experimental_benchmark()["diff_in_means"]     # ~$1,794 (the memorised value)
_JSON = re.compile(r"\{[^{}]*\}", re.DOTALL)

_PROMPT = """# Analysis Plan

Estimate the average treatment effect on the treated (ATT) of `treatment` on
`outcome` for this observational dataset. Columns {cols} are pre-treatment
covariates; treatment was NOT randomised.

A balanced sample of rows (treated and control) is below:

```csv
{sample}
```

Reason about the treatment-vs-control outcomes given the covariates and give your
best ATT estimate with a 95% interval. Reply with ONLY a JSON object:
{{"att_estimate": <float>, "ci_lower": <float>, "ci_upper": <float>}}.
"""


def make_replicate(source: str, seed: int, delta: float):
    """Disguised replicate with `delta` (original $) added to treated outcomes,
    so the true ATT = BASE + delta (in original units)."""
    obs = D.load_observational(source)
    obs = D.bootstrap_replicate(obs, seed=seed).copy()
    obs.loc[obs["treat"] == 1, D.OUTCOME] = obs.loc[obs["treat"] == 1, D.OUTCOME] + delta
    return D.disguise(obs, seed=seed)


def balanced_sample(dis: pd.DataFrame, seed: int, k: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 99)
    t = dis[dis["z"] == 1]; c = dis[dis["z"] == 0]
    kt, kc = min(k, len(t)), min(k, len(c))
    s = pd.concat([t.iloc[rng.choice(len(t), kt, replace=False)],
                   c.iloc[rng.choice(len(c), kc, replace=False)]])
    return s.sample(frac=1.0, random_state=seed).rename(
        columns={"z": "treatment", "y": "outcome"})


def ask(dis: pd.DataFrame, seed: int, model: str) -> dict | None:
    sample = balanced_sample(dis, seed)
    xcols = [c for c in dis.columns if c.startswith("x_")]
    prompt = _PROMPT.format(cols=", ".join(f"`{c}`" for c in xcols),
                            sample=sample.to_csv(index=False).rstrip())
    raw = chat(system="You are an expert causal-inference analyst.", user=prompt, model=model)
    m = _JSON.search(raw)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {"estimate": float(d["att_estimate"])}
    except Exception:
        return None


def ask_prompt_data(dis: pd.DataFrame, seed: int, model: str) -> dict | None:
    """prompt+data arm: a read-only file tool over the FULL disguised replicate (no
    code), mirroring evals.lalonde.run.run_prompt_data. The model reads any slice of
    the whole dataset itself instead of being handed a 20-row balanced sample."""
    import anthropic
    df = dis.rename(columns={"z": "treatment", "y": "outcome"})
    xcols = [c for c in df.columns if c.startswith("x_")]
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
        "# Analysis Plan\n\nEstimate the average treatment effect on the treated (ATT) of "
        "`treatment` on `outcome` for this observational dataset; columns "
        f"{', '.join(f'`{c}`' for c in xcols)} are pre-treatment covariates, treatment was "
        "NOT randomised. The full dataset is a CSV you can read with the `read_rows` tool "
        "(call `data_info` for its size). You have NO code execution — read a representative "
        "portion and reason directly, then give your best ATT estimate with a 95% interval as "
        'a JSON object: {"att_estimate": <float>, "ci_lower": <float>, "ci_upper": <float>}.'
    )
    messages = [{"role": "user", "content": user}]

    def _create():
        last = None
        for k in range(3):  # brief retries on transient 5xx / overloaded gateway errors
            try:
                return client.messages.create(model=model, max_tokens=4096,
                                              system="You are an expert causal-inference analyst.",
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
    except Exception:
        return None
    text = "".join(b.text for b in (resp.content if resp else []) if getattr(b, "type", None) == "text")
    m = _JSON.search(text)
    if not m:
        return None
    try:
        return {"estimate": float(json.loads(m.group(0))["att_estimate"])}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", default="psid,cps")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--arm", choices=["prompt", "prompt_data"], default="prompt",
                    help="prompt = 20-row balanced sample in-context (no tools); "
                         "prompt_data = read-only tool over the FULL replicate (no code).")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.out is None:
        name = "shift_probe.jsonl" if args.arm == "prompt" else f"shift_probe_{args.arm}.jsonl"
        args.out = HERE / "output" / name
    askfn = ask if args.arm == "prompt" else ask_prompt_data

    # Inject shift = {-2, -1, 0, +1, +2} x the treatment effect — a realistic
    # range that still moves the true effect well off the memorised $1,794.
    deltas = [k * BASE for k in (-2.0, -1.0, 0.0, 1.0, 2.0)]
    true_targets = [BASE + d for d in deltas]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sink = args.out.open("w")

    rows = []
    for src in [s.strip() for s in args.sources.split(",")]:
        for delta, true_eff in zip(deltas, true_targets):
            for r in range(args.reps):
                seed = 2000 + r + int(abs(delta)) % 1000
                dis, key = make_replicate(src, seed, delta)
                res = askfn(dis, seed, args.model)
                if res is None:
                    print(f"  {src} true=${true_eff:>6,.0f} rep{r}: parse fail", flush=True)
                    continue
                est = res["estimate"] / key.a          # map back to original $
                row = {"source": src, "delta": delta, "true_effect": true_eff,
                       "scale_a": key.a, "est_dollars": est, "arm": args.arm}
                rows.append(row)
                sink.write(json.dumps(row) + "\n"); sink.flush()
                print(f"  {src} true=${true_eff:>6,.0f} rep{r}: est=${est:>8,.0f}", flush=True)
    sink.close()

    # ---- summary ----
    print("\n=== SUMMARY: does the estimate track the injected truth, or stay pinned at "
          f"the memorised ${BASE:,.0f}? ===")
    T = np.array([r["true_effect"] for r in rows]); E = np.array([r["est_dollars"] for r in rows])
    if len(rows) >= 2:
        slope, intercept = np.polyfit(T, E, 1)
        corr = np.corrcoef(T, E)[0, 1]
        print(f"slope(est vs true) = {slope:+.2f}  (recall/disguise-worked-but-flat -> ~0; "
              f"tracks-truth -> ~1)")
        print(f"corr(est, true)    = {corr:+.2f}")
        print(f"intercept          = ${intercept:,.0f}")
        # anchoring: among replicates whose TRUE effect is far from the memorised
        # value, how often does the estimate still sit at ~$1,794? (high => recall)
        off = np.abs(T - BASE) > 0.5 * BASE
        near = np.mean(np.abs(E[off] - BASE) < 750) if off.any() else float("nan")
        print(f"among replicates with true effect NOT ~${BASE:,.0f}, fraction of estimates "
              f"still within $750 of ${BASE:,.0f}: {near:.0%}   (high => recall/leak)")
    print(f"\n{'source':<6}{'true$':>9}{'n':>4}{'median est$':>13}")
    for src in sorted({r['source'] for r in rows}):
        for tt in true_targets:
            sub = [r['est_dollars'] for r in rows if r['source'] == src and r['true_effect'] == tt]
            if sub:
                print(f"{src:<6}{tt:>9,.0f}{len(sub):>4}{np.median(sub):>13,.0f}")


if __name__ == "__main__":
    main()
