# Drafts an analysis spec from a plan, validates it, and revises it from critic suggestions.
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ._llm import chat


_DRAFT_SYSTEM = """\
You are an expert observational causal inference (OCI) analyst.

You will receive a pre-analysis plan (markdown). Invoke the writing-specs skill
to draft an analysis spec.

Return a YAML code block containing the spec, followed by a brief notes
paragraph. The spec must include `analysis_notebook` pointing at an .ipynb
file in the notebooks/ directory. For ACIC evals use the eval field set
(acic_treatment, acic_response, ...); for general analyses use data_path,
treatment, outcome.

YAML key conventions:
- All top-level spec keys MUST be lowercase: `covariates`, `estimate_ate`,
  `estimate_att`, `estimate_ato`, `ato_threshold`, `augment_continuous_covariates`,
  `seed`, `acic_treatment`, `acic_response`, `analysis_notebook`, etc.
- Plans and prose may refer to the corresponding Python variables in UPPERCASE
  (e.g. "set COVARIATES to all x_* columns") because the runner uppercases each
  spec key when injecting it into the notebook's configuration cell. Do NOT
  copy that uppercase into the YAML keys themselves.
"""

_REVISE_SYSTEM = """\
You are an expert observational causal inference (OCI) analyst.

You will receive the previous analysis spec (YAML), the critic's report, and
the critic's suggested spec changes. Invoke the writing-specs skill to apply
the suggestions and produce a revised spec.

Return a YAML code block containing the new spec, followed by a brief notes
paragraph explaining what changed and why.
"""


@dataclass
class ActorResult:
    spec: dict[str, Any]
    notes: str = ""


class Actor:
    def __init__(self, model: str = "claude-sonnet-4-6"):
        # Model calls go through oci_agent._llm.chat, which selects the Anthropic
        # Messages API or an OpenAI-compatible endpoint (OPENAI_BASE_URL) from
        # the environment — the caller controls auth and transport.
        self.model = model
        self.last_interaction: dict | None = None

    def draft(self, plan_text: str) -> ActorResult:
        return self._call(_DRAFT_SYSTEM, f"## Pre-analysis Plan\n\n{plan_text}")

    def revise(self, prev_spec_text: str, critic_report: str, critic_suggestions: list[str]) -> ActorResult:
        suggestions_md = "\n".join(f"- {s}" for s in critic_suggestions) or "(none)"
        user_content = (
            f"## Previous Spec\n\n```yaml\n{prev_spec_text}\n```\n\n---\n\n"
            f"## Critic Suggestions\n\n{suggestions_md}\n\n---\n\n"
            f"## Critic Report\n\n{critic_report[:20_000]}"
        )
        return self._call(_REVISE_SYSTEM, user_content)

    def propose(self, spec: dict[str, Any]) -> ActorResult:
        """Programmatic validation against the writing-specs Validation rules."""
        covariates = spec.get("covariates") or []
        if not covariates:
            raise ValueError("Validation failed: `covariates` is empty.")
        nb = spec.get("analysis_notebook")
        if not nb:
            raise ValueError("Validation failed: `analysis_notebook` missing.")
        if not Path(nb).exists():
            raise ValueError(f"Validation failed: notebook not found: {nb}")

        # HTE notebook: estimates a within-group CATE contrast (no ATE/ATT/ATO
        # estimand toggles). Validate the treatment/outcome/contrast contract instead.
        if str(nb).endswith("econml-hte.ipynb"):
            treatment = spec.get("treatment")
            outcome = spec.get("outcome")
            if not treatment or not outcome:
                raise ValueError("Validation failed: `treatment` and `outcome` are required.")
            clash = [c for c in (treatment, outcome) if c in covariates]
            if clash:
                raise ValueError(
                    f"Validation failed: treatment/outcome columns listed in covariates: {clash}."
                )
            contrast = spec.get("contrast_covariate")
            if not contrast:
                raise ValueError("Validation failed: `contrast_covariate` is empty.")
            group = spec.get("group_column")
            if not group:
                raise ValueError("Validation failed: `group_column` is empty.")
            return ActorResult(
                spec=spec,
                notes=(
                    f"Validated HTE spec ({len(covariates)} covariates, "
                    f"contrast `{contrast}` within `{group}`, notebook {nb})."
                ),
            )

        # PLM notebook: estimates treatment coefficient(s) theta, so it has no
        # ATE/ATT/ATO estimand toggles. Validate the theta contract instead.
        if str(nb).endswith("plm.ipynb"):
            treatments = spec.get("treatments") or (
                [spec["treatment"]] if spec.get("treatment") else []
            )
            if not treatments:
                raise ValueError("Validation failed: `treatments` is empty.")
            outcome = spec.get("outcome")
            clash = [c for c in (*treatments, outcome) if c and c in covariates]
            if clash:
                raise ValueError(
                    f"Validation failed: treatment/outcome columns listed in covariates: {clash}."
                )
            return ActorResult(
                spec=spec,
                notes=(
                    f"Validated PLM spec ({len(covariates)} covariates, "
                    f"{len(treatments)} treatment(s), notebook {nb})."
                ),
            )

        treatment = spec.get("treatment")
        outcome = spec.get("outcome")
        if treatment and treatment in covariates:
            raise ValueError(f"Validation failed: treatment `{treatment}` listed in covariates.")
        if outcome and outcome in covariates:
            raise ValueError(f"Validation failed: outcome `{outcome}` listed in covariates.")
        if not any(spec.get(k) for k in ("estimate_ate", "estimate_att", "estimate_ato")):
            raise ValueError("Validation failed: at least one estimand toggle must be true.")
        ato = spec.get("ato_threshold")
        if ato is not None and not (0 < ato < 0.5):
            raise ValueError(f"Validation failed: ato_threshold {ato} not in (0, 0.5).")
        return ActorResult(spec=spec, notes=f"Validated spec ({len(covariates)} covariates, notebook {nb}).")

    def _call(self, system: str, user_content: str) -> ActorResult:
        raw = chat(system, user_content, self.model, max_tokens=8192)
        self.last_interaction = {
            "system": system[:500] + "..." if len(system) > 500 else system,
            "user_content": user_content[:3000] + "..." if len(user_content) > 3000 else user_content,
            "response": raw,
            "model": self.model,
        }
        return _parse_actor_response(raw)


def _parse_actor_response(text: str) -> ActorResult:
    m = re.search(r"```yaml\s*(.*?)\s*```", text, re.DOTALL)
    if not m:
        raise ValueError("Actor response did not contain a YAML code block.")
    spec = yaml.safe_load(m.group(1))
    if isinstance(spec, dict):
        # The notebook contract uses lowercase YAML keys; the runner uppercases
        # them on injection. Models occasionally echo the plan's UPPERCASE
        # variable names back into the YAML keys, so normalize here.
        spec = {k.lower() if isinstance(k, str) else k: v for k, v in spec.items()}
    notes = re.sub(r"```yaml\s*.*?\s*```", "", text, flags=re.DOTALL).strip()
    return ActorResult(spec=spec, notes=notes)
