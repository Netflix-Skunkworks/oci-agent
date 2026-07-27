# Cross-transport chat helper used by the Actor and Critic.
#
# By default the Anthropic Messages API is used (ANTHROPIC_API_KEY /
# ANTHROPIC_BASE_URL). When OPENAI_BASE_URL is set, requests instead go to an
# OpenAI-compatible `/v1/chat/completions` endpoint — some proxies/gateways
# expose only that surface, not the Anthropic Messages API.
from __future__ import annotations

import json as _json
import os
import urllib.request


def chat(system: str, user: str, model: str, max_tokens: int = 8192) -> str:
    """Run one chat completion and return the assistant's text.

    Transport is selected from the environment:
    - OPENAI_BASE_URL set -> POST {OPENAI_BASE_URL}/chat/completions.
    - otherwise           -> Anthropic Messages API.
    """
    openai_base = os.environ.get("OPENAI_BASE_URL")
    if openai_base:
        url = openai_base.rstrip("/") + "/chat/completions"
        api_key = os.environ.get("OPENAI_API_KEY") or "sk-dummy"
        body = _json.dumps({
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode()
        req = urllib.request.Request(
            url,
            data=body,
            headers={"content-type": "application/json",
                     "authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = _json.loads(resp.read())
        return data["choices"][0]["message"]["content"] or ""

    import anthropic

    # When a base-URL gateway handles authentication, ANTHROPIC_API_KEY may be
    # unset, but the SDK still requires a non-empty key value to send a request.
    client = anthropic.Anthropic(
        api_key=os.environ.get("ANTHROPIC_API_KEY") or "unused-gateway-handles-auth"
    )
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    return next((b.text for b in resp.content if getattr(b, "type", None) == "text"), "")
