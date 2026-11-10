"""How the runtime calls Gemini for its programs: directly (chefbot.runtime.models, with GEMINI_API_KEY and a ledger:
the robot, or your own runs), or through a model proxy whoever runs you provides (AGENT_MODEL_PROXY=URL: a lab that
keeps its key to itself; it meters and caps the calls on its side).

    gemini = local(ledger)  or  proxy(url)     gemini(model, prompt, images, max_output_tokens, thinking_budget,
                                               response_schema, temperature, usd_left, tag) -> {"text", "cost_usd", ...}
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request

import numpy as np


def local(ledger):
    from chefbot.runtime import models as M

    def gemini(model, prompt, images, max_output_tokens, thinking_budget, response_schema, temperature, usd_left, tag):
        return M.gemini(model, prompt, images, max_output_tokens, thinking_budget, response_schema, temperature, ledger, usd_left, tag)

    return gemini


def _npy(a) -> str:
    b = io.BytesIO()
    np.save(b, np.asarray(a))
    return base64.b64encode(b.getvalue()).decode()


def proxy(url: str):
    def gemini(model, prompt, images, max_output_tokens, thinking_budget, response_schema, temperature, usd_left, tag):
        body = {"model": model, "prompt": prompt, "images": [_npy(i) for i in images or []], "max_output_tokens": max_output_tokens,
                "thinking_budget": thinking_budget, "response_schema": response_schema, "temperature": temperature,
                "usd_left": usd_left, "tag": tag}  # fmt: skip
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
        if "error" in out and "text" not in out:
            raise RuntimeError(out["error"])
        return out

    return gemini


def from_env():
    """The proxy named by AGENT_MODEL_PROXY, if any."""
    url = os.environ.get("AGENT_MODEL_PROXY")
    return proxy(url) if url else None
