"""The local model this pipeline talks to, at its published preset, and
the one call helper every script shares.

Since 2026-08-25 there is ONE model on the machine for generating and
judging: Qwen3.8-27B on :8021. The 35B generator (:8017, removed
2026-08-23) and the Gemma-4-31B judge (:8020, removed 2026-08-25) are
gone, and with them the rule "the judge is never the generator" — it
cannot hold with a single model. What still separates the two roles:

- the judge decodes greedily (temperature 0, seeded), so a verdict does
  not change between runs, while the generator samples at its card's
  instruct preset;
- the judge reads explicit rules and answers a two-word verdict; the
  newer seats (dates) add a deterministic gate in front of it, so the
  model only decides what the rules cannot.

Reasoning is off everywhere: under its native template the 27B reasons
into `reasoning_content`, which costs 30x for verdicts and examples that
measured no better. Every key the card does not name is sent explicitly,
to neutralize llama-server's own defaults (top_k 40, min_p 0.05), which
would apply in silence otherwise. The plist serves the THINKING half of
the card; the INSTRUCT half below is what applies once thinking is off
(see `sampling.py` for why presence_penalty 1.5 matters).

The names GENERATOR, GENERATOR_ALT and JUDGE are kept because five
scripts import them; all three resolve to the same server.
"""

import httpx

_URL = "http://127.0.0.1:8021"

# Qwen3.8-27B, instruct (non-thinking) preset from its card.
GENERATOR = {
    "url": _URL,
    "sampling": {
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 1.5, "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}

# Formerly the second source; now the same model. `--source 27b` and
# `--source 35b` produce the same thing.
GENERATOR_ALT = GENERATOR

# The same 27B, made greedy so verdicts are reproducible.
JUDGE = {
    "url": _URL,
    "sampling": {
        "temperature": 0.0, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 1.5, "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}


def chat(model: dict, messages: list[dict], max_tokens: int,
         timeout: float = 1800) -> str:
    """One call, no retry: the CALLER decides what a failure means.

    Callers that must never lose work (judge, relabel) pass a short
    timeout so a wedged server surfaces in minutes, and retry the same
    batch themselves; advancing past a transport error is their bug to
    avoid, not this helper's job to hide.
    """
    with httpx.Client(base_url=model["url"], timeout=timeout) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "m", "messages": messages,
                "max_tokens": max_tokens, **model["sampling"],
            },
        )
        response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"] or ""
