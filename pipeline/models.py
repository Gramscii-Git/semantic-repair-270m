"""The local models this pipeline talks to, each at its own published
preset, and the one call helper they share.

Sampling comes from each model's own card. The departures are deliberate
and measured, never taste:

- reasoning is off everywhere. Under their native templates both the
  generator and the judge reason into `reasoning_content`, which costs
  25x on the judge (41s per example against 1.7s) and 30x on the dense
  generator, for verdicts and examples that measured no better. What the
  judge decides is a two-word verdict against explicit rules, not a
  problem to solve.
- the judge decodes greedily, so a verdict does not change between runs.
- every key a card does not name is sent explicitly, to neutralize
  llama-server's own defaults (top_k 40, min_p 0.05), which would apply
  in silence otherwise.

Generation and judging run as separate phases, never at once: two 17 GB
models plus a 9 GB judge exhaust the machine and llama-server answers 500
with a compute error rather than queueing.
"""

import httpx

# Qwen3.6-35B-A3B, non-thinking preset from its card. Mixture of experts,
# so ~3B active: 19s for a batch of ten examples against the dense 27B's
# 587s with reasoning on.
GENERATOR = {
    "url": "http://127.0.0.1:8017",
    "sampling": {
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 1.5, "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}

# Qwen3.8-27B, instruct (non-thinking) preset from its card. The second
# source, run in its own phase so a single generator's habits do not
# become the dataset's shape. Its server is NOT kept running: start it on
# :9225 before any --source 27b run, or every batch fails on connection.
GENERATOR_ALT = {
    "url": "http://127.0.0.1:9225",
    "sampling": {
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 1.5, "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}

# Gemma-4-31B QAT, its card's preset made greedy, reasoning off. Never the
# model that generated the example it audits.
JUDGE = {
    "url": "http://127.0.0.1:8020",
    "sampling": {
        "temperature": 0.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0,
        "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}


def chat(model: dict, messages: list[dict], max_tokens: int) -> str:
    with httpx.Client(base_url=model["url"], timeout=1800) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "m", "messages": messages,
                "max_tokens": max_tokens, **model["sampling"],
            },
        )
        response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"] or ""
