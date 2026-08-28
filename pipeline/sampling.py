"""The 27B's own sampling, from its published card.

The card gives two sets and the difference between them is not cosmetic.
Everything here disables thinking, so the instruct set is the one that
applies, and it is the one the seat is NOT served with: the plist carries
the thinking values (temp 1.0, top_p 0.95, presence 0.0). Sent per call,
these win over the server's defaults.

presence_penalty is the line that matters for a job that writes a list.
The card puts it at 1.5 for instruct mode and 0 for thinking mode, and a
run at 0 produced 165 names of which 9% said "marine", 9% "ancient" and 8%
"deep": the model was being served the wrong half of its own card.

Checked against https://huggingface.co/Qwen/Qwen3.8-27B on 2026-08-22.
Re-read the card when the model moves; these are its numbers, not ours.
"""

# Thinking is off in every call this pipeline makes, so this is the set.
INSTRUCT = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}

THINKING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

# Gemma 4 E4B, its own card and nothing borrowed. Three values is all the
# card gives: no min_p, no penalty of either kind, and the same numbers
# whether thinking is on or off, which is why nothing here switches it.
# Checked 2026-08-28 against google/gemma-4-E4B-it and the unsloth QAT GGUF
# page we actually serve; both say "temperature=1.0, top_p=0.95, top_k=64".
# Sending Qwen's instruct set here instead would hand this model a
# temperature of 0.7 and a presence penalty of 1.5 it never asked for.
GEMMA_E4B = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
}

SETS = {"qwen-instruct": INSTRUCT, "qwen-thinking": THINKING,
        "gemma-e4b": GEMMA_E4B}


def body(prompt: str, seed: int, max_tokens: int,
         sampling: str = "qwen-instruct") -> dict:
    """One request, with the named model's own card and thinking off.

    `chat_template_kwargs` is flat and never inside `extra_body`:
    llama-server reads it at the top level and silently drops anything
    nested, and thinking left on spends the whole budget before the answer
    starts. It is sent only to Qwen, whose template reads that key; Gemma
    controls thinking with a token instead, so the key would be a flag
    nothing takes."""
    request = {
        "model": "m",
        "messages": [{"role": "user", "content": prompt}],
        "seed": seed,
        "max_tokens": max_tokens,
        **SETS[sampling],
    }
    if sampling.startswith("qwen"):
        request["chat_template_kwargs"] = {"enable_thinking": False}
    return request
