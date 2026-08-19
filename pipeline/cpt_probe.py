"""Decides whether continued pretraining is needed, before any SFT.

    uv run --with mlx-lm --with httpx python pipeline/cpt_probe.py

The base model's grip on each language is measured where it is most
comparable: MASSIVE's parallel sentences, the same content in all five
languages, so a perplexity gap is a language gap and not a content gap.

The criterion, fixed before the numbers exist: a language whose mean
negative log-likelihood per token exceeds English by more than 1.6x has a
real grip problem, and earns a continued-pretraining pass on raw text in
that language before the SFT (the documented sequence for new languages).
Between 1.3x and 1.6x is a watch flag: SFT first, CPT only if the gate's
per-language split confirms. Below 1.3x, no CPT.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx
from mlx_lm import load

from harvest import utterances

MODEL = "unsloth/gemma-3-270m"
PER_LANGUAGE = 60


def mean_nll(model, tokenizer, texts: list[str]) -> float:
    total, count = 0.0, 0
    for text in texts:
        tokens = tokenizer.encode(text)
        if len(tokens) < 2:
            continue
        inputs = mx.array(tokens)[None, :-1]
        targets = mx.array(tokens)[None, 1:]
        logits = model(inputs)
        logprobs = mx.take_along_axis(
            logits - mx.logsumexp(logits, axis=-1, keepdims=True),
            targets[..., None], axis=-1)
        total += float(-logprobs.sum())
        count += targets.size
    return total / max(count, 1)


def main() -> None:
    import random
    random.seed(7)
    model, tokenizer = load(MODEL)
    scores = {}
    for lang in ("en", "it", "fr", "de", "es"):
        texts = [u["text"] for u in utterances(lang, PER_LANGUAGE)]
        scores[lang] = mean_nll(model, tokenizer, texts)
        print(f"  {lang}: nll/token {scores[lang]:.3f}", flush=True)
    base = scores["en"]
    print("\nratio to English (CPT if > 1.6, watch if > 1.3):")
    for lang, s in scores.items():
        ratio = s / base
        verdict = "CPT" if ratio > 1.6 else ("watch" if ratio > 1.3 else "ok")
        print(f"  {lang}: {ratio:.2f}x  {verdict}")


if __name__ == "__main__":
    main()
