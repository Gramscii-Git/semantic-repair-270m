"""Materialises the local training copy of the base model.

    python train/prepare_model.py

Idempotent; run before any mlx training (the dry run and the real SFT
both call it). It does three things and proves each one:

1. Downloads unsloth/gemma-3-270m into train/model (skips what exists).

2. Injects an IDENTITY chat template. The upstream base repo carries no
   template at all, and mlx-lm's prompt/completion loader calls
   apply_chat_template unconditionally — without one, training crashes
   on the first batch. The obvious fix, pasting gemma's standard
   template, would be worse than the crash: it would silently wrap
   every example in <start_of_turn> turns while serving sends the raw
   "Language: message\\n=>\\n" prompt — training one surface and
   serving another. The identity template concatenates message contents
   verbatim: BOS, prompt, completion, EOS, nothing else. llama.cpp adds
   BOS to raw /completion prompts, so BOS belongs in training too; EOS
   after the assistant turn is what teaches the model to stop.

3. Self-test, by execution, on real rendered rows when train/data
   exists: (a) the template's full render is byte-identical to
   prompt + completion + EOS; (b) the prefix render that mask_prompt
   uses (messages[:-1], add_generation_prompt=True) is byte-identical
   to the prompt alone; (c) the tokenised prefix is a strict prefix of
   the tokenised full sequence, so the mask boundary cuts between
   tokens, never through one. Any failure exits non-zero: a training
   run on an unproven format is the defect this script exists to
   prevent.
"""

import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "train" / "model"
REPO = "unsloth/gemma-3-270m"

# {{ bos_token }} is explicit because apply_chat_template tokenises with
# add_special_tokens=False: a template carries its own specials or none.
TEMPLATE = (
    "{{ bos_token }}"
    "{% for m in messages %}"
    "{{ m['content'] }}"
    "{% if m['role'] == 'assistant' %}{{ eos_token }}{% endif %}"
    "{% endfor %}"
)


def samples() -> list[tuple[str, str]]:
    """Real rendered rows if the render has run, plus fixed adversarial
    ones (accents, digits, a marker-shaped completion)."""
    fixed = [
        ("Italian: uffa che coda, prenotami il tagliando per giovedì\n=>\n",
         "book the car service for Thursday"),
        ("German: wie spät ist es in Tokio?\n=>\n", "NO_REQUEST"),
        ("French: réserve 2 places à 19h30\n=>\n",
         "book 2 seats at 7:30 pm\nfind a nearby restaurant"),
    ]
    train = ROOT / "train" / "data" / "train.jsonl"
    if train.exists():
        for line in train.read_text(encoding="utf-8").splitlines()[:25]:
            row = json.loads(line)
            fixed.append((row["prompt"], row["completion"]))
    return fixed


def main() -> None:
    snapshot_download(REPO, local_dir=MODEL_DIR)
    print(f"model present: {MODEL_DIR}")

    config_path = MODEL_DIR / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["chat_template"] = TEMPLATE
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print("identity chat template injected")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    def ids_of(value) -> list[int]:
        # transformers has returned a list, a BatchEncoding and an
        # Encoding from apply_chat_template across versions; the test
        # must compare token ids, not whatever wrapper is in fashion.
        if hasattr(value, "ids"):
            return list(value.ids)
        if hasattr(value, "input_ids"):
            return list(value.input_ids)
        return list(value)

    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    failures = 0
    for prompt, completion in samples():
        messages = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion}]
        full = tokenizer.apply_chat_template(messages, tokenize=False)
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True)
        expected = (tokenizer.bos_token + prompt + completion
                    + tokenizer.eos_token)
        if full != expected:
            print(f"FAIL render: {full!r} != {expected!r}")
            failures += 1
        if prefix != tokenizer.bos_token + prompt:
            print(f"FAIL prefix: {prefix!r}")
            failures += 1
        full_ids = ids_of(tokenizer.apply_chat_template(
            messages, tokenize=True))
        prefix_ids = ids_of(tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True))
        if full_ids[:len(prefix_ids)] != prefix_ids:
            print(f"FAIL mask boundary splits a token: {prompt!r}")
            failures += 1
        if full_ids.count(bos) != 1 or full_ids[0] != bos:
            print(f"FAIL BOS count/position: {full_ids[:3]}")
            failures += 1
        if full_ids[-1] != eos:
            print(f"FAIL missing final EOS: {full_ids[-3:]}")
            failures += 1
    if failures:
        print(f"prepare_model: {failures} failures")
        sys.exit(1)
    print(f"self-test PASS on {len(samples())} samples: rendered surface "
          "== served surface, mask cuts between tokens")


if __name__ == "__main__":
    main()
