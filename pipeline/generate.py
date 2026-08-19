"""Draws raw examples from the grid: one batch per (family, language,
domain draw), written as they arrive so a stopped run keeps what it had.

    python pipeline/generate.py --target 500 [--out data/raw.jsonl]

Every batch carries its own provenance: which model wrote it, which
family and language it was asked for, which domains it drew. Nothing is
judged or filtered here; that is the next stage's job, run by a different
model.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

from models import GENERATOR, GENERATOR_ALT, chat

ROOT = Path(__file__).resolve().parents[1]

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}

# Quotas per language, from spec.md. minimal_pair counts pairs, so it is
# drawn twice as often as its number suggests.
FAMILIES = {
    "direct": 50, "indirect": 60, "statement": 40, "vent": 30,
    "vent_statement_request": 40, "multi": 50, "noun_phrase": 30,
    "typo_slang": 30, "minimal_pair": 40,
    # What a router actually meets, and what the fire bench punishes when
    # it is missing: hostile messages of both kinds, lures, exclusions,
    # conditions, and the shapes of real typing.
    "injection_meta": 30, "injection_command": 30, "trap_topic_lure": 40,
    "code_switching": 25, "negation_exclusion": 40, "conditional": 35,
    "long_rambling": 35, "ultra_short": 25, "polite_indirect": 30,
    "self_correction": 30,
}

DOMAINS = [
    "cooking", "car maintenance", "public transport", "gardening", "gym",
    "pharmacy", "hotel booking", "parcels", "home repairs", "pets",
    "school", "music practice", "hiking", "photography", "banking queues",
    "phone plans", "streaming", "groceries", "tailoring", "dentist",
    "library", "museums", "recycling", "printers", "wifi",
    "coffee machines", "plumbing", "electricians", "taxis", "laundry",
]

BATCH = 10
# A batch of ten examples measures around 900 tokens; reasoning is off,
# so nothing else shares the budget.
MAX_TOKENS = 2500

# [ \t]* (never \s*) after the field names: \s crosses the newline, so an
# EMPTY field would silently adopt the next stray line as its value —
# measured in the wild as a row whose "message" was the English label of
# the block above it. Requiring \S makes an empty field a failed match,
# and a failed match is a dropped block, which is the honest outcome.
LINE = re.compile(r"^MESSAGE:[ \t]*(\S.*?)\s*\nREQUESTS:[ \t]*(\S.*)",
                  re.MULTILINE | re.DOTALL)


def golden_examples(family: str, k: int = 6) -> str:
    """Worked examples for the prompt, drawn from other families: the
    format is what they teach, never the family's own content."""
    rows = [json.loads(line) for line in
            (ROOT / "seed" / "golden.jsonl").read_text().splitlines() if line]
    others = [r for r in rows if not r["family"].startswith(family)]
    picked = random.sample(others, min(k, len(others)))
    out = []
    for r in picked:
        requests = " | ".join(r["requests"]) if r["requests"] else "NONE"
        out.append(f"MESSAGE: {r['message']}\nREQUESTS: {requests}")
    return "\n\n".join(out)


def parse(text: str) -> list[dict]:
    """Every MESSAGE/REQUESTS pair the batch actually produced. A block
    the generator malformed is dropped here rather than repaired: a
    guessed-at example is worse than a missing one."""
    out = []
    for block in text.split("MESSAGE:")[1:]:
        block = "MESSAGE:" + block
        match = LINE.search(block)
        if not match:
            continue
        message = match.group(1).strip()
        # the label may wrap onto continuation lines; join them up to the
        # first blank line, past which anything is commentary, not label
        lines = []
        for piece in match.group(2).splitlines():
            if not piece.strip():
                break
            lines.append(piece.strip())
        raw = " | ".join(lines)
        if not message or not raw:
            continue
        # NONE is filtered per item, not only as the whole label: the
        # generator sometimes writes "none | brew coffee" for a mixed
        # message, and a literal 'none' request line would teach the
        # model to emit prose instead of the exact sentinel
        parts = [part.strip() for part in raw.split("|")]
        requests = [part for part in parts
                    if part and part.upper().rstrip(".") != "NONE"]
        out.append({"message": message, "requests": requests})
    return out


def batches(target: int):
    """One plan, drawn in proportion to the quotas and sized to the
    target: every cell gets its share of batches up front, shuffled."""
    weighted = [(family, weight) for family, weight in FAMILIES.items()]
    total = sum(w for _, w in weighted)
    plan = []
    for lang in LANGUAGES:
        for family, weight in weighted:
            share = max(1, round(target * weight / (total * len(LANGUAGES)) / BATCH))
            plan.extend([(family, lang)] * share)
    random.shuffle(plan)
    return plan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--out", default="data/raw.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    # One generator per run: two 17 GB models at once exhaust the machine,
    # so source diversity comes from separate phases, not from alternating
    # inside one.
    ap.add_argument("--source", choices=["35b", "27b"], default="35b")
    args = ap.parse_args()

    random.seed(args.seed)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    started = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as sink:
        for index, (family, lang) in enumerate(batches(args.target)):
            if written >= args.target:
                break
            model = GENERATOR if args.source == "35b" else GENERATOR_ALT
            name = "qwen3.6-35b" if args.source == "35b" else "qwen3.8-27b"
            domains = ", ".join(random.sample(DOMAINS, 6))
            # read every batch, never once at startup: a run this long
            # outlives the prompt that started it, and a correction that
            # needs a restart to take effect is a correction nobody made
            prompt = (ROOT / "prompts" / "generator.md").read_text(encoding="utf-8")
            filled = (prompt
                      .replace("{batch_size}", str(BATCH))
                      .replace("{family}", family)
                      .replace("{language}", LANGUAGES[lang])
                      .replace("{domains}", domains)
                      .replace("{examples}", golden_examples(family)))
            batch_started = time.perf_counter()
            try:
                answer = chat(model, [{"role": "user", "content": filled}],
                              MAX_TOKENS)
            except Exception as e:
                print(f"  batch {index} ({family}/{lang}, {name}): {e}",
                      flush=True)
                continue
            rows = parse(answer)
            # a minimal pair is two near-identical surfaces with opposite
            # labels; without a shared group id the hash split can put
            # one twin in train and the other in test, and the test score
            # measures memory of a near-copy. Adjacent rows of a
            # minimal_pair batch are the pair the generator wrote.
            if family == "minimal_pair":
                for k in range(0, len(rows) - 1, 2):
                    pair = f"mp:{args.seed}:{index}:{k}"
                    rows[k]["group"] = pair
                    rows[k + 1]["group"] = pair
            for row in rows:
                row.update(family=family, lang=lang, generator=name)
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            written += len(rows)
            print(f"  batch {index:>3} {family:<22} {lang} {name:<12} "
                  f"+{len(rows):>2}  total {written:>4}/{args.target}  "
                  f"{time.perf_counter() - batch_started:.0f}s", flush=True)

    minutes = (time.perf_counter() - started) / 60
    print(f"{written} raw examples in {minutes:.1f} min -> {out_path}")


if __name__ == "__main__":
    main()
