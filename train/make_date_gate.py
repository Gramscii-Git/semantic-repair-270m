"""Questions for the date gate, written by the 27B and kept only if they
hold up.

Forty questions could not tell a good checkpoint from a lucky one: the
survival score swung between 21 and 33 across twenty-three checkpoints of
one run, with no trend, and one question is worth two and a half points.
This writes enough of them that a difference means something.

    uv run --with httpx python train/make_date_gate.py --want 500

Nothing the model writes is trusted. Each row has to say WHICH phrase
carries the date, and that phrase has to appear in the question verbatim —
checked here, by the same comparison the gate uses. A row that fails is
dropped rather than repaired: the seat is cheap and a repaired row is a
row nobody wrote.
"""

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

JUDGE = "http://127.0.0.1:8021/v1/chat/completions"

# The card's INSTRUCT set, which is what thinking-off requires. Sent in the
# body, where it beats the server's own defaults.
INSTRUCT = {
    "temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
    "presence_penalty": 1.5, "repetition_penalty": 1.0,
}

LANGUAGES = {
    "it": "Italian", "en": "English", "fr": "French",
    "de": "German", "es": "Spanish",
}

# The shapes a date takes in a question. Asked for one at a time, because
# a single prompt asking for "varied" questions returns the same three.
FAMILIES = [
    "a weekday in the past, like 'last Tuesday'",
    "a named holiday, like Easter or Christmas",
    "a month by name",
    "yesterday, today or tomorrow",
    "a period like 'last week', 'last month', 'this year'",
    "an explicit day and month, like '18 July'",
    "a range between two days or two months",
    "a phrase that bounds and orders at once, like 'the last meeting "
    "before Easter'",
]

ASK = """You write questions for a benchmark. Nothing else.

Write {count} questions in {language}, each one asking about something a
small business keeps records of: invoices, meetings, notes, documents,
sales, deliveries, staff.

Every question must carry a date expression of this kind: {family}.

For each question, also name the exact substring that carries the date,
copied CHARACTER FOR CHARACTER from the question you just wrote, and one
other date expression in the same language that a careless rewrite might
put in its place.

One question per line, three fields separated by ` | `, nothing else:

question | the exact date substring | a plausible wrong substitution

No numbering, no heading, no blank lines, no explanation."""


def flattened(text: str) -> str:
    """Case and accents removed, as the gate compares."""
    lowered = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in lowered if unicodedata.category(c) != "Mn")


def asked(client: httpx.Client, language: str, family: str, count: int) -> list[dict]:
    """One batch, parsed and checked. A line that does not hold up is
    dropped where it is found rather than counted and fixed later."""
    reply = client.post(JUDGE, json={
        "model": "m",
        "messages": [{"role": "user", "content": ASK.format(
            count=count, language=language, family=family)}],
        "max_tokens": 1600,
        **INSTRUCT,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    reply.raise_for_status()
    said = reply.json()["choices"][0]["message"]["content"] or ""
    rows = []
    for line in said.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3 or not all(parts):
            continue
        question, phrase, wrong = parts
        # The phrase has to be IN the question. A model naming a date it
        # did not write is a gate row that can never pass, and it would
        # count as a failure against every model ever measured on it.
        if flattened(phrase) not in flattened(question):
            continue
        if len(phrase) < 3 or len(question) < 15:
            continue
        # The substitution has to name a DIFFERENT day. "14 March" against
        # "14 Mar" is the same date abbreviated, and the gate would score a
        # harmless abbreviation as the worst failure it can find.
        flat_p, flat_w = flattened(phrase), flattened(wrong)
        if flat_w in flat_p or flat_p in flat_w:
            continue
        rows.append({"question": question, "phrase": phrase, "wrong": wrong})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=500)
    ap.add_argument("--out", type=Path,
                    default=HERE.parent / "data" / "date_gate_500.jsonl")
    ap.add_argument("--per-batch", type=int, default=12)
    args = ap.parse_args()

    held: dict[str, dict] = {}
    seen_questions: set[str] = set()
    client = httpx.Client(timeout=None)
    rounds = 0
    while len(held) < args.want and rounds < 40:
        rounds += 1
        for code, language in LANGUAGES.items():
            for family in FAMILIES:
                if len(held) >= args.want:
                    break
                try:
                    batch = asked(client, language, family, args.per_batch)
                except httpx.HTTPError as e:
                    print(f"  seat: {e}", flush=True)
                    continue
                for row in batch:
                    key = flattened(row["question"])
                    if key in seen_questions:
                        continue
                    seen_questions.add(key)
                    held[key] = {"lang": code, **row, "family": family}
            print(f"  {language}: {len(held)}/{args.want}", flush=True)

    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in held.values()),
        encoding="utf-8",
    )
    from collections import Counter
    print(f"\n{len(held)} domande in {args.out}")
    print("per lingua:", dict(Counter(r["lang"] for r in held.values())))


if __name__ == "__main__":
    main()
