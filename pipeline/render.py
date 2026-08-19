"""Renders the curated dataset into what each base is trained on.

    python pipeline/render.py [--in data/dataset.jsonl] [--out train/]

Two renderings of the same examples, so a comparison between bases is a
comparison between bases and nothing else:

- chat: a one-line system turn naming the source language, the message as
  the user turn, the request lines (or NO_REQUEST) as the assistant turn.
- calls: the same, with the assistant turn written as function calls, for
  a base whose post-training speaks that and not prose.

The system turn is deliberately one line. A prompted model needs its
rules restated at every request because it has none; a fine-tuned one
carries them in its weights, so the rules belong in the training data,
not in every inference. What ships is a model you hand a message to, not
a model you have to re-teach each time.

Split is 90/5/5 by hash, and by the semantic group where one exists. The
harvested corpus is parallel: the same sentence appears in five
languages under one id, so splitting by row would let a model train on
the Italian and be tested on the German of a sentence it has already
seen, and the cross-language score would measure memory rather than
transfer. Synthetic examples have no group and fall back to the message
itself.
"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}

SENTINEL = "NO_REQUEST"


def split_of(row: dict) -> str:
    key = row.get("group") or row["message"].strip().lower()
    digest = hashlib.sha256(key.encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 90:
        return "train"
    return "valid" if bucket < 95 else "test"


def chat_example(row: dict) -> dict:
    answer = "\n".join(row["requests"]) if row["requests"] else SENTINEL
    return {"messages": [
        {"role": "system",
         "content": f"Source language: {LANGUAGES[row['lang']]}"},
        {"role": "user", "content": row["message"]},
        {"role": "assistant", "content": answer},
    ]}


def calls_example(row: dict) -> dict:
    if row["requests"]:
        calls = "".join(
            "call:route_request{request:<escape>" + line + "<escape>}"
            "<end_function_call>"
            for line in row["requests"]
        )
    else:
        calls = "call:no_request{}<end_function_call>"
    return {"messages": [
        {"role": "system",
         "content": f"Source language: {LANGUAGES[row['lang']]}"},
        {"role": "user", "content": row["message"]},
        {"role": "assistant", "content": "<start_function_call>" + calls},
    ]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source", default="data/dataset.jsonl")
    ap.add_argument("--out", default="train")
    args = ap.parse_args()

    rows = [json.loads(line) for line in
            (ROOT / args.source).read_text(encoding="utf-8").splitlines() if line]

    for style, render in (("chat", chat_example), ("calls", calls_example)):
        counts = {}
        for split in ("train", "valid", "test"):
            path = ROOT / args.out / style / f"{split}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            selected = [row for row in rows if split_of(row) == split]
            with path.open("w", encoding="utf-8") as sink:
                for row in selected:
                    sink.write(json.dumps(render(row), ensure_ascii=False) + "\n")
            counts[split] = len(selected)
        print(f"{style}: " + "  ".join(f"{k} {v}" for k, v in counts.items()))

    languages, families, sentinels = {}, {}, 0
    for row in rows:
        languages[row["lang"]] = languages.get(row["lang"], 0) + 1
        families[row["family"]] = families.get(row["family"], 0) + 1
        sentinels += not row["requests"]
    print(f"languages {dict(sorted(languages.items()))}")
    print(f"families {len(families)}, "
          f"smallest {min(families.values())}, largest {max(families.values())}")
    print(f"{SENTINEL} share {100 * sentinels / len(rows):.0f}%")


if __name__ == "__main__":
    main()
