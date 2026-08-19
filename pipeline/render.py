"""Renders the curated dataset into what the bases are trained on.

    python pipeline/render.py [--in data/dataset.jsonl] [--out train/]

Base models carry no chat template, which is the reason to prefer them
here: the format is ours to define rather than inherited from someone
else's post-training, and it can be as short as the task needs. What the
model sees is a language name, the message, a marker, and then the lines
it must produce:

    Italian: uffa che coda, prenotami il tagliando per giovedì
    =>
    book the car service for Thursday

Nothing else. No system turn restating rules the weights already hold, no
worked examples, no template tokens: about fifteen tokens of preamble
against the eight hundred a prompted model needs, on every single call.

Split is 90/5/5 by hash, and by the semantic group where one exists. The
harvested corpora are partly parallel: the same sentence appears in
several languages under one id, so splitting by row would let a model
train on the Italian and be tested on the German of a sentence it has
already seen, and the cross-language score would measure memory rather
than transfer. Rows without a group fall back to the message itself.
"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}

SENTINEL = "NO_REQUEST"
MARKER = "\n=>\n"


def split_of(row: dict) -> str:
    key = row.get("group") or row["message"].strip().lower()
    digest = hashlib.sha256(key.encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 90:
        return "train"
    return "valid" if bucket < 95 else "test"


def prompt_of(language: str, message: str) -> str:
    """The one string the served model is given. Kept here so training
    and inference cannot drift apart: whatever changes in this function
    changes in both.

    The message is folded onto a single line first. The marker is a line
    of its own, so a message free to carry newlines could write one
    itself and hand the model a false boundary — its own text after the
    marker, read as the answer. Folding whitespace makes that
    unrepresentable rather than forbidden, which is the only kind of rule
    an untrusted string cannot break."""
    return f"{language}: {' '.join(message.split())}{MARKER}"


def example(row: dict) -> dict:
    completion = "\n".join(row["requests"]) if row["requests"] else SENTINEL
    return {
        "prompt": prompt_of(LANGUAGES[row["lang"]], row["message"]),
        "completion": completion,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source", default="data/dataset.jsonl")
    ap.add_argument("--out", default="train/data")
    args = ap.parse_args()

    rows = [json.loads(line) for line in
            (ROOT / args.source).read_text(encoding="utf-8").splitlines() if line]

    counts = {}
    for split in ("train", "valid", "test"):
        path = ROOT / args.out / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        selected = [row for row in rows if split_of(row) == split]
        with path.open("w", encoding="utf-8") as sink:
            for row in selected:
                sink.write(json.dumps(example(row), ensure_ascii=False) + "\n")
        counts[split] = len(selected)
    print("  ".join(f"{k} {v}" for k, v in counts.items()))

    languages, families, sources, sentinels = {}, {}, {}, 0
    for row in rows:
        languages[row["lang"]] = languages.get(row["lang"], 0) + 1
        families[row["family"]] = families.get(row["family"], 0) + 1
        source = row.get("source", "synthetic")
        sources[source] = sources.get(source, 0) + 1
        sentinels += not row["requests"]
    print(f"languages {dict(sorted(languages.items()))}")
    print(f"families {len(families)}, "
          f"smallest {min(families.values())}, largest {max(families.values())}")
    for name, count in sorted(sources.items(), key=lambda kv: -kv[1]):
        print(f"source {name[:46]:<46} {count}")
    print(f"{SENTINEL} share {100 * sentinels / len(rows):.0f}%")


if __name__ == "__main__":
    main()
