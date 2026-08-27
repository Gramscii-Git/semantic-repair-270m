"""Puts the question's language into the reward's reference.

    uv run python train/relabel_grpo_language.py \
        --in data/grpo_train_v13.jsonl --out data/grpo_train_v15.jsonl

A GRPO row carries the question in the user turn, prefixed with the
language it was asked in, and the reference in the assistant turn as
`{"graph": ..., "gold": [...]}`. The reward only ever sees the reference,
so it cannot know which language to score against and falls back to the
English contracts for every question in every language.

Measured on fifty non-English tasks, that is not a detail: scored against
English contracts, the model that answers in English earns +0.330 and the
one that answers in the question's language +0.180. Eight hours of
optimisation against that number teaches the seat to write English again,
which is the defect this round removed.

The language is already in the prompt. This copies it into the reference,
where the reward can read it, and changes nothing else.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
LANGUAGES = {"Italian", "English", "French", "German", "Spanish"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source",
                    default=str(PROJECT / "data" / "grpo_train_v13.jsonl"))
    ap.add_argument("--out",
                    default=str(PROJECT / "data" / "grpo_train_v15.jsonl"))
    args = ap.parse_args()

    counts = Counter()
    out = []
    for line in Path(args.source).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        turns = {m["role"]: m["content"] for m in row["messages"]}
        language = turns.get("user", "").split(":", 1)[0].strip()
        # A prompt whose prefix is not a language this system names is left
        # alone rather than guessed at: a wrong tag would score a question
        # against contracts nobody wrote it for.
        if language not in LANGUAGES:
            counts["senza lingua riconoscibile"] += 1
            out.append(line)
            continue
        reference = json.loads(turns["assistant"])
        reference["language"] = language
        counts[language] += 1
        row["messages"] = [
            m if m["role"] != "assistant"
            else {"role": "assistant",
                  "content": json.dumps(reference, ensure_ascii=False)}
            for m in row["messages"]
        ]
        out.append(json.dumps(row, ensure_ascii=False))

    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(out)} righe in {args.out}")
    for key, value in counts.most_common():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
