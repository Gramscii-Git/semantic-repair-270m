"""Puts the day the question named into the reward's reference.

    uv run --with python-dotenv python train/relabel_grpo_dates.py \
        --in data/grpo_train_v15.jsonl --out data/grpo_train_v17.jsonl

A GRPO row carries the question in the user turn and the reference in
the assistant turn as `{"graph", "gold", "language"}`. The reward only
ever sees the reference, so today it cannot tell whether a rewrite lost
the day the question named: "the invoices from last month" rewritten as
"show the invoices" routes exactly as well and filters nothing. Eight
hours of optimisation against a reward blind to that teaches the seat
that dates are free to drop.

This stamps `said` — the phrase the engine's own date reader matched in
the question, read with the same vocabularies the held-out bench uses
(`routing_reward.time_said`) — into the reference, and changes nothing
else. Rows whose question names no day get no key: the reward then has
nothing to check, which is the right answer for them. Rows in a language
without a vocabulary file are counted and left alone.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))

from routing_reward import date_words, time_said  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source",
                    default=str(PROJECT / "data" / "grpo_train_v15.jsonl"))
    ap.add_argument("--out",
                    default=str(PROJECT / "data" / "grpo_train_v17.jsonl"))
    args = ap.parse_args()

    words = date_words()
    counts = Counter()
    out = []
    for line in Path(args.source).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        turns = {m["role"]: m["content"] for m in row["messages"]}
        reference = json.loads(turns["assistant"])
        language = reference.get("language")
        prompt = turns.get("user", "")
        message = prompt.split(":", 1)[1].rsplit("\n=>", 1)[0].strip() if ":" in prompt else ""
        if language not in words:
            counts["senza vocabolario"] += 1
            out.append(line)
            continue
        said = time_said(message, language, words)
        reference.pop("said", None)
        if said:
            reference["said"] = said
            counts[f"con data ({language})"] += 1
        else:
            counts["senza data"] += 1
        row["messages"] = [
            m if m["role"] != "assistant"
            else {"role": "assistant",
                  "content": json.dumps(reference, ensure_ascii=False)}
            for m in row["messages"]
        ]
        out.append(json.dumps(row, ensure_ascii=False))

    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(out)} righe → {args.out}")
    for key, n in sorted(counts.items()):
        print(f"  {key}: {n}")


if __name__ == "__main__":
    main()
