"""v23's splits from the revised rows (`data/revised_v23.jsonl`, written by train/revise_v23.py).

    python3 train/build_v23.py [--repeat 2]

- train: the inherited v19 train rows as revised; the v22, gap and curated-train rows `--repeat`
  times;
- valid: the revised v19 valid rows, one in twenty of the v22 and gap rows (by a hash of the prompt),
  the curated rows reserved for selection and the four development corrections, the whole file
  shuffled so a prefix sweep reads every source;
- test: the revised v19 test rows;
- final: the curated rows reserved for the final bench, never read by training or selection.

A message also present in valid, test or final is removed from train (case-folded), and the count is
reported. iters.txt holds two epochs at batch 8.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISED = HERE.parent / "data" / "revised_v23.jsonl"
TARGET = HERE / "data_v23"


def message(prompt: str) -> str:
    return prompt.split(": ", 1)[1].rsplit("\n=>\n", 1)[0].casefold()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args()
    rows = [json.loads(line) for line in REVISED.read_text(encoding="utf-8").splitlines()]
    split = {"train": [], "valid": [], "test": [], "final": []}
    for row in rows:
        if row["action"] == "drop":
            continue
        pair = {"prompt": row["prompt"], "completion": row["completion"]}
        source = row["source"]
        if source == "v19:train":
            split["train"].append(pair)
        elif source == "v19:valid":
            split["valid"].append(pair)
        elif source == "v19:test":
            split["test"].append(pair)
        elif source == "curated-correction":
            split["valid"].append(pair)
        elif source == "curated":
            reserved = {"train": "train", "selection": "valid", "final": "final"}[row["reserved_split"]]
            split[reserved].extend([pair] * (args.repeat if reserved == "train" else 1))
        elif int(hashlib.sha256(row["prompt"].encode()).hexdigest(), 16) % 20 == 0:
            split["valid"].append(pair)
        else:
            split["train"].extend([pair] * args.repeat)
    held = {message(pair["prompt"]) for name in ("valid", "test", "final") for pair in split[name]}
    before = len(split["train"])
    split["train"] = [pair for pair in split["train"] if message(pair["prompt"]) not in held]
    removed = before - len(split["train"])
    random.Random(23).shuffle(split["train"])
    random.Random(23).shuffle(split["valid"])
    TARGET.mkdir(exist_ok=True)
    for name, pairs in split.items():
        (TARGET / f"{name}.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in pairs),
                                              encoding="utf-8")
    (TARGET / "iters.txt").write_text(f"{2 * (len(split['train']) // 8)}\n")
    report = {"repeat": args.repeat, "train_rows_also_held_out_removed": removed,
              **{name: len(pairs) for name, pairs in split.items()},
              "actions": dict(Counter(f"{row['source']}:{row['action']}" for row in rows))}
    (TARGET / "build_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
