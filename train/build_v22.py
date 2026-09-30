"""v22's data: v21's clean base plus the rows of the families where v19 wrongly answered NO_REQUEST.

    python3 train/build_v21.py && python3 train/build_v22.py [--rows data/rows_v22.jsonl] [--repeat 2]

The rows come from pipeline/route_v22.py. One in twenty goes to valid, chosen
by a hash of its prompt; the rest join train `--repeat` times, so about 3,000
rows weigh like 6,000 in 80,000. Test stays v21's, untouched. The train file
is shuffled with a fixed seed and iters.txt holds two epochs at batch 8.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
BASE = HERE / "data_v21"
TARGET = HERE / "data_v22"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=HERE.parent / "data/rows_v22.jsonl")
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args()

    split = {name: read(BASE / f"{name}.jsonl") for name in ("train", "valid", "test")}
    added = Counter()
    for row in read(args.rows):
        pair = {"prompt": row["prompt"], "completion": row["completion"]}
        if int(hashlib.sha256(row["prompt"].encode()).hexdigest(), 16) % 20 == 0:
            split["valid"].append(pair)
            added["valid"] += 1
        else:
            split["train"].extend([pair] * args.repeat)
            added[f"train {row['family']}"] += 1
    random.Random(22).shuffle(split["train"])

    TARGET.mkdir(exist_ok=True)
    for name, rows in split.items():
        (TARGET / f"{name}.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
                                              encoding="utf-8")
    (TARGET / "iters.txt").write_text(f"{2 * (len(split['train']) // 8)}\n")
    report = {"added": dict(sorted(added.items())), "repeat": args.repeat,
              **{name: len(rows) for name, rows in split.items()}}
    (TARGET / "build_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
