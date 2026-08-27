"""The second seat's training mix and its bench, drawn apart.

    uv run python train/build_forms.py --raw data/raw_dates.jsonl

`pipeline/gap_dates.py` writes one file of messages labelled with the form
of time they carry. This splits it into what the seat learns from and what
grades it, and the split is by MESSAGE with a held-out battery taken
first, because a bench whose questions were trained on measures memory.

Two properties the split must keep, both of them measured failures rather
than preferences:

* **silence keeps its share.** The failure the 4B showed was invention,
  not confusion: "il prezzo del rame" came back `month`. A seat that has
  seen `none` thousands of times has learned that most questions are not
  about time, and the generator writes 30% of them for that reason. The
  split must not quietly dilute it.

* **every form appears on both sides.** A form the bench holds and the
  training never showed measures nothing about training; a form the
  training holds and the bench never asks is trained blind.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(PROJECT / "data" / "raw_dates.jsonl"))
    ap.add_argument("--out-gate", default=str(PROJECT / "data" / "form_gate.jsonl"))
    ap.add_argument("--out-data", default=str(HERE / "data_forms"))
    ap.add_argument("--gate-size", type=int, default=500)
    ap.add_argument("--valid", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows, seen = [], set()
    for line in Path(args.raw).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["message"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    # The battery first, drawn evenly across forms rather than off the top:
    # `none` is a third of the file, and a straight draw would spend a third
    # of the bench asking the one question the seat finds easiest.
    by_form: dict[str, list] = {}
    for row in rows:
        by_form.setdefault(row["form"], []).append(row)
    share = max(1, args.gate_size // max(1, len(by_form)))
    gate, short = [], []
    for form in sorted(by_form):
        pool = by_form[form]
        gate += pool[:share]
        if len(pool) < share:
            short.append(f"{form} ({len(pool)})")

    held = {row["message"].strip().lower() for row in gate}
    rest = [row for row in rows if row["message"].strip().lower() not in held]
    rng.shuffle(rest)

    valid = rest[:args.valid]
    train = rest[args.valid:]

    Path(args.out_gate).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gate),
        encoding="utf-8")

    out = Path(args.out_data)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid)):
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps({
                "prompt": f"{LANGUAGES.get(r['lang'], 'English')}: {r['message']}\n=>\n",
                "completion": r["form"],
            }, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    # mlx-lm wants the three files; the bench above is the real test set,
    # so this one only exists to keep the loader happy and is a slice of
    # valid rather than a third population nobody looks at.
    (out / "test.jsonl").write_text((out / "valid.jsonl").read_text(encoding="utf-8"),
                                    encoding="utf-8")

    iters = 2 * len(train) // args.batch_size
    (out / "iters.txt").write_text(f"{iters}\n", encoding="utf-8")

    print(f"{len(rows)} righe uniche")
    print(f"  banco:   {len(gate)} in {args.out_gate}")
    print(f"  train:   {len(train)}")
    print(f"  valid:   {len(valid)}")
    print(f"\nforme nel banco: {len(by_form)}")
    if short:
        print(f"  sotto quota ({share} a testa): {', '.join(short)}")
    silence = Counter(r["form"] for r in train)["none"]
    print(f"\nsilenzio nel train: {silence}/{len(train)} "
          f"({100*silence/max(1,len(train)):.0f}%)")
    print(f"iters per due epoche a batch {args.batch_size}: {iters}")


if __name__ == "__main__":
    main()
