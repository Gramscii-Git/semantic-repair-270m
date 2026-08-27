"""Rows whose target teaches the seat to destroy a date, removed.

Measured on data_v13: of 340 rows whose source carries a temporal phrase,
277 have a target that does not carry it back — "gestern" arriving as
"list the hotel bookings from yesterday", the day translated away. Trained
on, those rows teach exactly the behaviour round two exists to stop, and
they would not show up in any loss curve: the target is a perfectly good
rewrite in every respect but this one.

Dropped rather than repaired. Rewriting 277 targets by hand at night is
where one mistake multiplies across a whole training run, and removing
costs 1.4% of the rows against a defect that is certain.

    python train/drop_date_killers.py --data train/data_v13 --out train/data_v14

The comparison is `gate_dates.flattened` itself, imported rather than
copied: two notions of "the phrase survived" is how a training set and
its gate come to disagree without anybody noticing.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gate_dates import flattened  # noqa: E402

# What counts as a temporal phrase, in the five languages the seat is
# asked in. Written here rather than read from the engine's `dates.yaml`
# on purpose: this is a property of the TRAINING ROWS, and the engine only
# ships date words for two of the five.
PHRASES = [
    "martedi scorso", "lunedi scorso", "ieri", "prima di pasqua", "pasqua",
    "natale", "ferragosto", "luglio", "giugno", "la settimana scorsa",
    "mese scorso", "domani",
    "last tuesday", "last monday", "yesterday", "before easter", "easter",
    "christmas", "july", "june", "last week", "last month", "tomorrow",
    "mardi dernier", "hier", "avant paques", "paques", "noel", "juillet",
    "juin", "la semaine derniere", "mois dernier", "demain",
    "letzten dienstag", "gestern", "vor ostern", "ostern", "weihnachten",
    "juli", "juni", "letzte woche", "letzten monat", "morgen",
    "martes pasado", "ayer", "semana santa", "navidad", "julio", "junio",
    "la semana pasada", "mes pasado", "manana",
]


def kills_a_date(row: dict) -> str:
    """The phrase this row's source carries and its target throws away, or
    empty when the row teaches nothing about dates."""
    source, target = flattened(row["prompt"]), flattened(row["completion"])
    for phrase in PHRASES:
        if phrase in source:
            return "" if phrase in target else phrase
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "valid.jsonl", "test.jsonl"):
        source = args.data / name
        if not source.exists():
            continue
        # Only the training split is filtered. A validation set that has
        # had its hard rows removed is a validation set that flatters the
        # run it is meant to judge.
        if name != "train.jsonl":
            shutil.copy(source, args.out / name)
            print(f"{name:>13}  copiato intatto")
            continue
        kept, dropped = [], 0
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if kills_a_date(row):
                dropped += 1
                continue
            kept.append(line)
        (args.out / name).write_text("\n".join(kept) + "\n", encoding="utf-8")
        print(f"{name:>13}  {len(kept)} tenute, {dropped} tolte "
              f"({dropped / (len(kept) + dropped):.1%})")

    rows = sum(1 for _ in (args.out / "train.jsonl").open())
    print(f"\niters da mettere nel config: {2 * rows // 8}  "
          f"(2 x {rows} righe / batch 8)")


if __name__ == "__main__":
    main()
