"""The v15 mix: every row whose answer is in the language it was asked in.

    uv run --with py3langid python train/build_v15.py

v14 was built from one slice and holds 18,318 rows, of which 11,410 carry a
non-English question with a real request — and only 2,643 of those answer
in that question's language. The other 8,767 teach the defect this round
exists to remove, and no number of iterations teaches a language that
three quarters of the examples contradict.

So the mix is rebuilt from EVERY data file instead, deduplicated on the
message, and filtered by one fact that can be checked row by row: is the
answer in the language of the question. Measured over the whole repo:
79,255 unique rows with an answer, 22,727 usable, 10,982 abstentions, and
45,546 that answer a non-English question in English. Those 45,546 are not
noise and cannot be repaired by filtering harder — the generator was told
to answer in English and did so. Recovering them means translating their
targets, which is its own run.

Abstentions are capped rather than taken whole, and this is the one place
where more data can mean a worse model: round one trained on 37.1%
NO_REQUEST and over-abstained, 19 of 45 labelled fires, where the brief
asked for 15%. The cap sits between the two.

`valid` and `test` are drawn from the SAME filtered pool rather than
carried over from v14, whose validation set holds the very rows this mix
drops: a loss measured against them would reward the defect. They are held
out by message, so nothing in them is trained on.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from sdg.language import language_of  # noqa: E402

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}

# Files that are benches, reward environments or model output, not training
# material. The date gate above all: a gate whose questions were trained on
# measures memory.
NOT_TRAINING = ("date_gate", "reward_tasks", "reward_graphs", "dev_tasks",
                "grpo_train", "rejection_", "prova_")


def sources(data_dir: Path) -> list[Path]:
    return sorted(p for p in data_dir.glob("*.jsonl")
                  if not any(x in p.name for x in NOT_TRAINING))


def harvest(paths: list[Path]) -> tuple[list[dict], Counter]:
    """Every unique row, tagged with what it is. Deduplicated on the
    message: the same question answered twice is one lesson, and counting
    it twice weights it twice for no stated reason."""
    seen: set[str] = set()
    rows, counts = [], Counter()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                counts["illeggibili"] += 1
                continue
            message, requests = row.get("message"), row.get("requests")
            if not message or requests is None:
                continue
            if row.get("verdict") == "REJECT":
                counts["rifiutate dal giudice"] += 1
                continue
            language = LANGUAGES.get(row.get("lang"), row.get("lang"))
            if language not in LANGUAGES.values():
                continue
            key = message.strip().lower()
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            if isinstance(requests, str):
                requests = [requests]
            target = "\n".join(r.strip() for r in requests if r.strip()).strip()
            rows.append({"language": language, "message": message.strip(),
                         "target": target})
    return rows, counts


def sift(rows: list[dict]) -> tuple[list[dict], list[dict], Counter]:
    """Split into what can be trained on and what teaches the defect.

    An abstention is kept apart because its share is a decision, not a
    consequence of how much of it the corpus happens to hold."""
    usable, abstentions, dropped = [], [], Counter()
    for row in rows:
        if not row["target"] or row["target"].upper().startswith("NO_REQUEST"):
            abstentions.append(row)
        elif row["language"] == "English":
            usable.append(row)
        elif language_of(row["target"], row["language"]) == row["language"]:
            usable.append(row)
        else:
            dropped[row["language"]] += 1
    return usable, abstentions, dropped


def as_training(row: dict) -> dict:
    """The surface the seat is trained on, identical to v14's."""
    target = row["target"] if row["target"] else "NO_REQUEST"
    if target.upper().startswith("NO_REQUEST"):
        target = "NO_REQUEST"
    return {"prompt": f"{row['language']}: {row['message']}\n=>\n",
            "completion": target}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJECT / "data"))
    ap.add_argument("--out", default=str(HERE / "data_v15"))
    ap.add_argument("--abstain-share", type=float, default=0.20,
                    help="NO_REQUEST as a share of the mix; 0.37 over-abstained")
    ap.add_argument("--valid", type=int, default=1000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    paths = sources(Path(args.data))
    print(f"{len(paths)} file letti")
    rows, counts = harvest(paths)
    usable, abstentions, dropped = sift(rows)

    rng = random.Random(args.seed)
    rng.shuffle(usable)
    rng.shuffle(abstentions)
    # x / (usable + x) = share  ->  x = share * usable / (1 - share)
    wanted = round(args.abstain_share * len(usable) / (1 - args.abstain_share))
    kept_abstentions = abstentions[:wanted]

    mix = [as_training(r) for r in usable + kept_abstentions]
    rng.shuffle(mix)
    held = args.valid + args.test
    valid = mix[:args.valid]
    test = mix[args.valid:held]
    train = mix[held:]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part),
            encoding="utf-8")

    per_language = Counter(
        r["language"] for r in usable if r["language"] != "English")
    iters = 2 * len(train) // args.batch_size
    (out / "iters.txt").write_text(f"{iters}\n", encoding="utf-8")

    print(f"\n{len(rows)} righe uniche con una risposta")
    for key, value in counts.most_common():
        print(f"  {key}: {value}")
    print(f"\nusabili:      {len(usable)}  (non inglesi: {sum(per_language.values())})")
    for language, n in per_language.most_common():
        print(f"    {language}: {n}")
    print(f"astensioni:   {len(kept_abstentions)} tenute di {len(abstentions)} "
          f"({100*len(kept_abstentions)/max(1,len(mix)):.0f}% del mix)")
    print(f"scartate:     {sum(dropped.values())} (target inglese su domanda "
          f"non inglese) {dict(dropped)}")
    print(f"\n{len(train)} train / {len(valid)} valid / {len(test)} test in {out}")
    print(f"iters per due epoche a batch {args.batch_size}: {iters}")


if __name__ == "__main__":
    main()
