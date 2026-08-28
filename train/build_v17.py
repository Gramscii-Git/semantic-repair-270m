"""The v17 mix: the recovery pool joins, and every abstention stays.

    uv run --with py3langid python train/build_v17.py

What v15 and v16 measured, which is why v17 is shaped like this:

- v15 applied the abstention share over one pool, so the served model
  learned how often each LANGUAGE carries a request rather than how to
  recognise one — 2/60 abstentions in English against 14/60 in Italian
  on sixty held-out requests translated so only the language moves.
- v16 evened the ratio by downsampling and paid for it: the fires bench
  lost two covered fires and the one property no other model has, never
  acting on a message that asks nothing. Removing abstentions removes
  what they taught.

So v17 ADDS instead. `pipeline/translate_targets.py` recovers the rows
the language filter drops — real non-English questions whose targets the
generator wrote in English — and with the whole pool recovered every
language lands near the English ratio on its own: in the keep-all mix,
EN 6.8, IT 5.9, ES 6.5, FR 5.7, DE 6.2 real requests per abstention.
(v15's writeup quotes 13.2 for English: that is the CAPPED mix's figure,
not this one's — equalisation is what matters, not the absolute level.)
Every harvested abstention is kept; no cap is applied, because the
emergent share (~14%) sits well under the 20% that v15 capped to and
far from the 37% that made round one over-abstain.

A recovered row REPLACES its dropped original — same message, target
swapped for the translation — so deduplication by message keeps exactly
one copy and the count of usable rows is `usable + matched translations`,
checkable by subtraction.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))

from build_v15 import (  # noqa: E402
    as_training, harvest, language_of, sources,
)
from routing_reward import date_words, flattened, time_said  # noqa: E402


# Real targets are terse: measured over 68,273 harvested requests, the
# 99.9th percentile is 4 lines and 291 characters. What lies beyond is
# generator chain-of-thought leaked into the target — a 98-line "Check
# constraints:" walkthrough survived every v15 gate and was trained on.
# The three markers appear in leaked reasoning and in no legitimate
# target (checked by eye over every match in the corpus; "Let's ..."
# requests are legitimate and stay).
SANE_LINES = 6
SANE_CHARS = 400
META_MARKS = ("(note:", "the prompt says", "check constraint")


def poisoned(target: str) -> bool:
    """True when a target carries leaked generator reasoning."""
    return (len(target.splitlines()) > SANE_LINES
            or len(target) > SANE_CHARS
            or any(m in target.lower() for m in META_MARKS))


def sift_keeping_dropped(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], int]:
    """v15's sift, except the dropped rows come back as rows rather than
    as a count — they are this mix's raw material, not its waste — and
    poisoned targets leave entirely."""
    usable, abstentions, dropped, poison = [], [], [], 0
    for row in rows:
        if row["target"] and poisoned(row["target"]):
            poison += 1
        elif not row["target"] or row["target"].upper().startswith("NO_REQUEST"):
            abstentions.append(row)
        elif row["language"] == "English":
            usable.append(row)
        elif language_of(row["target"], row["language"]) == row["language"]:
            usable.append(row)
        else:
            dropped.append(row)
    return usable, abstentions, dropped, poison


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJECT / "data"))
    ap.add_argument("--recovered",
                    default=str(PROJECT / "data" / "recovered_targets.jsonl"))
    ap.add_argument("--out", default=str(HERE / "data_v17"))
    ap.add_argument("--valid", type=int, default=1000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-partial", action="store_true",
                    help="build even while most of the pool is unrecovered")
    args = ap.parse_args()

    rows, _ = harvest(sources(Path(args.data)))
    usable, abstentions, dropped, poison = sift_keeping_dropped(rows)

    # Keyed on (message, ENGLISH target), not message alone: harvest is
    # file-order dependent, so a regenerated source can change which
    # target a message carries, and a translation of the OLD target must
    # not attach to the new one. A mismatch here re-drops the row; the
    # translator's own done-set uses the same key, so it re-translates.
    recovered: dict[tuple[str, str], str] = {}
    path = Path(args.recovered)
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                # A kill mid-append truncates the LAST line only; a bad
                # line anywhere else is real corruption and must raise.
                if i == len(lines) - 1:
                    print("  recovered file ends mid-line (truncated "
                          "append); the row is re-translated on resume")
                    continue
                raise
            recovered[(r["message"].strip().lower(), r["target_en"])] = r["target"]
    matched = 0
    matched_by, dropped_by = Counter(), Counter()
    for row in dropped:
        dropped_by[row["language"]] += 1
        translated = recovered.get((row["message"].strip().lower(),
                                    row["target"]))
        if translated:
            usable.append({**row, "target": translated})
            matched += 1
            matched_by[row["language"]] += 1

    # The parallel-pairs bench was drawn from v15's held-out test, but a
    # reshuffle knows nothing of old splits: measured, 57 of its 60
    # English questions landed in v17's TRAIN, which would turn the
    # acceptance gate into a memory test. Both sides of every pair leave
    # the mix entirely. (The fires bench was checked the same way: 0/90
    # of its questions appear in the corpus, nothing to exclude.)
    benched: set[str] = set()
    for name in ("pairs_en_it_60.json", "probe_multi_intent.json"):
        bench_path = Path(args.data) / name
        if bench_path.exists():
            spec = json.loads(bench_path.read_text(encoding="utf-8"))
            benched |= {m.strip().lower() for key, side in spec.items()
                        if isinstance(side, list) for m in side}
    # The GRPO round's held-out bench (dev_tasks) leaves the mix for the
    # same reason: measured 2026-08-26, 276 of its questions sat in the
    # v17 train, which would grade the GRPO's starting point on questions
    # it had memorised. The chain checks the two are disjoint before any
    # round three (PLAN-CHAIN.md, H1).
    dev_path = Path(args.data) / "dev_tasks_v13.jsonl"
    if dev_path.exists():
        benched |= {json.loads(line)["message"].strip().lower()
                    for line in dev_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()}
    before = len(usable) + len(abstentions)
    usable = [r for r in usable
              if r["message"].strip().lower() not in benched]
    abstentions = [r for r in abstentions
                   if r["message"].strip().lower() not in benched]
    excluded = before - len(usable) - len(abstentions)

    # Rows whose message names a day the target throws away. One in five of
    # every date-bearing row does this, and it has been one in five in all
    # four mixes ever built (21%, 23%, 20%, 22%), so the seat has never
    # once been taught dates cleanly. It shows: dates lost at the bench go
    # 102, 104, 109 over the last three rounds while everything else
    # improves, and v15 with a third of the clean examples is still the
    # best of them at 70. More examples was the obvious answer and it was
    # measured wrong: v18 saw three times v15's clean rows and lost more.
    # What was never tried is removing the counter-examples.
    #
    # Read with the engine's own reader, so a phrase this workspace cannot
    # resolve is not a date here either. Abstentions are left alone: their
    # target names no request, so it carries no day and cannot drop one.
    words = date_words()
    kept, date_noise = [], Counter()
    for r in usable:
        said = time_said(r["message"], r["language"], words)
        if said and flattened(said) not in flattened(r["target"]):
            date_noise[r["language"]] += 1
            continue
        kept.append(r)
    usable = kept

    # A partial recovery builds a mix that over-teaches silence — at 40
    # of 45,546 recovered the abstention share is 32.5%, next door to the
    # 37% that made round one over-abstain — and a LANGUAGE-SKEWED one is
    # worse while looking better: two languages recovered in full push
    # the global share under 20% with the other two still at v15's
    # imbalance, the exact defect this mix exists to cure. So the guard
    # is per language — at least 95% of each language's dropped rows
    # recovered — with the global share kept as the second bar. Refused
    # rather than warned: a warning above an hour-long training run is a
    # warning nobody reads.
    short = {lg: (matched_by[lg], dropped_by[lg]) for lg in dropped_by
             if matched_by[lg] < 0.95 * dropped_by[lg]}
    share = len(abstentions) / max(1, len(usable) + len(abstentions))
    if (short or share > 0.20) and not args.allow_partial:
        gaps = ", ".join(f"{lg} {m}/{d}" for lg, (m, d) in sorted(short.items()))
        raise SystemExit(
            f"recovery incomplete — abstention share {share:.1%} "
            f"(cap 20%), languages under 95%: {gaps or 'none'}. "
            f"Run pipeline/translate_targets.py further, or pass "
            f"--allow-partial to build anyway, eyes open.")

    rng = random.Random(args.seed)
    mix = [as_training(r) for r in usable + abstentions]
    rng.shuffle(mix)
    held = args.valid + args.test
    valid, test, train = mix[:args.valid], mix[args.valid:held], mix[held:]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part),
            encoding="utf-8")
    # mlx-lm drops the len(train) % batch_size remainder each epoch, so
    # an epoch is floor-division BEFORE doubling; the old expression
    # trained a third epoch's first batch.
    iters = 2 * (len(train) // args.batch_size)
    (out / "iters.txt").write_text(f"{iters}\n", encoding="utf-8")
    # A partial build at the canonical path is indistinguishable from
    # the real one by its file names; the marker makes it refuse to be.
    marker = out / "PARTIAL"
    if short or share > 0.20:
        marker.write_text(
            f"built with --allow-partial: abstention share {share:.1%}, "
            f"recovery {matched}/{len(dropped)}. NOT for training.\n",
            encoding="utf-8")
    elif marker.exists():
        marker.unlink()

    real = Counter(r["language"] for r in usable)
    none = Counter(r["language"] for r in abstentions)
    print(f"usable {len(usable)} (of which recovered {matched} / "
          f"{len(dropped)} dropped)  abstentions {len(abstentions)} "
          f"({100 * len(abstentions) / len(mix):.1f}% of the mix)  "
          f"bench questions excluded {excluded}  poisoned targets {poison}")
    print(f"date-losing rows removed {sum(date_noise.values())} "
          f"({', '.join(f'{lg} {n}' for lg, n in sorted(date_noise.items())) or 'none'})")
    print(f"{'language':10} {'real':>7} {'none':>6} {'ratio':>7} {'recovered':>12}")
    for lg in sorted(set(real) | set(none)):
        rec = (f"{matched_by[lg]}/{dropped_by[lg]}"
               if dropped_by[lg] else "-")
        print(f"{lg:10} {real[lg]:>7} {none[lg]:>6} "
              f"{real[lg] / max(1, none[lg]):>6.1f}x {rec:>12}")
    print(f"\nmix {len(mix)}  (train {len(train)}, valid {len(valid)}, "
          f"test {len(test)})   iters {iters}")


if __name__ == "__main__":
    main()
