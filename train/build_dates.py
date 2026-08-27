"""The dates seat's training mix, from judged rows only.

    uv run python train/build_dates.py [--allow-partial]

The seat names WHICH TIME a question carries — `last_month`, `date`,
`ambiguous`, `none` — and `sdg/dates.py` owns every computation. Its mix
is therefore a classification table: prompt is the repair surface
(`{Language}: {message}\\n=>\\n`), completion is one form name.

Only rows the stability judge kept enter (verdict "keep" in
data/judged_dates.jsonl: two differently-worded relabelings both agreed
with the generator). The guards refuse rather than warn, and they guard
against the SAME cell plan the generator executes (`gap_dates.cell_plan`
— one arithmetic, two readers):

- every (language, family) cell at 30%+ of its planned rows, the floor
  the measured yields leave room for (parse ~0.91 × judge keep ~0.80),
  so neither an interrupted generation nor a judge that silently kills
  one family in one language can pass;
- every FORM at 20+ kept rows, because family shares can look perfect
  while a single form inside one — the exact colloquial shade the seat
  exists for — went extinct in the pipeline;
- every completion inside the closed vocabulary.

Split membership is a property of the ROW, not of file length: rows land
in test/valid/train by a stable hash of their message, so appending more
judged rows (the pipeline is append-resumable) can never move yesterday's
test set into today's train. Split sizes are therefore approximate.

`--allow-partial` builds anyway, stamps a PARTIAL marker and withholds
iters.txt, so the training step has nothing to read and cannot start by
accident. Test rows keep lang/family/form fields for the gate script;
train and valid carry prompt/completion only.

The same train rows are written a second time as `grpo_train.jsonl`, in
the `{messages: [system, user, assistant]}` shape `grpo_train.py` reads:
system empty, user the prompt, assistant the form name the reward
compares against. Same pipeline as the repair seat, same split (the GRPO
never sees a test row), a different reward: `exact_match_line`.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "pipeline"))

from gap_dates import BATCH, FORMS, cell_plan  # noqa: E402
from languages import LANGUAGES  # noqa: E402

VOCABULARY = {f for forms in FORMS.values() for f in forms}
CELL_FLOOR = 0.30
FORM_FLOOR = 20


def bucket(key: str) -> int:
    """A stable per-row draw in [0, 10000): the same message lands in the
    same split across every rebuild, whatever was appended since."""
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 10000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged",
                    default=str(PROJECT / "data" / "judged_dates.jsonl"))
    ap.add_argument("--out", default=str(HERE / "data_dates"))
    ap.add_argument("--target", type=int, default=15000,
                    help="the generation campaign's target, for the guards")
    ap.add_argument("--valid", type=int, default=500)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    rows, seen = [], set()
    lines = Path(args.judged).read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print("  judged file ends mid-line; that row is ignored")
                continue
            raise
        key = r["message"].strip().lower()
        if r.get("verdict") == "keep" and key not in seen:
            seen.add(key)
            rows.append(r)

    stray = [r for r in rows if r["form"] not in VOCABULARY]
    if stray:
        raise SystemExit(f"{len(stray)} rows carry a form outside the "
                         f"vocabulary, e.g. {stray[0]['form']!r}: the "
                         f"pipeline upstream is broken, not this mix.")

    plan = cell_plan(args.target)
    cell = Counter((r["lang"], r["family"]) for r in rows)
    short_cells = {
        f"{lg}/{family}": f"{cell[(lg, family)]}/{batches * BATCH}"
        for (lg, family), batches in sorted(plan.items())
        if cell[(lg, family)] < CELL_FLOOR * batches * BATCH
    }
    form_count = Counter(r["form"] for r in rows)
    thin_forms = {f: form_count[f] for f in sorted(VOCABULARY)
                  if form_count[f] < FORM_FLOOR}
    partial = bool(short_cells or thin_forms)
    if partial and not args.allow_partial:
        raise SystemExit(
            f"mix incomplete — cells under {CELL_FLOOR:.0%} of plan: "
            f"{short_cells or 'none'}; forms under {FORM_FLOOR} rows: "
            f"{thin_forms or 'none'}. Run the generation and judge "
            f"further, or pass --allow-partial, eyes open.")

    test, valid, train = [], [], []
    # Thresholds anchored to the TARGET, never to the row count: a
    # threshold that moves with len(rows) migrates boundary rows toward
    # train as the judged file grows, and a test row must stay a test
    # row forever. Sizes are approximate on purpose (~args.test rows at
    # a full campaign, fewer on a partial pool).
    per = 10000 / max(1, args.target)
    t_test = round(args.test * per)
    t_valid = t_test + round(args.valid * per)
    for r in rows:
        draw = bucket(r["message"].strip().lower())
        example = {"prompt": f"{LANGUAGES[r['lang']]}: {r['message']}\n=>\n",
                   "completion": r["form"]}
        if draw < t_test:
            test.append({**example, "lang": r["lang"],
                         "family": r["family"], "form": r["form"]})
        elif draw < t_valid:
            valid.append(example)
        else:
            train.append(example)
    random.Random(args.seed).shuffle(train)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part),
            encoding="utf-8")
    (out / "grpo_train.jsonl").write_text(
        "".join(json.dumps({"messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["completion"]},
        ]}, ensure_ascii=False) + "\n" for r in train),
        encoding="utf-8")
    iters = 2 * (len(train) // args.batch_size)
    marker = out / "PARTIAL"
    iters_path = out / "iters.txt"
    if partial:
        marker.write_text("built with --allow-partial: NOT for training.\n",
                          encoding="utf-8")
        # No iters.txt on a partial build: the campaign checklist reads
        # iters from it, and a file that does not exist cannot be read
        # by accident.
        iters_path.unlink(missing_ok=True)
    else:
        iters_path.write_text(f"{iters}\n", encoding="utf-8")
        if marker.exists():
            marker.unlink()

    print(f"kept rows {len(rows)}   train {len(train)}, valid {len(valid)}, "
          f"test {len(test)} (hash-stable splits)   iters {iters}"
          f"{'  [PARTIAL]' if partial else ''}")
    families = sorted({family for _, family in plan})
    print(f"{'':10}" + "".join(f"{f:>10}" for f in families))
    for lg in LANGUAGES:
        print(f"{lg:10}" + "".join(f"{cell[(lg, f)]:>10}" for f in families))
    print("forms:", " ".join(f"{f}={form_count[f]}"
                             for f in sorted(VOCABULARY)))


if __name__ == "__main__":
    main()
