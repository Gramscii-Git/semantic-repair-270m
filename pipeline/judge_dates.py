"""Label stability for the dates seat: two wordings must agree.

    python pipeline/judge_dates.py [--limit N] [--workers 4]

The generator wrote question and label in one breath, so the label is
its own claim about its own work — nothing has checked it. The check of
the house is stability under rewording: each question is relabelled
through TWO differently-worded classification prompts
(`prompts/judge_dates_a.md`, `prompts/judge_dates_b.md`), blind to the
family the generator drew it for, and a row survives only when both
answers match the generator's label. What a model answers unstably is a
property of the question, not a second opinion on the model.

Verdicts append to data/judged_dates.jsonl, one per question, resumable
by message: kept rows carry verdict "keep", the rest name which wording
disagreed and what it said instead. Rows are never repaired — a label
two wordings read differently is exactly the ambiguity the seat must not
be taught as certainty.
"""

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

from gap_dates import undecidable  # noqa: E402
from sampling import body  # noqa: E402

URL = "http://127.0.0.1:8021/v1/chat/completions"
RAW = ROOT / "data" / "raw_dates.jsonl"
OUT = ROOT / "data" / "judged_dates.jsonl"
BATCH = 12
MAX_TOKENS = 400
PROMPTS = ("judge_dates_a.md", "judge_dates_b.md")


def relabel(client: httpx.Client, template: str, rows: list[dict],
            seed: int) -> dict[int, str]:
    """One wording's answers for one batch, keyed 1..N; strict parse,
    unparseable lines simply absent."""
    numbered = "\n".join(f"{n}. {r['message']}" for n, r in enumerate(rows, 1))
    reply = client.post(URL, json=body(
        template.format(questions=numbered), seed, MAX_TOKENS))
    reply.raise_for_status()
    said = reply.json()["choices"][0]["message"]["content"]
    answers = {}
    for line in said.splitlines():
        m = re.fullmatch(r"(\d+)\s*[:.)-]\s*([a-z_]+)", line.strip().lower())
        if m:
            answers[int(m.group(1))] = m.group(2)
    return answers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW),
                    help="generated rows to judge (default: the campaign file)")
    ap.add_argument("--out", default=str(OUT),
                    help="verdicts file (append, resumable)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    raw_path, out_path = Path(args.raw), Path(args.out)

    with httpx.Client(timeout=30) as probe:
        try:
            probe.post(URL, json={
                "model": "q", "max_tokens": 4,
                "messages": [{"role": "user", "content": "ok"}],
            }).raise_for_status()
        except httpx.HTTPError as e:
            raise SystemExit(f"judge model is not answering real work: {e}")

    templates = [(ROOT / "prompts" / p).read_text(encoding="utf-8")
                 for p in PROMPTS]

    done = set()
    if out_path.exists():
        # A torn final line is cut away, not merely skipped: appending
        # after it would glue the next verdict onto the fragment and
        # turn a recoverable truncation into mid-file corruption.
        raw = out_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            kept = raw.rfind(b"\n") + 1
            print(f"  {out_path.name} ends mid-line; cut back to {kept} "
                  f"bytes, the torn row is redone")
            with out_path.open("r+b") as fh:
                fh.truncate(kept)
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["message"].strip().lower())

    pool = []
    seen = set(done)
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["message"].strip().lower()
        if key not in seen:
            seen.add(key)
            pool.append(row)
    # The raw file is appended one same-family cell at a time, so file
    # order would hand the judge twelve identifier-traps in one prompt —
    # a visibly homogeneous list a model can herd on. Shuffled, every
    # batch mixes families and languages; resume-by-message tolerates
    # any order.
    random.Random(args.seed).shuffle(pool)
    if args.limit:
        pool = pool[:args.limit]
    batches = [pool[i:i + BATCH] for i in range(0, len(pool), BATCH)]
    print(f"{len(pool)} rows to judge ({len(done)} already judged)")

    lock = Lock()
    counts = {"keep": 0, "drop": 0, "failstreak": 0}

    def work(job) -> None:
        index, rows = job
        if counts["failstreak"] >= 5:
            return
        with httpx.Client(timeout=None) as client:
            try:
                readings = [
                    relabel(client, t, rows, args.seed + index * 2 + k)
                    for k, t in enumerate(templates)
                ]
            except httpx.HTTPError as e:
                with lock:
                    counts["failstreak"] += 1
                print(f"  batch {index} failed: {e}")
                return
        with lock, out_path.open("a", encoding="utf-8") as sink:
            counts["failstreak"] = 0
            for n, row in enumerate(rows, 1):
                said = [r.get(n) for r in readings]
                if row["family"] == "unclear":
                    # The ambiguity of a digit string is COMPUTABLE, and
                    # the model applies the rule by habit rather than by
                    # the letter (measured: 7 of 12 genuinely ambiguous
                    # rows read `date` by one wording). So the code
                    # decides ambiguous-vs-date, and the wordings answer
                    # only what needs judgment: date-or-identifier. Both
                    # must see a date-like use; a `none` is an
                    # identifier verdict and drops the row.
                    keep = (all(s in ("ambiguous", "date") for s in said)
                            and undecidable(row["message"]))
                elif (row["family"] == "absolute" and row["lang"] == "en"
                        and undecidable(row["message"])):
                    # The mirror error: an English `date` row carrying a
                    # string the rule calls undecidable is mislabelled
                    # by construction, whatever the wordings say.
                    keep = False
                else:
                    keep = all(s == row["form"] for s in said)
                counts["keep" if keep else "drop"] += 1
                sink.write(json.dumps({
                    **row,
                    "verdict": "keep" if keep else "drop",
                    "readings": said,
                }, ensure_ascii=False) + "\n")
            judged = counts["keep"] + counts["drop"]
            if judged and judged % 240 < BATCH:
                print(f"  {judged}/{len(pool)}  keep {counts['keep']}  "
                      f"drop {counts['drop']}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool_:
        list(pool_.map(work, enumerate(batches)))

    if counts["failstreak"] >= 5:
        raise SystemExit("aborted after 5 straight failures: a service is "
                         "down, not a bad batch.")
    total = counts["keep"] + counts["drop"]
    print(f"\njudged {total}: keep {counts['keep']}, drop {counts['drop']} "
          f"({100 * counts['drop'] / max(1, total):.1f}%) -> {out_path}")


if __name__ == "__main__":
    main()
