"""The hole in the training data: messages that ask for several things.

    python pipeline/gap_multi.py --target 4000 [--workers 4]

Round one's grid asked for two or three requests in one family and got
mostly two: of 14,283 rows, 86 carry three requests or more. A live
Italian question naming three capabilities at once — the weather, the
client list and a document's images — routes to a collision, because the
three of them score within a hundredth of each other and nothing in the
seat's training taught it to hand back three lines.

So this fills that cell and nothing else: exactly N independent requests
per message, N drawn from two, three and four, each about a different
subject, in five languages, with the request lines in the message's own
language because that is what round two asks the seat to write.

Written as they arrive: a stopped run keeps what it had, and running it
again appends.
"""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx

from generate import DOMAINS, LANGUAGES, parse
from sampling import body

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8021/v1/chat/completions"

# How many requests one message carries, and how much of the run each
# share takes. Three is the shape that broke live, four is the one nothing
# has ever seen, and two is here so the model does not learn that "several"
# always means three.
COUNTS = {2: 0.25, 3: 0.45, 4: 0.30}
BATCH = 8
# Eight examples of up to four requests each, plus the message that carries
# them, measured against the 27B with thinking off.
MAX_TOKENS = 2600


def examples(language: str, k: int = 4) -> str:
    """Worked examples for the format, drawn from rows in OTHER languages
    than the one being asked for.

    The format is what they teach. Same-language examples get copied:
    an uncertain model reuses the words it was shown, and a copied request
    line is a training row whose message and answer were written by two
    different questions."""
    rows = [json.loads(line) for line in
            (ROOT / "seed" / "golden.jsonl").read_text().splitlines() if line]
    others = [r for r in rows if r["lang"] != language and len(r["requests"]) > 1]
    picked = random.sample(others, min(k, len(others)))
    return "\n\n".join(
        f"MESSAGE: {r['message']}\nREQUESTS: {' | '.join(r['requests'])}"
        for r in picked
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--out", default="data/raw_multi.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    prompt_path = ROOT / "prompts" / "multi_request.md"
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # One plan drawn up front, shuffled, so a run stopped early is still
    # balanced across languages and counts rather than deep in the first
    # cell of the grid.
    plan: list[tuple[str, int]] = []
    per_language = args.target / len(LANGUAGES)
    for lang in LANGUAGES:
        for count, share in COUNTS.items():
            plan += [(lang, count)] * max(1, round(per_language * share / BATCH))
    random.shuffle(plan)

    lock = Lock()
    written = 0
    kept_by = {}
    started = time.perf_counter()
    client = httpx.Client()
    sink = out_path.open("a", encoding="utf-8")

    def one(job: tuple[int, tuple[str, int]]) -> None:
        nonlocal written
        index, (lang, count) = job
        if written >= args.target:
            return
        # Read per batch, never once at startup: a run this long outlives
        # the prompt that started it, and a correction that needs a restart
        # to take effect is a correction nobody made.
        prompt = prompt_path.read_text(encoding="utf-8").format(
            batch_size=BATCH,
            output_language=LANGUAGES[lang],
            count=count,
            domains=", ".join(random.sample(DOMAINS, 6)),
            examples=examples(lang),
        )
        try:
            reply = client.post(URL, json=body(prompt, index, MAX_TOKENS),
                                timeout=None)
            reply.raise_for_status()
            said = reply.json()["choices"][0]["message"]["content"] or ""
        except Exception as err:
            with lock:
                print(f"  batch {index} {lang}/{count}: {err}", flush=True)
            return

        # A message that came back with the wrong number of requests is
        # dropped rather than kept as a lesser example: this run exists to
        # fill one cell, and a two-request row filed under four teaches the
        # count is negotiable.
        rows = [r for r in parse(said) if len(r["requests"]) == count]
        with lock:
            for row in rows:
                row |= {"lang": lang, "family": f"multi{count}",
                        "generator": "qwen3.8-27b", "index": index}
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            written += len(rows)
            kept_by[(lang, count)] = kept_by.get((lang, count), 0) + len(rows)
            if index % 10 == 0:
                rate = written / max(1e-9, time.perf_counter() - started) * 60
                print(f"  batch {index}/{len(plan)}  kept {written}"
                      f"  {rate:.0f}/min", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, enumerate(plan)))
    sink.close()

    print(f"\nwrote {written} rows to {out_path}")
    for key in sorted(kept_by):
        print(f"  {key[0]} x{key[1]} requests: {kept_by[key]}")


if __name__ == "__main__":
    main()
