"""The hole L1 leaves behind: rewrites that keep the time they were given.

    python pipeline/gap_temporal.py --target 1800 [--workers 4]

Round one's mix teaches the seat to destroy them. Measured on
`train/data_v14/train.jsonl`: of the rows whose message names a moment and
asks for something, 475 carry it through to the target and only 204 of
those are outside English — 72 Italian, 51 Spanish, 43 German, 41 French.
Removing the rows that taught destruction was the first half; a seat with
204 examples of what to do instead has not been taught the second.

The engine resolves the date itself, exactly, in `sdg/dates.py`: a weekday
is arithmetic, a month is a range, Easter is a formula. So the seat must
never compute one. What it must do is hand the phrase on untouched, and
that is the only thing this run generates.

Nothing the generator writes is trusted. Every row has to name WHICH
expression carries the time, and that expression has to appear in the
message and in a request line, compared the way the gate compares. A row
that fails is dropped rather than repaired.

The gate battery is held out here by construction: it asks about business
records (invoices, meetings, deliveries, staff) while these rows draw from
the everyday domains, and every generated message is checked against it
anyway. A gate whose questions were trained on measures memory.

Written as they arrive: a stopped run keeps what it had, and running it
again appends.
"""

import argparse
import json
import random
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx

from generate import DOMAINS, LANGUAGES
from sampling import body

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8021/v1/chat/completions"

# The shapes a date takes, and how much of the run each takes. Weekdays and
# holidays lead because they are the two the seat was measured destroying:
# "martedì scorso" came back "yesterday", "prima di Pasqua" came back
# "before Christmas".
FAMILIES = {
    "a weekday in the past, like 'last Tuesday'": 0.18,
    "a named holiday, like Easter or Christmas": 0.15,
    "yesterday, today or tomorrow": 0.12,
    "a period like 'last week', 'last month', 'this year'": 0.15,
    "a month by name": 0.10,
    "an explicit day and month, like '18 July'": 0.10,
    "a range between two days or two months": 0.10,
    "a phrase that bounds and orders at once, like 'the last meeting "
    "before Easter'": 0.10,
}
BATCH = 8
# Eight examples of three lines each, measured against the 27B with
# thinking off.
MAX_TOKENS = 2200

BLOCK = re.compile(
    r"MESSAGE:\s*(?P<message>.+?)\s*\n+"
    r"PHRASE:\s*(?P<phrase>.+?)\s*\n+"
    r"REQUESTS:\s*(?P<requests>.+?)\s*(?=\nMESSAGE:|\Z)",
    re.DOTALL,
)


def flattened(text: str) -> str:
    """Text as the gate compares it: case and accents removed.

    Folded because a model that writes "Pasqua" as "pasqua" has kept the
    phrase. What this checks is the phrase being REPLACED, not respelled.
    """
    lowered = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in lowered if unicodedata.category(c) != "Mn")


def held_out() -> set[str]:
    """Every gate question, flattened, so no row can be generated onto the
    bench that will later grade it."""
    path = ROOT / "data" / "date_gate_500.jsonl"
    if not path.exists():
        return set()
    return {
        flattened(json.loads(line)["question"])
        for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    }


def examples(language: str, k: int = 3) -> str:
    """Worked examples for the format, drawn from rows in OTHER languages.

    The format is what they teach. Same-language examples get copied: an
    uncertain model reuses the words it was shown, and a copied message is
    a training row nobody wrote."""
    rows = [json.loads(line) for line in
            (ROOT / "seed" / "golden.jsonl").read_text().splitlines() if line]
    others = [r for r in rows if r["lang"] != language and r["requests"]]
    picked = random.sample(others, min(k, len(others)))
    return "\n\n".join(
        f"MESSAGE: {r['message']}\nPHRASE: <the time expression, if this one "
        f"had carried a time>\nREQUESTS: {' | '.join(r['requests'])}"
        for r in picked
    )


def parse(text: str, gate: set[str]) -> list[dict]:
    """Every MESSAGE/PHRASE/REQUESTS block that holds up.

    Four checks, and each of them drops the row where it is found. A row
    whose phrase is not in its own message would count as a failure against
    every model ever trained on it."""
    out = []
    for match in BLOCK.finditer(text):
        message = match.group("message").strip()
        phrase = match.group("phrase").strip()
        requests = [r.strip() for r in match.group("requests").split("|")]
        requests = [r for r in requests if r]
        if not requests or len(message) < 15 or len(phrase) < 3:
            continue
        flat_message, flat_phrase = flattened(message), flattened(phrase)
        # The phrase has to be IN the message the generator wrote.
        if flat_phrase not in flat_message:
            continue
        # And it has to SURVIVE into a request line: that survival is the
        # whole lesson, and a row that does not show it teaches nothing.
        if not any(flat_phrase in flattened(r) for r in requests):
            continue
        if flat_message in gate:
            continue
        out.append({"message": message, "phrase": phrase, "requests": requests})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1800)
    ap.add_argument("--out", default="data/raw_temporal.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    prompt_path = ROOT / "prompts" / "temporal_request.md"
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gate = held_out()
    print(f"{len(gate)} domande del banco tenute fuori")

    # One plan drawn up front and shuffled, so a run stopped early is still
    # balanced across languages and families rather than deep in the first
    # cell of the grid.
    plan: list[tuple[str, str]] = []
    per_language = args.target / len(LANGUAGES)
    for lang in LANGUAGES:
        for family, share in FAMILIES.items():
            plan += [(lang, family)] * max(1, round(per_language * share / BATCH))
    random.shuffle(plan)

    lock = Lock()
    written = 0
    seen: set[str] = set(gate)
    kept_by: dict[str, int] = {}
    started = time.perf_counter()
    client = httpx.Client()
    sink = out_path.open("a", encoding="utf-8")

    def one(job: tuple[int, tuple[str, str]]) -> None:
        nonlocal written
        index, (lang, family) = job
        if written >= args.target:
            return
        # Read per batch, never once at startup: a run this long outlives
        # the prompt that started it, and a correction that needs a restart
        # to take effect is a correction nobody made.
        prompt = prompt_path.read_text(encoding="utf-8").format(
            batch_size=BATCH,
            output_language=LANGUAGES[lang],
            family=family,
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
                print(f"  batch {index} {lang}: {err}", flush=True)
            return

        rows = parse(said, gate)
        with lock:
            for row in rows:
                key = flattened(row["message"])
                if key in seen:
                    continue
                seen.add(key)
                row |= {"lang": lang, "family": family,
                        "generator": "qwen3.8-27b", "index": index}
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                kept_by[lang] = kept_by.get(lang, 0) + 1
            sink.flush()
            if index % 10 == 0:
                rate = written / max(1e-9, time.perf_counter() - started) * 60
                print(f"  batch {index}/{len(plan)}  kept {written}"
                      f"  {rate:.0f}/min", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, enumerate(plan)))
    sink.close()

    print(f"\nwrote {written} rows to {out_path}")
    for key in sorted(kept_by):
        print(f"  {key}: {kept_by[key]}")


if __name__ == "__main__":
    main()
