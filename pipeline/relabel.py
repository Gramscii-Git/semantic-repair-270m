"""The second teacher: attacks the label ceiling the judge cannot see.

    python pipeline/relabel.py [--in data/dataset_full.jsonl] [--out data/dataset_v1.jsonl]

The judge's measured blind spot is near-synonym substitution (10/21
caught), and geometry cannot catch it either: a line that says "coffee
machine" for "brewer" still sits closest to its own message. What does
catch it is a second, different teacher labelling the same message
independently: two models rarely pick the same wrong synonym.

Every example is re-labelled by the 27B (never the 35B that wrote it).
Agreement is judged as a MULTISET of canonical lines — same requests in
a different order is still agreement, because both teachers read the
same message and the kept wording (and order) stays the first teacher's.

- both said no request           -> keep
- same lines, any order          -> keep the FIRST teacher's wording
- anything else                  -> the pair goes to the disagreements
  file: half a preference pair for the DPO stage, not waste
- a single row whose relabel answer stays unparseable after retries and
  splits -> disagreements file with note "unparseable", so DPO can skip
  it and the row count still balances

Completeness by construction, exactly like judge.py: every input row
lands in exactly one of the two output files, both rows carry the
absolute input index, and resume reads the indices already present in
EITHER file. Transport errors never advance the cursor: the same batch
is retried until the server answers (the afternoon guard restarts the
server if it stays down). Run it when the 35B is idle: the two teachers
never share a phase.
"""

import argparse
import json
import re
import time
from pathlib import Path

from models import GENERATOR_ALT, chat

ROOT = Path(__file__).resolve().parents[1]

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}

BATCH = 10
MAX_TOKENS = 1200
# a batch of ten answers in ~45s on the 27B; five minutes of silence
# means a wedged server, and surfacing that beats waiting thirty
TIMEOUT = 300

PROMPT = ROOT / "prompts" / "relabel.md"

ANSWER = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*$", re.MULTILINE)

ARTICLES = {"the", "a", "an", "my", "me", "please"}


def canon(line: str) -> str:
    words = re.findall(r"[a-zà-ÿ0-9']+", line.lower())
    return " ".join(w for w in words if w not in ARTICLES)


def agrees(first: list[str], second: list[str]) -> bool:
    """Multiset equality on canonical forms: order carries no meaning
    here (a message with two requests admits both orders), and an
    order-sensitive check was measured to expose 7.7% of rows — the
    multi-request families, the rarest ones — to false disagreement."""
    if len(first) != len(second):
        return False
    return sorted(map(canon, first)) == sorted(map(canon, second))


def ask(prompt: str) -> str:
    while True:
        try:
            return chat(GENERATOR_ALT,
                        [{"role": "user", "content": prompt}],
                        MAX_TOKENS, timeout=TIMEOUT)
        except Exception as e:
            print(f"  server trouble, same batch retried in 30s: {e}",
                  flush=True)
            time.sleep(30)


def parse_label(raw: str) -> list[str]:
    if raw.upper().rstrip(".") == "NONE":
        return []
    return [part.strip() for part in raw.split("|") if part.strip()]


class Sinks:
    def __init__(self, out: Path, pairs: Path, resume: bool):
        mode = "a" if resume else "w"
        self.kept_file = out.open(mode, encoding="utf-8")
        self.pairs_file = pairs.open(mode, encoding="utf-8")
        self.kept = 0
        self.dropped = 0

    def keep(self, index: int, row: dict) -> None:
        row["index"] = index
        row["consensus"] = "agreed"
        self.kept_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.kept += 1

    def drop(self, index: int, row: dict, second: list[str],
             note: str = "") -> None:
        record = {
            "index": index,
            "message": row["message"], "lang": row["lang"],
            "first": row["requests"], "second": second,
            "family": row.get("family", ""),
        }
        if note:
            record["note"] = note
        self.pairs_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.dropped += 1

    def flush(self) -> None:
        self.kept_file.flush()
        self.pairs_file.flush()


def settle(prompt: str, pairs: list[tuple[int, dict]], sinks: Sinks) -> None:
    """Relabel these (index, row) pairs, whatever it takes: two tries at
    full size, then halves, then a single unparseable row goes to the
    disagreements file flagged as such — never a silent hole."""
    listed = "\n".join(
        f"{i}. ({LANGUAGES[row['lang']]}) {' '.join(str(row['message']).split())}"
        for i, (_, row) in enumerate(pairs, 1))
    filled = prompt.replace("{utterances}", listed)
    for _ in range(2):
        answer = ask(filled)
        labels = {int(n): text.strip() for n, text in ANSWER.findall(answer)
                  if 1 <= int(n) <= len(pairs)}
        if len(labels) == len(pairs):
            for offset, (index, row) in enumerate(pairs, 1):
                second = parse_label(labels[offset])
                if agrees(row["requests"], second):
                    sinks.keep(index, row)
                else:
                    sinks.drop(index, row, second)
            sinks.flush()
            return
    if len(pairs) > 1:
        middle = (len(pairs) + 1) // 2
        print(f"  misaligned answers, splitting {len(pairs)} rows",
              flush=True)
        settle(prompt, pairs[:middle], sinks)
        settle(prompt, pairs[middle:], sinks)
        return
    index, row = pairs[0]
    print(f"  row {index}: relabel unparseable, sent to disagreements",
          flush=True)
    sinks.drop(index, row, [], note="unparseable")
    sinks.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source", default="data/dataset_full.jsonl")
    ap.add_argument("--out", default="data/dataset_v1.jsonl")
    ap.add_argument("--disagreements", default="data/preference_pairs.jsonl")
    args = ap.parse_args()

    prompt = PROMPT.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in
            (ROOT / args.source).read_text(encoding="utf-8").splitlines()
            if line]
    out_path = ROOT / args.out
    pairs_path = ROOT / args.disagreements

    seen: set[int] = set()
    for path in (out_path, pairs_path):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line:
                    seen.add(json.loads(line).get("index", -1))
    seen.discard(-1)
    pending = [(i, row) for i, row in enumerate(rows) if i not in seen]
    if seen:
        print(f"  resuming: {len(seen)} already settled, "
              f"{len(pending)} to go", flush=True)

    sinks = Sinks(out_path, pairs_path, resume=bool(seen))
    started = time.perf_counter()
    for start in range(0, len(pending), BATCH):
        settle(prompt, pending[start:start + BATCH], sinks)
        done = sinks.kept + sinks.dropped
        if done and done % 200 < BATCH:
            print(f"  {len(seen) + done}/{len(rows)}  agreed {sinks.kept}  "
                  f"disagreed {sinks.dropped}  "
                  f"{(time.perf_counter() - started) / done:.2f}s/example",
                  flush=True)
    sinks.kept_file.close()
    sinks.pairs_file.close()

    total = sinks.kept + sinks.dropped
    print(f"consensus: {sinks.kept}/{total} agreed "
          f"({100 * sinks.kept / max(total, 1):.0f}%) -> {out_path}")
    print(f"disagreements -> {pairs_path} (DPO raw material)")


if __name__ == "__main__":
    main()
