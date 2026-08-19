"""Audits raw examples with a model that did not write them.

    python pipeline/judge.py [--in data/raw.jsonl] [--out data/judged.jsonl]

Twenty examples per call: the verdict is two words against explicit rules,
so the prompt is what costs, and sending it once for twenty examples
rather than twenty times is the whole difference between a pilot that
runs in minutes and one that runs overnight.

Completeness by construction: every output row carries the absolute input
index, and every consumed input row produces exactly one output row. A
batch whose verdict lines do not line up is retried, then split in half,
down to single rows that get an explicit synthetic REJECT — never a
silent hole. Transport errors never advance the cursor: the same batch is
retried until the server answers (a supervising guard restarts the server
if it stays down). Resume therefore reads the indices already present in
the output and judges only what is missing; an output written by an older
version of this script (rows without an index) is not trusted for resume
and gets re-judged.
"""

import argparse
import json
import re
import time
from pathlib import Path

from models import JUDGE, chat

ROOT = Path(__file__).resolve().parents[1]

# Twenty per call, not ten: the instruction is what costs, and spreading
# it over twenty examples measured 1.22s each against 2.30s. Not forty,
# which measured 0.98s: a misaligned batch is retried and split, and
# forty doubles that work for a quarter of a second.
BATCH = 20
MAX_TOKENS = 1400

# A batch of twenty answers in ~25s; a server that has not answered in
# three minutes is wedged, and surfacing that beats hiding it for the
# thirty minutes the default timeout would allow.
TIMEOUT = 180

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}

VERDICT = re.compile(r"^\s*(\d+)\s*[.)]\s*(ACCEPT|REJECT)\b[ \-–—:]*(.*)$",
                     re.MULTILINE | re.IGNORECASE)


def fold(text: str) -> str:
    """One line, single spaces: the surface the model is trained and
    served on (render.prompt_of does the same fold). A message with an
    embedded newline would otherwise masquerade as an extra numbered
    item and shift every verdict after it."""
    return " ".join(str(text).split())


def render(rows: list[dict]) -> str:
    out = []
    for index, row in enumerate(rows, 1):
        requests = " | ".join(row["requests"]) if row["requests"] else "NONE"
        out.append(f"{index}. ({LANGUAGES[row['lang']]}) "
                   f"MESSAGE: {fold(row['message'])}\n"
                   f"   REQUESTS: {fold(requests)}")
    return "\n".join(out)


def verdicts(answer: str, size: int) -> dict[int, tuple[str, str]]:
    found = {}
    for number, verdict, reason in VERDICT.findall(answer):
        index = int(number)
        if 1 <= index <= size:
            found[index] = (verdict.upper(), reason.strip())
    return found


def ask(prompt: str) -> str:
    """Blocks on the same batch until the server answers: a transport
    error is the server's problem to recover from (or the guard's to fix
    by restarting it), never a reason to lose twenty rows."""
    while True:
        try:
            return chat(JUDGE, [{"role": "user", "content": prompt}],
                        MAX_TOKENS, timeout=TIMEOUT)
        except Exception as e:
            print(f"  server trouble, same batch retried in 30s: {e}",
                  flush=True)
            time.sleep(30)


class Sink:
    def __init__(self, path: Path, resume: bool):
        self.handle = path.open("a" if resume else "w", encoding="utf-8")
        self.written = 0
        self.accepted = 0

    def emit(self, index: int, row: dict, verdict: str, reason: str) -> None:
        row["index"] = index
        row["verdict"] = verdict
        row["reason"] = reason
        self.handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.written += 1
        self.accepted += verdict == "ACCEPT"


def settle(prompt: str, pairs: list[tuple[int, dict]], sink: Sink) -> None:
    """Judge these (index, row) pairs, whatever it takes: two tries at
    full size, then halves, then a synthetic REJECT for a single row the
    judge cannot produce an aligned verdict for. Greedy decoding makes
    identical retries cheap insurance, and the split isolates the one
    malformed answer instead of discarding its nineteen neighbours."""
    filled = prompt.replace("{examples}", render([row for _, row in pairs]))
    for _ in range(2):
        found = verdicts(ask(filled), len(pairs))
        if len(found) == len(pairs):
            for offset, (index, row) in enumerate(pairs, 1):
                verdict, reason = found[offset]
                sink.emit(index, row, verdict, reason)
            sink.handle.flush()
            return
    if len(pairs) > 1:
        middle = (len(pairs) + 1) // 2
        print(f"  misaligned verdicts, splitting {len(pairs)} rows",
              flush=True)
        settle(prompt, pairs[:middle], sink)
        settle(prompt, pairs[middle:], sink)
        return
    index, row = pairs[0]
    print(f"  row {index}: verdict unparseable, synthetic REJECT",
          flush=True)
    sink.emit(index, row, "REJECT", "unparseable verdict (synthetic)")
    sink.handle.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source", default="data/raw.jsonl")
    ap.add_argument("--out", default="data/judged.jsonl")
    args = ap.parse_args()

    prompt = (ROOT / "prompts" / "judge.md").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in
            (ROOT / args.source).read_text(encoding="utf-8").splitlines()
            if line]
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume by indices actually present, not by line count: a line count
    # pretends output position equals input position, which stops being
    # true the moment anything is ever skipped.
    seen: set[int] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line:
                seen.add(json.loads(line).get("index", -1))
        seen.discard(-1)
    pending = [(i, row) for i, row in enumerate(rows) if i not in seen]
    if seen:
        print(f"  resuming: {len(seen)} already judged, "
              f"{len(pending)} to go", flush=True)

    sink = Sink(out_path, resume=bool(seen))
    started = time.perf_counter()
    for start in range(0, len(pending), BATCH):
        settle(prompt, pending[start:start + BATCH], sink)
        if sink.written and sink.written % 100 < BATCH:
            pace = (time.perf_counter() - started) / max(sink.written, 1)
            print(f"  judged {len(seen) + sink.written:>5}/{len(rows)}  "
                  f"accepted {sink.accepted:>5}  {pace:.2f}s/example",
                  flush=True)
    sink.handle.close()

    minutes = (time.perf_counter() - started) / 60
    print(f"{sink.accepted}/{len(pending)} accepted in {minutes:.1f} min "
          f"-> {out_path}")


if __name__ == "__main__":
    main()
