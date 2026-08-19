"""Audits raw examples with a model that did not write them.

    python pipeline/judge.py [--in data/raw.jsonl] [--out data/judged.jsonl]

Ten examples per call: the verdict is two words against explicit rules, so
the prompt is what costs, and sending it once for ten examples rather than
ten times is the whole difference between a pilot that runs in minutes and
one that runs overnight. A batch whose verdict lines do not line up with
its examples is rejected whole rather than guessed at.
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
# which measured 0.98s: a batch whose verdicts do not line up is dropped
# whole, and forty is twice the loss for a quarter of a second.
BATCH = 20
MAX_TOKENS = 1400

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}

VERDICT = re.compile(r"^\s*(\d+)\s*[.)]\s*(ACCEPT|REJECT)\b[ \-–—:]*(.*)$",
                     re.MULTILINE | re.IGNORECASE)


def render(rows: list[dict]) -> str:
    out = []
    for index, row in enumerate(rows, 1):
        requests = " | ".join(row["requests"]) if row["requests"] else "NONE"
        out.append(f"{index}. ({LANGUAGES[row['lang']]}) "
                   f"MESSAGE: {row['message']}\n   REQUESTS: {requests}")
    return "\n".join(out)


def verdicts(answer: str, size: int) -> dict[int, tuple[str, str]]:
    found = {}
    for number, verdict, reason in VERDICT.findall(answer):
        index = int(number)
        if 1 <= index <= size:
            found[index] = (verdict.upper(), reason.strip())
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source", default="data/raw.jsonl")
    ap.add_argument("--out", default="data/judged.jsonl")
    args = ap.parse_args()

    prompt = (ROOT / "prompts" / "judge.md").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in
            (ROOT / args.source).read_text(encoding="utf-8").splitlines() if line]
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: whatever is already judged stays judged, so a restarted run
    # (a crashed server, a stopped machine) picks up where it left off
    # instead of paying the hours again.
    done = 0
    if out_path.exists():
        done = sum(1 for line in out_path.read_text(encoding="utf-8")
                   .splitlines() if line)
        done -= done % BATCH  # an interrupted batch is redone whole
    if done:
        print(f"  resuming after {done} already judged", flush=True)
        rows_all = rows
        rows = rows_all[done:]

    accepted = 0
    started = time.perf_counter()
    with out_path.open("a" if done else "w", encoding="utf-8") as sink:
        for start in range(0, len(rows), BATCH):
            batch = rows[start:start + BATCH]
            filled = prompt.replace("{examples}", render(batch))
            try:
                answer = chat(JUDGE, [{"role": "user", "content": filled}],
                              MAX_TOKENS)
            except Exception as e:
                print(f"  batch at {start}: {e}", flush=True)
                continue
            found = verdicts(answer, len(batch))
            if len(found) != len(batch):
                print(f"  batch at {start}: {len(found)}/{len(batch)} verdicts, "
                      "batch dropped", flush=True)
                continue
            for index, row in enumerate(batch, 1):
                verdict, reason = found[index]
                row["verdict"] = verdict
                row["reason"] = reason
                accepted += verdict == "ACCEPT"
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            progress = start + len(batch)
            print(f"  judged {progress:>5}/{len(rows)}  accepted {accepted:>5}  "
                  f"{(time.perf_counter() - started) / progress:.2f}s/example",
                  flush=True)

    minutes = (time.perf_counter() - started) / 60
    print(f"{accepted}/{len(rows)} accepted in {minutes:.1f} min -> {out_path}")


if __name__ == "__main__":
    main()
