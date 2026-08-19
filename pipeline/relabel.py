"""The second teacher: attacks the label ceiling the judge cannot see.

    python pipeline/relabel.py [--in data/dataset_t1.jsonl] [--out data/dataset_t1_consensus.jsonl]

The judge's measured blind spot is near-synonym substitution (10/21
caught), and geometry cannot catch it either: a line that says "coffee
machine" for "brewer" still sits closest to its own message. What does
catch it is a second, different teacher labelling the same message
independently: two models rarely pick the same wrong synonym.

Every example is re-labelled by the 27B (never the 35B that wrote it).
Agreement is judged line by line after folding case and articles:

- both said no request        -> keep
- same lines, same order      -> keep
- same lines, minor variation -> keep the FIRST teacher's wording (the
  dataset stays one voice), but the agreement is what admits it
- anything else               -> drop, and write the pair to the
  disagreements file: it is half a preference pair for the DPO stage,
  not waste

Run it when the 35B is idle: the two teachers never share a phase.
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

PROMPT = (ROOT / "pipeline").parent / "prompts" / "relabel.md"

ANSWER = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*$", re.MULTILINE)

ARTICLES = {"the", "a", "an", "my", "me", "please"}


def canon(line: str) -> str:
    words = re.findall(r"[a-zà-ÿ0-9']+", line.lower())
    return " ".join(w for w in words if w not in ARTICLES)


def agrees(first: list[str], second: list[str]) -> bool:
    if len(first) != len(second):
        return False
    return all(canon(a) == canon(b) for a, b in zip(first, second))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source", default="data/dataset_t1.jsonl")
    ap.add_argument("--out", default="data/dataset_t1_consensus.jsonl")
    ap.add_argument("--disagreements", default="data/preference_pairs.jsonl")
    args = ap.parse_args()

    prompt = PROMPT.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in
            (ROOT / args.source).read_text(encoding="utf-8").splitlines() if line]

    kept, dropped = 0, 0
    started = time.perf_counter()
    out_path = ROOT / args.out
    pairs_path = ROOT / args.disagreements
    with out_path.open("w", encoding="utf-8") as sink, \
         pairs_path.open("w", encoding="utf-8") as pairs:
        for start in range(0, len(rows), BATCH):
            batch = rows[start:start + BATCH]
            listed = "\n".join(
                f"{i}. ({LANGUAGES[row['lang']]}) {row['message']}"
                for i, row in enumerate(batch, 1))
            filled = prompt.replace("{utterances}", listed)
            try:
                answer = chat(GENERATOR_ALT,
                              [{"role": "user", "content": filled}],
                              MAX_TOKENS)
            except Exception as e:
                print(f"  batch at {start}: {e}", flush=True)
                continue
            labels = {int(n): text.strip()
                      for n, text in ANSWER.findall(answer)}
            if len(labels) != len(batch):
                continue
            for index, row in enumerate(batch, 1):
                raw = labels[index]
                second = [] if raw.upper().rstrip(".") == "NONE" else [
                    part.strip() for part in raw.split("|") if part.strip()]
                if agrees(row["requests"], second):
                    row["consensus"] = "agreed"
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kept += 1
                else:
                    pairs.write(json.dumps({
                        "message": row["message"], "lang": row["lang"],
                        "first": row["requests"], "second": second,
                        "family": row.get("family", ""),
                    }, ensure_ascii=False) + "\n")
                    dropped += 1
            sink.flush(), pairs.flush()
            done = start + len(batch)
            if done % 200 < BATCH:
                print(f"  {done}/{len(rows)}  agreed {kept}  "
                      f"disagreed {dropped}  "
                      f"{(time.perf_counter() - started) / done:.2f}s/example",
                      flush=True)

    total = kept + dropped
    print(f"consensus: {kept}/{total} agreed "
          f"({100 * kept / max(total, 1):.0f}%) -> {out_path}")
    print(f"disagreements -> {pairs_path} (DPO raw material)")


if __name__ == "__main__":
    main()
