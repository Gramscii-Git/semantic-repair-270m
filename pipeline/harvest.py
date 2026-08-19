"""Labels real human utterances instead of inventing them.

    python pipeline/harvest.py --per-language 600 [--out data/raw_massive.jsonl]

MASSIVE (Amazon Science, CC BY 4.0) is an English corpus of people
talking to a voice assistant, localized into fifty more languages by
professional translators. So it is human-written rather than model-
written, and parallel rather than independently collected: the same
sentence exists in every language under one id. Both facts matter — the
first is why it is worth harvesting, the second is why its rows must be
split by that id and never by language.

We keep the utterances and discard the sixty-intent taxonomy, which is
exactly what this model does not do; the intent rides along as metadata,
so a dataset can be checked for being all alarms and music. What the
teacher adds is our own label: the requests the utterance carries, one
canonical English line each, or none.

Human phrasing is the point. A generator asked to invent messages writes
in one register however hard it is pushed; the corpus has "e scese
l'oscurità" for turn the lights on. Synthetic generation still covers
what MASSIVE has none of: vents, statements, several requests at once,
injections, code switching, self-corrections.

The utterances arrive through the datasets-server HTTP API, so nothing is
installed and nothing is cached beyond what is written here.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import httpx

from models import GENERATOR, chat

ROOT = Path(__file__).resolve().parents[1]

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}

SERVER = "https://datasets-server.huggingface.co/rows"
DATASET = "mteb/amazon_massive_intent"

BATCH = 10
MAX_TOKENS = 1200

PROMPT = """You label real user utterances for a model that turns a message
into the requests it explicitly carries.

The utterances below are in {language}. For each one, write the requests
it makes, one short canonical English line each, or NONE when it asks for
nothing.

Rules for every line:
- reuse the utterance's own words, translated into English. This is
  literal: translate, never rephrase, never replace a word with a
  near-synonym.
- keep every constraint the utterance carries — a time, a name, a number,
  a room, "today", "now".
- a question is a request, including an indirect one: restate it as the
  information it needs.
- a statement, a mood or a complaint with nothing asked produces NONE.
- one line per request the utterance makes, not per thing it mentions.
- short and bare: no "the user wants", no politeness, no trailing period.

Reply with one line per utterance, in order, and nothing else:

<number>. <English line> | <English line> | ...
(or <number>. NONE)

UTTERANCES:

{utterances}
"""

ANSWER = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*$", re.MULTILINE)


def utterances(lang: str, wanted: int) -> list[dict]:
    """Utterances for one language, each with the id it shares with its
    translations and the intent MASSIVE assigned it.

    The id is what keeps a parallel group together later: the same
    sentence exists in every language, and letting one language train
    while another tests would flatter cross-language scores with a
    sentence the model has already seen. The intent is metadata only —
    never a target — used to keep alarms and music from dominating."""
    found: list[dict] = []
    seen: set[str] = set()
    with httpx.Client(timeout=120) as client:
        for split in ("train", "test", "validation"):
            offset = 0
            while len(found) < wanted:
                response = client.get(SERVER, params={
                    "dataset": DATASET, "config": lang, "split": split,
                    "offset": offset, "length": 100,
                })
                if response.status_code != 200:
                    break
                rows = response.json().get("rows", [])
                if not rows:
                    break
                for row in rows:
                    cells = row["row"]
                    text = (cells.get("text") or "").strip()
                    key = text.lower()
                    if text and key not in seen:
                        seen.add(key)
                        found.append({
                            "text": text,
                            "group": f"massive:{split}:{cells.get('id')}",
                            "intent": cells.get("label_text") or "",
                        })
                offset += 100
            if len(found) >= wanted:
                break
    return found[:wanted]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-language", type=int, default=600)
    ap.add_argument("--out", default="data/raw_massive.jsonl")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    random.seed(args.seed)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    started = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as sink:
        for lang, language in LANGUAGES.items():
            pool = utterances(lang, args.per_language)
            print(f"  {lang}: {len(pool)} utterances drawn", flush=True)
            for start in range(0, len(pool), BATCH):
                batch = pool[start:start + BATCH]
                listed = "\n".join(f"{i}. {item['text']}"
                                   for i, item in enumerate(batch, 1))
                filled = (PROMPT.replace("{language}", language)
                                .replace("{utterances}", listed))
                try:
                    answer = chat(GENERATOR,
                                  [{"role": "user", "content": filled}],
                                  MAX_TOKENS)
                except Exception as e:
                    print(f"    batch at {start}: {e}", flush=True)
                    continue
                labels = {int(n): text.strip()
                          for n, text in ANSWER.findall(answer)}
                if len(labels) != len(batch):
                    continue
                for index, item in enumerate(batch, 1):
                    raw = labels[index]
                    requests = [] if raw.upper() == "NONE" else [
                        part.strip() for part in raw.split("|") if part.strip()
                    ]
                    sink.write(json.dumps({
                        "message": item["text"], "requests": requests,
                        "family": "massive_real", "lang": lang,
                        "group": item["group"], "intent": item["intent"],
                        "generator": "qwen3.6-35b",
                        "source": "mteb/amazon_massive_intent (CC BY 4.0)",
                    }, ensure_ascii=False) + "\n")
                sink.flush()
                written += len(batch)
            print(f"  {lang}: {written} labelled so far", flush=True)

    minutes = (time.perf_counter() - started) / 60
    print(f"{written} real utterances labelled in {minutes:.1f} min -> {out_path}")


if __name__ == "__main__":
    main()
