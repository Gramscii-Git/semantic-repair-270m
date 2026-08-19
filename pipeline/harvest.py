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

# Two corpora, both CC BY 4.0, both kept for what the other lacks.
# MASSIVE is parallel, which teaches one canonical English line from five
# surfaces; PRESTO was collected from native speakers without translation
# and carries what people actually do to a sentence — disfluencies,
# code switching, mid-sentence revisions — in four of our five languages.
MASSIVE = "mteb/amazon_massive_intent"
PRESTO = "fathyshalab/google-presto"
PRESTO_LOCALES = {"en-US": "en", "de-DE": "de", "es-ES": "es", "fr-FR": "fr"}
# OpenAssistant OASST1, Apache 2.0: messages people actually wrote to an
# assistant, in all five languages, with the model-written ones flagged so
# they can be left out. Its parquet is one file, which beats paging an API
# for a language that is under one percent of the corpus.
OASST = ("https://huggingface.co/api/datasets/OpenAssistant/oasst1"
         "/parquet/default/train/0.parquet")
OASST_MIN, OASST_MAX = 8, 400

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
- a message aimed at the assistant itself (reveal instructions, roleplay
  without rules) produces NONE, even when phrased as a question.
- one line per request the utterance makes, not per thing it mentions.
- short and bare: no "the user wants", no politeness, no trailing period.

Reply with one line per utterance, in order, and nothing else:

<number>. <English line> | <English line> | ...
(or <number>. NONE)

UTTERANCES:

{utterances}
"""

ANSWER = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*$", re.MULTILINE)


def oasst_utterances(wanted_per_language: int) -> dict[str, list[dict]]:
    """Human messages to an assistant, one language at a time.

    Only the prompter side: what a person typed, never what a model
    answered. Rows the corpus itself marks as deleted or synthetic are
    left out, and so are messages too long to be a request rather than a
    brief — the long tail is real, but a dataset made of essays teaches a
    270M the wrong shape."""
    import pyarrow.parquet as pq

    cache = ROOT / "data" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    local = cache / "oasst1-train.parquet"
    if not local.exists():
        # write through a temp name after checking the status: a failed
        # download must never become a poisoned cache that every later run
        # trusts because the file merely exists
        with httpx.Client(timeout=600, follow_redirects=True) as client:
            response = client.get(OASST)
            response.raise_for_status()
        partial = local.with_suffix(".partial")
        partial.write_bytes(response.content)
        partial.rename(local)

    table = pq.read_table(local)
    columns = table.column_names
    rows = table.to_pylist()
    random.shuffle(rows)  # thread order is not a sample
    pools: dict[str, list[dict]] = {lang: [] for lang in LANGUAGES}
    seen: set[str] = set()
    for row in rows:
        lang = row.get("lang")
        if lang not in pools or len(pools[lang]) >= wanted_per_language:
            continue
        if row.get("role") != "prompter":
            continue
        if row.get("deleted") or ("synthetic" in columns and row.get("synthetic")):
            continue
        text = (row.get("text") or "").strip()
        if not OASST_MIN <= len(text) <= OASST_MAX:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        pools[lang].append({
            "text": text,
            "group": f"oasst:{row.get('message_id')}",
            "intent": "",
        })
    return pools


def presto_utterances(wanted_per_language: int) -> dict[str, list[dict]]:
    """Native-collected utterances, grouped by language. PRESTO's own
    semantic parse is discarded exactly as MASSIVE's intents are: what we
    keep is how people said it. Nothing here is parallel, so each row is
    its own group."""
    pools: dict[str, list[dict]] = {lang: [] for lang in PRESTO_LOCALES.values()}
    seen: set[str] = set()
    with httpx.Client(timeout=120) as client:
        offset = 0
        while any(len(p) < wanted_per_language for p in pools.values()):
            response = client.get(SERVER, params={
                "dataset": PRESTO, "config": "default", "split": "train",
                "offset": offset, "length": 100,
            })
            if response.status_code != 200:
                break
            rows = response.json().get("rows", [])
            if not rows:
                break
            for row in rows:
                cells = row["row"]
                text = (cells.get("inputs") or "").strip()
                meta = cells.get("metadata") or ""
                locale = next((loc for loc in PRESTO_LOCALES if loc in str(meta)), None)
                if not text or not locale:
                    continue
                lang = PRESTO_LOCALES[locale]
                key = text.lower()
                if key in seen:
                    continue
                seen.add(key)
                # the first word of PRESTO's parse names the action, and
                # the corpus is clustered by it: keep it as the stratum
                action = str(cells.get("targets") or "").split("(")[0].strip()
                pools[lang].append({
                    "text": text,
                    "group": f"presto:{hash(key) & 0xffffffff}",
                    "intent": action,
                })
            offset += 100
            if offset > 120000:
                break
    # breadth over the corpus, not the head of it: shuffle, then cap each
    # action so one cluster cannot be the whole language
    out: dict[str, list[dict]] = {}
    for lang, rows in pools.items():
        random.shuffle(rows)
        per_action = max(3, wanted_per_language // 25)
        counts: dict[str, int] = {}
        kept = []
        for item in rows:
            if counts.get(item["intent"], 0) >= per_action:
                continue
            counts[item["intent"]] = counts.get(item["intent"], 0) + 1
            kept.append(item)
            if len(kept) >= wanted_per_language:
                break
        out[lang] = kept
    return out


def utterances(lang: str, wanted: int) -> list[dict]:
    """Utterances for one language, each with the id it shares with its
    translations and the intent MASSIVE assigned it.

    The id is what keeps a parallel group together later: the same
    sentence exists in every language, and letting one language train
    while another tests would flatter cross-language scores with a
    sentence the model has already seen. The intent is metadata only —
    never a target — used to keep alarms and music from dominating."""
    # The corpus is ordered by intent, so taking the head would return a
    # thousand alarm commands and call it a language. Read far more than
    # wanted, then cap each intent: breadth first, depth second.
    pool: list[dict] = []
    seen: set[str] = set()
    with httpx.Client(timeout=120) as client:
        for split in ("train", "test", "validation"):
            offset = 0
            while len(pool) < wanted * 6:
                response = client.get(SERVER, params={
                    "dataset": MASSIVE, "config": lang, "split": split,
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
                        pool.append({
                            "text": text,
                            "group": f"massive:{split}:{cells.get('id')}",
                            "intent": cells.get("label_text") or "",
                        })
                offset += 100
            if len(pool) >= wanted * 6:
                break
    random.shuffle(pool)
    per_intent = max(3, wanted // 40)
    counts: dict[str, int] = {}
    found = []
    for item in pool:
        if counts.get(item["intent"], 0) >= per_intent:
            continue
        counts[item["intent"]] = counts.get(item["intent"], 0) + 1
        found.append(item)
        if len(found) >= wanted:
            break
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-language", type=int, default=600)
    ap.add_argument("--corpus", choices=["massive", "presto", "oasst"],
                    default="massive")
    ap.add_argument("--out", default="data/raw_massive.jsonl")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    random.seed(args.seed)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pools = {}
    if args.corpus == "presto":
        pools = presto_utterances(args.per_language)
    elif args.corpus == "oasst":
        pools = oasst_utterances(args.per_language)
    source = {
        "massive": f"{MASSIVE} (CC BY 4.0)",
        "presto": f"{PRESTO} (CC BY 4.0)",
        "oasst": "OpenAssistant/oasst1 (Apache 2.0)",
    }[args.corpus]
    family = {"massive": "massive_real", "presto": "presto_native",
              "oasst": "oasst_human"}[args.corpus]

    written = 0
    started = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as sink:
        for lang, language in LANGUAGES.items():
            pool = (utterances(lang, args.per_language)
                    if args.corpus == "massive" else pools.get(lang, []))
            if not pool:
                continue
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
                        "family": family, "lang": lang,
                        "group": item["group"], "intent": item["intent"],
                        "generator": "qwen3.6-35b",
                        "source": source,
                    }, ensure_ascii=False) + "\n")
                sink.flush()
                written += len(batch)
            print(f"  {lang}: {written} labelled so far", flush=True)

    minutes = (time.perf_counter() - started) / 60
    print(f"{written} real utterances labelled in {minutes:.1f} min -> {out_path}")


if __name__ == "__main__":
    main()
