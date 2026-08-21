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


def hf_headers() -> dict[str, str]:
    """The datasets-server rate-limits anonymous callers hard (a real 429
    arrived after 61 pages in testing); the locally stored HF token, when
    present, buys the authenticated quota."""
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.exists():
        token = token_path.read_text(encoding="utf-8").strip()
        if token:
            return {"Authorization": f"Bearer {token}"}
    return {}


def page(client: httpx.Client, params: dict) -> dict:
    """One datasets-server page, insisting: transient transport errors
    and 429s are retried with backoff, because a silent `break` on a
    rate limit would truncate the pool and call it a corpus. Only a
    persistently failing server raises — loud beats quietly small."""
    for attempt in range(8):
        try:
            response = client.get(SERVER, params=params)
        except httpx.HTTPError as e:
            print(f"    transient at offset {params.get('offset')}: {e}; "
                  "retry in 15s", flush=True)
            time.sleep(15)
            continue
        if response.status_code == 200:
            return response.json()
        if response.status_code == 429:
            time.sleep(45)
            continue
        print(f"    HTTP {response.status_code} at offset "
              f"{params.get('offset')}; retry in 10s", flush=True)
        time.sleep(10)
    raise RuntimeError(f"datasets-server still failing after retries: {params}")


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
    # The corpus is ordered action-first in blocks of thousands (measured:
    # offset 0 is all Create_note, 60000 all Log_exercise), so stopping
    # when the RAW pools look full means stopping after a handful of
    # actions and then capping them — a few hundred rows per language
    # dressed up as twelve hundred. The cap must apply WHILE collecting,
    # and the walk must cover the whole corpus (num_rows_total, not a
    # hardcoded ceiling): only post-cap fullness may end it early.
    per_action = max(3, wanted_per_language // 25)
    pools: dict[str, list[dict]] = {lang: [] for lang in PRESTO_LOCALES.values()}
    counts: dict[str, dict[str, int]] = {lang: {} for lang in pools}
    seen: set[str] = set()
    with httpx.Client(timeout=120, headers=hf_headers()) as client:
        offset, total = 0, None
        while any(len(p) < wanted_per_language for p in pools.values()):
            if total is not None and offset >= total:
                break
            body = page(client, {
                "dataset": PRESTO, "config": "default", "split": "train",
                "offset": offset, "length": 100,
            })
            total = body.get("num_rows_total", total)
            rows = body.get("rows", [])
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
                if len(pools[lang]) >= wanted_per_language:
                    continue
                key = text.lower()
                if key in seen:
                    continue
                # the first word of PRESTO's parse names the action, and
                # the corpus is clustered by it: keep it as the stratum
                action = str(cells.get("targets") or "").split("(")[0].strip()
                if counts[lang].get(action, 0) >= per_action:
                    continue
                seen.add(key)
                counts[lang][action] = counts[lang].get(action, 0) + 1
                pools[lang].append({
                    "text": text,
                    "group": f"presto:{hash(key) & 0xffffffff}",
                    "intent": action,
                })
            offset += 100
            time.sleep(0.2)  # 2.7k pages: pace them, courtesy beats a 429
    for lang, rows in pools.items():
        random.shuffle(rows)
        print(f"    presto {lang}: {len(rows)} rows over "
              f"{len(counts[lang])} actions", flush=True)
    return pools


def utterances(lang: str, wanted: int,
               keep_groups: set[str] | None = None) -> list[dict]:
    """Utterances for one language, each with the id it shares with its
    translations and the intent MASSIVE assigned it.

    The id is what keeps a parallel group together later: the same
    sentence exists in every language, and letting one language train
    while another tests would flatter cross-language scores with a
    sentence the model has already seen. The intent is metadata only —
    never a target — used to keep alarms and music from dominating.

    keep_groups bypasses the shuffle-and-cap entirely and returns
    exactly the rows sharing those parallel ids: the CPT probe uses it
    so every language is measured on the SAME sentences, which is the
    only way a perplexity gap is a language gap and not a sample gap."""
    # The corpus is ordered by intent, so any early exit excludes whole
    # intents — and the SAME intents in every language, because the
    # ordering is shared (measured: a wanted*6 head had zero qa_factoid,
    # zero email_*, zero recommendation_* in all five languages). The
    # splits are small (~16k rows per language); read them whole, then
    # shuffle and cap each intent: breadth first, depth second.
    pool: list[dict] = []
    seen: set[str] = set()
    with httpx.Client(timeout=120, headers=hf_headers()) as client:
        for split in ("train", "test", "validation"):
            offset, total = 0, None
            while total is None or offset < total:
                body = page(client, {
                    "dataset": MASSIVE, "config": lang, "split": split,
                    "offset": offset, "length": 100,
                })
                total = body.get("num_rows_total", total)
                rows = body.get("rows", [])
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
                time.sleep(0.2)
    if keep_groups is not None:
        return [item for item in pool if item["group"] in keep_groups]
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


def local_utterances(path: Path) -> dict[str, list[dict]]:
    """A corpus already on disk, one utterance per line, grouped by its own
    language field. Used for material harvested elsewhere: the labelling
    below neither knows nor cares where an utterance came from, only that
    it is something a person really wrote."""
    pools: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        pools.setdefault(row["lang"], []).append(row)
    return pools


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-language", type=int, default=600)
    ap.add_argument("--corpus", choices=["massive", "presto", "oasst", "wave1"],
                    default="massive")
    ap.add_argument("--out", default="data/raw_massive.jsonl")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    random.seed(args.seed)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pools = {}
    if args.corpus == "wave1":
        pools = local_utterances(ROOT / "data" / "wave1_multi_source.jsonl")
    elif args.corpus == "presto":
        pools = presto_utterances(args.per_language)
    elif args.corpus == "oasst":
        pools = oasst_utterances(args.per_language)
    source = {
        "massive": f"{MASSIVE} (CC BY 4.0)",
        "presto": f"{PRESTO} (CC BY 4.0)",
        "oasst": "OpenAssistant/oasst1 (Apache 2.0)",
        "wave1": "Gramscii/gramscii-wave1-dataset (internal)",
    }[args.corpus]
    family = {"massive": "massive_real", "presto": "presto_native",
              "oasst": "oasst_human", "wave1": "wave1_multi"}[args.corpus]

    written = 0
    started = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as sink:
        for lang, language in LANGUAGES.items():
            pool = (utterances(lang, args.per_language)
                    if args.corpus == "massive" else pools.get(lang, []))
            pool = pool[:args.per_language] if args.per_language else pool
            if not pool:
                continue
            print(f"  {lang}: {len(pool)} utterances drawn", flush=True)
            for start in range(0, len(pool), BATCH):
                batch = pool[start:start + BATCH]
                # fold each text onto one line: 4.5% of OASST prompts
                # carry newlines, and an unfolded one masquerades as an
                # extra numbered item, shifting every label after it —
                # and the fold matches the surface render.py trains on
                listed = "\n".join(f"{i}. {' '.join(item['text'].split())}"
                                   for i, item in enumerate(batch, 1))
                filled = (PROMPT.replace("{language}", language)
                                .replace("{utterances}", listed))
                labels = {}
                for attempt in range(3):
                    try:
                        answer = chat(GENERATOR,
                                      [{"role": "user", "content": filled}],
                                      MAX_TOKENS, timeout=300)
                    except Exception as e:
                        print(f"    batch at {start}: {e}; retry in 20s",
                              flush=True)
                        time.sleep(20)
                        continue
                    labels = {int(n): text.strip()
                              for n, text in ANSWER.findall(answer)}
                    if len(labels) == len(batch):
                        break
                if len(labels) != len(batch):
                    print(f"    batch at {start}: dropped after 3 tries",
                          flush=True)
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
