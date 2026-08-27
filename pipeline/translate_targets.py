"""The recovery pool, translated: 45,546 usable rows the language filter drops.

    uv run --with py3langid --with httpx python pipeline/translate_targets.py \
        [--limit N] [--workers 4]

`build_v15.py` keeps a row only when its target is in the language of its
question. That filter is right and its cost is measured: 45,546 rows with
a real non-English question and an English target — IT 10,628, ES 11,962,
FR 11,676, DE 11,280 — generated once, dropped every build. The generator
was told to answer in English and obeyed; the questions are good.

Recovering them is translating one-line targets, and the arithmetic of
recovering ALL of them is the point: in the keep-all mix every language
lands at roughly the English ratio of real requests to abstentions
(EN 6.8, IT 5.9, ES 6.5, FR 5.7, DE 6.2 : 1) while keeping every
abstention. The equalisation the v16 downsampling bought by breaking
no-harm arrives here by addition.

Measured on 60 rows across the four languages, 27B instruct sampling,
thinking off: 2.11 s a row sequential (~27 h for the whole pool), lines
preserved 60/60, no NO_REQUEST introduced 60/60, semantic fidelity to the
English target median cosine 0.880 (min 0.712). Language detection flags
2/60, both detector noise on short strings — which is why the gate below
exempts targets under 25 characters.

Every row is gated before it is written, and a row that fails a gate is
dropped and counted, never repaired: the pool is large enough that a
suspicious translation is cheaper to lose than to trust. The output file
is append-only and keyed by message, so a stopped run resumes by
re-reading its own result.
"""

import argparse
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx
import py3langid

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "train"))

from build_v15 import harvest, language_of, sources  # noqa: E402
from build_v17 import poisoned  # noqa: E402
from collections import Counter

URL = "http://127.0.0.1:8021/v1/chat/completions"
EMB_URL = "http://127.0.0.1:8204/v1/embeddings"
OUT = PROJECT / "data" / "recovered_targets.jsonl"
REFUSED = PROJECT / "data" / "refused_targets.jsonl"
BATCH = 10
FAIL_STREAK_CAP = 5  # whole-batch failures in a row before aborting

# Below this many characters the detector answers noise ("calculatrice"
# reads as anything); the other gates still hold the line.
DETECT_FLOOR = 25

# A hallucinated translation in the RIGHT language passes every other
# gate; the embedder catches it. Measured on EmbeddingGemma-300m over 60
# sampled pairs: true translations score median 0.880, min 0.712, while
# an unrelated sentence scores ~0.36. Re-measure if the embedder changes.
FID_FLOOR = 0.60

PROMPT = (
    "You are translating rewrite targets for a routing model. Translate "
    "each block from English into {lang}. Each block is delimited by "
    "===N=== markers and may hold several lines: translate LINE BY LINE, "
    "keeping exactly the same number of lines per block, the same "
    "terseness, no additions, no politeness. Every line is a direct "
    "command to an assistant, in the familiar second person, as in these "
    "examples:\n{examples}\n"
    "Reply with the same ===N=== markers and the translated lines, "
    "nothing else.\n\n"
)

# Two worked examples per language, the form the other languages already
# took on their own and French did not: measured on the first 2,206
# French rows, 39% opened with an infinitive ("vérifier les factures")
# where Italian, German and Spanish opened with an imperative. Examples,
# not a rule: the model copies a shape more reliably than it obeys a
# sentence about one.
EXAMPLES = {
    "Italian": ("check the invoices from last week -> controlla le fatture della settimana scorsa",
                "show me the clients in Milan -> mostrami i clienti a Milano"),
    "French": ("check the invoices from last week -> vérifie les factures de la semaine dernière",
               "show me the clients in Milan -> montre-moi les clients à Milan"),
    "German": ("check the invoices from last week -> prüf die Rechnungen der letzten Woche",
               "show me the clients in Milan -> zeig mir die Kunden in Mailand"),
    "Spanish": ("check the invoices from last week -> revisa las facturas de la semana pasada",
                "show me the clients in Milan -> muéstrame los clientes en Milán"),
}

# A French line that opens with an infinitive is an instruction sheet,
# not a command to an assistant. The imperative of an -er verb ends in
# -e and of an -ir verb in -s, so those two suffixes name infinitives
# safely ("vérifier", "choisir") and never "répare" or "finis". The -re
# and -oir infinitives cannot be told by suffix — "montre" (imperative)
# ends like "mettre" (infinitive) — so they are a list. Refused rows are
# retried last with a fresh draw; the examples above make the retry
# land. Other languages took the imperative on their own.
_FRENCH_INFINITIVE = re.compile(r"^[a-zà-ÿ']+(?:er|ir)$", re.IGNORECASE)
_FRENCH_INFINITIVES = {
    "prendre", "apprendre", "comprendre", "reprendre", "rendre", "vendre",
    "attendre", "entendre", "descendre", "répondre", "mettre", "permettre",
    "remettre", "battre", "vivre", "suivre", "écrire", "lire", "dire", "faire",
    "boire", "croire", "voir", "revoir", "éteindre", "peindre", "joindre",
    "rejoindre", "conduire", "produire", "traduire", "construire", "connaître",
    "naître", "recevoir", "savoir", "pouvoir", "vouloir", "devoir", "être", "avoir",
}


def form_gate(language: str, translated: str) -> str | None:
    if language != "French":
        return None
    for line in translated.splitlines():
        head = line.strip().split(" ", 1)[0] if line.strip() else ""
        verb = head.lower().split("-", 1)[0]     # "montre-moi" → "montre"
        if verb and (_FRENCH_INFINITIVE.match(verb) or verb in _FRENCH_INFINITIVES):
            return f"form: infinitive '{head}'"
    return None


def dropped_pool() -> list[dict]:
    """The rows the language filter rejects: real request, non-English
    question, target not in the question's language. Poisoned targets
    (leaked generator reasoning, `build_v17.poisoned`) are not worth a
    translation."""
    rows, _ = harvest(sources(PROJECT / "data"))
    return [
        r for r in rows
        if r["target"] and not r["target"].upper().startswith("NO_REQUEST")
        and not poisoned(r["target"])
        and r["language"] != "English"
        and language_of(r["target"], r["language"]) != r["language"]
    ]


def gates(row: dict, translated: str) -> str | None:
    """The reason a translation is refused, or None when it passes."""
    if not translated:
        return "empty"
    if len(translated.splitlines()) != len(row["target"].splitlines()):
        return "line count changed"
    if "NO_REQUEST" in translated.upper():
        return "abstention introduced"
    if len(translated) >= DETECT_FLOOR and \
            language_of(translated, row["language"]) != row["language"]:
        return "wrong language"
    return form_gate(row["language"], translated)


def translate_batch(client: httpx.Client, rows: list[dict],
                    language: str) -> dict[int, str]:
    body = PROMPT.format(lang=language, examples="\n".join(EXAMPLES[language])) + "\n".join(
        f"==={n}===\n{r['target']}" for n, r in enumerate(rows, 1)
    )
    reply = client.post(URL, json={
        "model": "q",
        "messages": [{"role": "user", "content": body}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 1.5, "max_tokens": 2400,
    }, timeout=None)
    reply.raise_for_status()
    said = reply.json()["choices"][0]["message"]["content"]
    pieces: dict[int, list[str]] = {}
    current = None
    for line in said.splitlines():
        marker = re.fullmatch(r"===(\d+)===", line.strip())
        if marker:
            current = int(marker.group(1))
            if current in pieces:
                # A duplicated marker means the model lost the thread;
                # nothing in this reply can be trusted to its number.
                return {}
            pieces[current] = []
        elif current is not None:
            pieces[current].append(line)
    # The numbering is the model's and the model renumbers: measured, a
    # 0-based reply shifts every translation one row up and the single-
    # line gates wave the swap through. Anything other than exactly
    # {1..N} refuses the WHOLE batch; the resume retries it.
    if set(pieces) != set(range(1, len(rows) + 1)):
        return {}
    return {n: "\n".join(ls).strip() for n, ls in pieces.items()}


def fidelities(client: httpx.Client, pairs: list[tuple[str, str]]) -> list[float]:
    """Cosine between each English target and its candidate translation,
    one embedder call for the whole batch."""
    texts = [t for pair in pairs for t in pair]
    reply = client.post(EMB_URL, json={
        "input": texts, "model": "embeddinggemma",
    }, timeout=None)
    reply.raise_for_status()
    vectors = [d["embedding"] for d in reply.json()["data"]]
    scores = []
    for i in range(0, len(vectors), 2):
        a, b = vectors[i], vectors[i + 1]
        num = sum(x * y for x, y in zip(a, b))
        den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
        scores.append(num / den if den else 0.0)
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many new rows (0 = the whole pool)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    def read_jsonl(path: Path) -> list[dict]:
        """Rows of an append-only file, healing a torn tail first: the
        torn line is CUT, not merely skipped, because appending after a
        fragment glues the next row onto it and turns a recoverable
        truncation into mid-file corruption."""
        rows = []
        if path.exists():
            raw = path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                kept = raw.rfind(b"\n") + 1
                print(f"  {path.name} ends mid-line; cut back to "
                      f"{kept} bytes, that row is retried")
                with path.open("r+b") as fh:
                    fh.truncate(kept)
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    # Both files key on (message, ENGLISH target): a regenerated source
    # changes a message's target, and old work must not claim new rows.
    key = lambda r: (r["message"].strip().lower(), r["target_en"])
    done = {key(r) for r in read_jsonl(OUT)}
    refusals = Counter(key(r) for r in read_jsonl(REFUSED))
    refused_before = set(refusals)

    def keyed(row: dict) -> tuple[str, str]:
        return (row["message"].strip().lower(), row["target"])

    fresh, retries, spent = [], [], 0
    for r in dropped_pool():
        if keyed(r) in done:
            continue
        # Two refusals are the whole second chance: a row the gates turned
        # away twice is a gate verdict, not a retry candidate. It stays
        # recorded in the refused file, never in the pool.
        if refusals.get(keyed(r), 0) >= 2:
            spent += 1
            continue
        (retries if keyed(r) in refused_before else fresh).append(r)
    if spent:
        print(f"  {spent} rows refused twice are set aside for good")
    # A target holding the block marker would corrupt the parsing of its
    # whole batch. Zero such rows today; the guard outlives the count.
    collisions = [r for r in fresh + retries if "===" in r["target"]]
    if collisions:
        print(f"  {len(collisions)} rows hold '===' and are set aside")
    # Refused rows retry LAST: sampling at 0.7 gives them another draw,
    # but never at the expense of rows not yet attempted.
    pool = [r for r in fresh + retries if "===" not in r["target"]]
    if args.limit:
        pool = pool[:args.limit]
    print(f"pool: {len(pool)} rows to translate ({len(done)} already "
          f"done, {len(retries)} retrying after a refusal)")
    if not pool:
        # The line above is how the chain learns the night is over, and
        # it is printed BEFORE any service is probed: a finished run needs
        # no 27B, and asking for one would report a death that never was.
        return

    # A 21-hour run that keeps nothing must fail at second one, not
    # hour twenty-one: both services are exercised with real work — a
    # health endpoint answers 200 from an orphaned process.
    with httpx.Client(timeout=30) as probe:
        for name, call in (
            ("27B", lambda: probe.post(URL, json={
                "model": "q", "max_tokens": 4,
                "messages": [{"role": "user", "content": "ok"}]})),
            ("embedder", lambda: probe.post(EMB_URL, json={
                "input": "probe", "model": "embeddinggemma"})),
        ):
            try:
                call().raise_for_status()
            except httpx.HTTPError as e:
                raise SystemExit(f"{name} is not answering real work: {e}")

    by_language: dict[str, list[dict]] = {}
    for row in pool:
        by_language.setdefault(row["language"], []).append(row)
    stacks = {lg: [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
              for lg, rows in by_language.items()}
    # Interleaved across languages, so an interrupted night leaves every
    # language equally advanced instead of two finished and two untouched
    # — the shape the builder's per-language guard would refuse.
    batches = []
    while any(stacks.values()):
        for lg in sorted(stacks):
            if stacks[lg]:
                batches.append((lg, stacks[lg].pop(0)))

    lock = Lock()
    counts = {"kept": 0, "refused": 0, "failstreak": 0}
    started = time.time()

    def work(job):
        if counts["failstreak"] >= FAIL_STREAK_CAP:
            return
        language, rows = job
        with httpx.Client(timeout=None) as client:
            try:
                out = translate_batch(client, rows, language)
                # Fidelity is checked only where the cheap gates passed,
                # one embedder call per batch. An embedder failure drops
                # the whole batch unwritten: the resume picks it back up.
                survivors = [
                    (n, row) for n, row in enumerate(rows, 1)
                    if gates(row, out.get(n, "")) is None
                ]
                scores = dict(zip(
                    (n for n, _ in survivors),
                    fidelities(client, [(row["target"], out[n])
                                        for n, row in survivors]),
                )) if survivors else {}
            except httpx.HTTPError as e:
                with lock:
                    counts["failstreak"] += 1
                print(f"  batch failed ({language}): {e}")
                return
        with lock, OUT.open("a", encoding="utf-8") as sink, \
                REFUSED.open("a", encoding="utf-8") as refusals:
            counts["failstreak"] = 0
            for n, row in enumerate(rows, 1):
                translated = out.get(n, "")
                refused = gates(row, translated)
                if refused is None and scores.get(n, 0.0) < FID_FLOOR:
                    refused = f"fidelity {scores.get(n, 0.0):.2f}"
                if refused:
                    counts["refused"] += 1
                    refusals.write(json.dumps({
                        "message": row["message"],
                        "language": row["language"],
                        "target_en": row["target"], "reason": refused,
                    }, ensure_ascii=False) + "\n")
                    continue
                sink.write(json.dumps({
                    "message": row["message"], "language": row["language"],
                    "target": translated, "target_en": row["target"],
                }, ensure_ascii=False) + "\n")
                counts["kept"] += 1
            done_now = counts["kept"] + counts["refused"]
            if done_now and done_now % 200 < BATCH:
                pace = (time.time() - started) / max(1, done_now)
                left = (len(pool) - done_now) * pace / 3600
                print(f"  {done_now}/{len(pool)}  kept {counts['kept']}  "
                      f"refused {counts['refused']}  ~{left:.1f}h left")

    with ThreadPoolExecutor(max_workers=args.workers) as pool_:
        list(pool_.map(work, batches))

    if counts["failstreak"] >= FAIL_STREAK_CAP:
        raise SystemExit(
            f"aborted after {FAIL_STREAK_CAP} whole-batch failures in a "
            f"row (kept {counts['kept']} first): a service is down, not "
            f"a bad batch.")
    print(f"\nkept {counts['kept']}, refused {counts['refused']}, "
          f"file: {OUT} ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
