"""The second seat's whole training set: which time a question names.

    python pipeline/gap_dates.py --target 15000 [--workers 4]

`sdg.dates` resolves a date EXACTLY — a weekday is counting back from
today, a month is a range, Easter is a formula — but it only sees the
forms `dates.yaml` lists, and a workspace file cannot list a language.
"dopodomani", "avantieri", "a inizio mese" all fall through it today,
silently, and a question carrying one is answered as if it carried none.

So this trains a seat to NAME THE FORM, never to compute it. It answers
`last_month`, and `dates.py` turns that into 2026-07-01..2026-07-31. The
split is the whole design and the plan states it as a prohibition: a model
that computed the range would sometimes be wrong by one day, in a way
nothing downstream could catch — the search comes back with fewer notes
and looks complete.

Three things this must get right, and they are why the mix is what it is:

- SILENCE. Thirty per cent of the rows carry no time at all. The failure
  measured on the 4B was not a wrong span, it was inventing one: "il
  prezzo del rame" came back `month`. A seat that has seen `none` four
  thousand times has been taught that most questions are not about time.
- AMBIGUITY, which is a property of ENGLISH. `2-9-26` in an English
  question is the 2nd of September to one writer and the 9th of February
  to another, and the information that decides is not in the string:
  those rows are labelled `ambiguous` and the chat asks which. The other
  four languages write numeric dates one fixed way (day first), so the
  same digits in Italian are simply a date — teaching a German reader to
  be asked "which order?" about `03.08.` would be false uncertainty, the
  mirror image of false confidence. The unclear family is therefore
  generated for English only, and the future numeric reader takes each
  language's convention from its `dates.yaml`.
- TRAPS. "l'ultimo modello", "la prima pagina", "il numero 3 del 2024" —
  numbers and ordinals that are not dates. They are the other half of
  silence: not "no time mentioned" but "a time-shaped thing that is not
  one".

Written as they arrive, and resumable BY CELL: every batch is a numbered
(language, family) cell, finished cells are recorded in a sidecar, and a
rerun generates only the cells the sidecar does not name. Without that a
rerun would append every cell again, and a dataset of duplicates is a
smaller dataset wearing a bigger number. Questions already written are
never written twice either: the file's own messages are the dedup set.
"""

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from languages import LANGUAGES
from sampling import body

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8021/v1/chat/completions"
BATCH = 12
MAX_TOKENS = 1800

# Every form the seat may answer with. Named rather than computed: the
# engine owns the arithmetic, and a name is something a workspace can
# already resolve or can learn to.
FORMS = {
    # this_morning/this_evening/tonight are NOT separate forms: the engine
    # stores no clock and resolves all of them to the same whole day, and
    # in it/fr/es one word covers two of them, so distinct labels would be
    # a coin-flip nothing downstream can use. They are all `today`.
    "relative": [
        "today", "yesterday", "day_before_yesterday", "tomorrow",
        "day_after_tomorrow",
        "last_week", "this_week", "last_month", "this_month",
        "last_year", "this_year", "last_weekday", "weeks_ago", "months_ago",
    ],
    # Only holidays that name a day. national_holiday/public_holiday named
    # none — which of the country's civic days? — so a label could never
    # resolve; a question naming a specific civic day writes its name and
    # the words door reads it.
    "holiday": [
        "easter", "christmas", "new_year", "epiphany", "all_saints",
    ],
    "absolute": ["date", "month_of_year", "year", "range"],
    "nothing": ["none"],
    "unclear": ["ambiguous"],
}

# What each family teaches, and how much of the run it takes.
#
# Silence and traps together are half of it. The seat's job is as much
# knowing when NOT to answer as knowing what to answer: the measured
# failure was invention, not confusion.
FAMILIES = {
    "relative": 0.26,
    "holiday": 0.08,
    "absolute": 0.16,
    "nothing": 0.30,
    "unclear": 0.06,
    "trap": 0.14,
}

GUIDANCE = {
    "relative": (
        "Times counted from today. Use every shade the language has, "
        "including the ones a word list always forgets: the day before "
        "yesterday, the day after tomorrow, at the start of the month, "
        "the end of last week. This morning, tonight and this evening "
        "are all `today`: the engine keeps days, not clocks. A named "
        "weekday in the past ('last Tuesday') is `last_weekday`; a "
        "counted distance ('three weeks ago') is `weeks_ago` or "
        "`months_ago`. NEVER write a counted WEEKDAY ('two Fridays "
        "ago'): no form carries it, and the nearest one would be a week "
        "wrong. Some questions must be colloquial and some formal."
    ),
    "holiday": (
        "Days with their own name: Easter and the days that move with "
        "it, Christmas, New Year, Epiphany, All Saints — written as "
        "people name them, not as dates. NEVER a generic civic holiday "
        "('il ponte', 'the bank holiday') without its name: a label "
        "cannot say which day that is."
    ),
    "absolute": (
        "Dates written out. Cover every shape whose reading is settled: "
        "the month as a word ('2 novembre', 'novembre 2', '2 nov 2026', "
        "'nov 2026'), ISO with its four-digit year first ('2026-11-02'), "
        "numeric forms where the DAY is over twelve ('26/11/2024', "
        "'13.4.25'), and — in every language EXCEPT English — plain "
        "numeric dates in the language's own fixed day-first convention "
        "('03/08/2026' in Italian is the 3rd of August, settled). Also "
        "whole months ('novembre 2025'), whole years, and ranges ('dal "
        "2 al 9 novembre'). In ENGLISH ONLY, never write a numeric date "
        "whose day and month are both twelve or under and different — "
        "'02/11/2026' reads 2 November to one English writer and "
        "February 11 to another, and belongs to the ambiguous family."
    ),
    "nothing": (
        "Questions with NO time in them at all. This is the largest "
        "family and the most important one: how something works, what a "
        "price is, who a person is, where a thing is, definitions, "
        "comparisons, opinions, how-to. Some must mention things that "
        "sound temporal without being so — a season in a product name, a "
        "duration ('un contratto di tre anni'), an age. All of them "
        "answer none."
    ),
    "unclear": (
        "Numeric dates whose day and month are both twelve or under AND "
        "DIFFERENT, so an English string cannot say which is which (a "
        "date with day and month EQUAL, like 7/7/26, reads the same "
        "either way and is never ambiguous). The information that would "
        "settle it is the writer's convention, and it is not in the "
        "question. All of them answer ambiguous.\n"
        "\n"
        "USE THESE EXACT DATES, one per line, in this order: {digits}\n"
        "\n"
        "CRITICAL: the number must be A DATE in the sentence — something "
        "happens ON it, is due BY it, expires ON it. A number that is an "
        "IDENTIFIER is not a date and must never appear here: 'la fattura "
        "n. 2.9.26', 'la norma 3.4.25', 'la versione 5.6.24' are codes, "
        "and a question about one of them carries no date at all."
    ),
    "trap": (
        "Numbers and ordinals that LOOK like dates and are not: 'l'ultimo "
        "modello', 'la prima pagina', 'il numero 3 del 2024' meaning an "
        "issue, 'la versione 2.9', 'il capitolo 11', 'la sala 5', 'il "
        "punto 2 del verbale', 'i primi tre risultati'. Also superlatives "
        "that are not times: 'l'offerta migliore', 'l'ultima parola'.\n"
        "\n"
        "And the hardest kind, which must be a good third of them: "
        "IDENTIFIERS SHAPED EXACTLY LIKE DATES. 'la fattura n. 2.9.26', "
        "'la norma UNI 3.4.25', 'la versione 5.6.24', 'il decreto 12.4.22', "
        "'la pratica 7/8/25'. The digits look like a date and are a code: "
        "nothing happens on them. All of them answer none."
    ),
}


def digits(rng: random.Random, count: int) -> str:
    """Numeric dates for one `unclear` batch, every part twelve or under.

    Handed in rather than left to the generator, which reaches for the
    same four strings every time it is asked: on nine hundred rows that
    would be nine hundred copies of `2.9.26`, and a dataset of duplicates
    is a smaller dataset wearing a bigger number."""
    seps = (".", "-", "/")
    out = []
    for _ in range(count):
        # What makes a numeric date ambiguous is the day/month PAIR: when
        # both are twelve or under, nothing in the string says which is
        # which — `03/08/2022` is the 3rd of August here and March 8th
        # elsewhere, and its four-digit year does not help, it only names
        # the year. So the pair is always drawn at twelve or under, and
        # the year varies: two-digit (also twelve or under, so no slot
        # betrays itself) or four-digit trailing.
        # Never the same number twice: `7.7.22` reads the same date under
        # either convention, so it is not ambiguous at all.
        a = rng.randint(1, 12)
        b = rng.choice([n for n in range(1, 13) if n != a])
        sep = rng.choice(seps)
        pad = rng.random() < 0.4
        pair = [f"{a:02d}" if pad else str(a), f"{b:02d}" if pad else str(b)]
        roll = rng.random()
        if roll < 0.25:
            parts = pair + [str(rng.randint(2020, 2029))]
        elif roll < 0.45:
            # Year first — but a year-LAST reader takes the first two
            # numbers as the day/month pair, so the first element must
            # differ from the second too or that reading is equal-pair
            # and the string decidable.
            year = rng.choice([n for n in range(1, 13) if n != a])
            parts = [f"{year:02d}"] + pair
        else:
            parts = pair + [f"{rng.randint(1, 12):02d}"]
        out.append(sep.join(parts))
    assert all(p.split(sep_)[0] != p.split(sep_)[1]
               for p in out for sep_ in seps if sep_ in p)
    return ", ".join(out)


NUMERIC_DATE = re.compile(r"\b(\d{1,4})[./-](\d{1,2})[./-](\d{1,4})\b")


def undecidable(text: str) -> bool:
    """True when the text carries a separator-digit date no ENGLISH
    reader can settle: not ISO (a four-digit year names itself first),
    and the day/month pair both twelve or under and different. This is
    the decidability rule as CODE — where a rule is computable, the
    model is never asked to apply it."""
    for a, b, _ in NUMERIC_DATE.findall(text):
        if len(a) == 4:
            continue
        first, second = int(a), int(b)
        if first <= 12 and second <= 12 and first != second:
            return True
    return False


def forms_for(family: str) -> list[str]:
    """What a batch of this family may answer with. A trap answers `none`
    like silence does, because it IS silence: a number that is not a date
    names no time."""
    return FORMS["nothing"] if family == "trap" else FORMS[family]


def cell_plan(target: int) -> dict[tuple[str, str], int]:
    """Batches per (language, family) cell — the one arithmetic the
    generator executes and the builder guards against. The unclear
    family is English-only (ambiguity is a property of English) and its
    whole budget lands there."""
    plan = {}
    for lang in LANGUAGES:
        for family, share in FAMILIES.items():
            if family == "unclear":
                if lang != "en":
                    continue
                wanted = int(target * share)
            else:
                wanted = int(target * share / len(LANGUAGES))
            plan[(lang, family)] = max(1, wanted // BATCH)
    return plan


ALL_FORMS = {f for family_forms in FORMS.values() for f in family_forms}


def parse(reply: str, allowed: set[str]) -> list[dict]:
    """Lines the model wrote, as rows, strictly.

    A line whose form is not in the list this batch asked for is dropped
    rather than repaired: a generator that drifted is a generator whose
    output nobody checked, and the cheapest check is refusing what was not
    requested."""
    rows = []
    for line in reply.splitlines():
        line = line.strip().lstrip("-•").strip()
        line = re.sub(r"^\d+[.)]\s*", "", line)
        # Exactly one arrow: two glued lines would keep the first pair's
        # label INSIDE the message and label it with the second's form.
        if line.count("=>") != 1:
            continue
        question, _, form = line.rpartition("=>")
        question, form = question.strip().strip('"'), form.strip().lower()
        if not question or form not in allowed:
            continue
        # A question that is only a date is not a question: the seat has to
        # see the form inside a sentence somebody would type.
        if len(question.split()) < 3:
            continue
        # A form token inside the question text is label leakage, however
        # it got there.
        if any(f in question.lower() for f in ALL_FORMS if "_" in f):
            continue
        rows.append({"message": question, "form": form})
    return rows


def main() -> None:
    # Imported here rather than at module load: the builder imports this
    # module for FORMS and FAMILIES alone, and a vocabulary should not
    # drag an HTTP client behind it.
    import httpx

    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=15000)
    ap.add_argument("--out", default="data/raw_dates.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--today", default="", help="the day the questions are written on")
    args = ap.parse_args()

    random.seed(args.seed)
    template = (ROOT / "prompts" / "dates.md").read_text(encoding="utf-8")
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Cell numbering is a function of the target: cell 12 of a 360-row
    # smoke is not cell 12 of the 15,000-row campaign. The sidecar name
    # carries the target so the two can never claim each other's cells.
    done_path = out_path.with_suffix(f".cells-t{args.target}")

    # A run that keeps nothing must fail at minute one: the generator is
    # exercised with real work, never a health endpoint.
    with httpx.Client(timeout=30) as probe:
        try:
            probe.post(URL, json={
                "model": "q", "max_tokens": 4,
                "messages": [{"role": "user", "content": "ok"}],
            }).raise_for_status()
        except httpx.HTTPError as e:
            raise SystemExit(f"generator is not answering real work: {e}")

    # Every cell of language × family, sized by the family's share and
    # NUMBERED: the number is the cell's identity across runs (same seed,
    # same list), the sidecar records the finished ones, and the shuffle
    # interleaves what remains so an interrupted night leaves every
    # language and family equally advanced, never two finished and two
    # untouched.
    cells = [cell for cell, batches in sorted(cell_plan(args.target).items())
             for _ in range(batches)]
    numbered = list(enumerate(cells))
    random.shuffle(numbered)
    finished = set()
    if done_path.exists():
        finished = {int(n) for n in done_path.read_text().split()}
    numbered = [(n, cell) for n, cell in numbered if n not in finished]
    seen = set()
    if out_path.exists():
        # A kill mid-append leaves a torn final line; healed by cutting
        # the file back to its last complete line, because an append
        # after a torn tail glues the next row onto the fragment and
        # turns a recoverable truncation into mid-file corruption.
        raw = out_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            kept = raw.rfind(b"\n") + 1
            print(f"  {out_path.name} ends mid-line; cut back to "
                  f"{kept} bytes, the torn row regenerates")
            with out_path.open("r+b") as fh:
                fh.truncate(kept)
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line)["message"].strip().lower())
    print(f"{len(numbered)} batches of {BATCH} to run "
          f"({len(finished)} cells already done, {len(seen)} rows on file) "
          f"across {len(LANGUAGES)} languages and {len(FAMILIES)} families")

    lock = Lock()
    written = 0
    counts = {"failstreak": 0, "refused": 0, "reader_gap": 0}
    client = httpx.Client(timeout=None)
    from date_gates import gates  # noqa: E402 — lazy, like httpx above
    from datetime import date as _date
    today = (_date.fromisoformat(args.today) if args.today else _date.today())
    refused_path = out_path.with_name("refused_dates.jsonl")

    def one(job) -> int:
        nonlocal written
        if counts["failstreak"] >= 5:
            return 0
        index, (lang, family) = job
        allowed = forms_for(family)
        prompt = template.format(
            today=args.today or time.strftime("%Y-%m-%d"),
            now=time.strftime("%H:%M"),
            count=BATCH,
            output_language=LANGUAGES[lang],
            family=family,
            forms="\n".join(f"- {f}" for f in allowed),
            guidance=GUIDANCE[family].format(
                digits=digits(random.Random(args.seed + index), BATCH)
            ) if family == "unclear" else GUIDANCE[family],
        )
        try:
            # The seed is the batch's own index: two batches of the same
            # language and family would otherwise be the same twelve
            # questions, and a dataset of duplicates is a smaller dataset
            # wearing a bigger number.
            reply = client.post(
                URL, json=body(prompt, args.seed + index, MAX_TOKENS)
            ).json()
            text = reply["choices"][0]["message"]["content"]
        except Exception as e:
            with lock:
                counts["failstreak"] += 1
            print(f"  {lang}/{family}: {e}")
            return 0
        rows = parse(text, set(allowed))
        # The deterministic gates (date_gates.py): wrong language, or a
        # question the engine's own reader reads otherwise than labelled.
        # Refused rows are written aside with their reason; a `reader gap`
        # is kept and counted — the gap is the engine's vocabulary, not
        # the row's.
        kept_rows, refused, gaps = [], [], 0
        for row in rows:
            why = gates(row["message"], row["form"], LANGUAGES[lang], today)
            if why == "reader gap":
                gaps += 1
                kept_rows.append(row)
            elif why:
                refused.append({**row, "lang": lang, "family": family, "reason": why})
            else:
                kept_rows.append(row)
        rows = kept_rows
        with lock:
            counts["failstreak"] = 0
            counts["refused"] += len(refused)
            counts["reader_gap"] += gaps
            if refused:
                with refused_path.open("a", encoding="utf-8") as rf:
                    for row in refused:
                        rf.write(json.dumps(row, ensure_ascii=False) + "\n")
            fresh = 0
            with out_path.open("a", encoding="utf-8") as fh:
                for row in rows:
                    key = row["message"].strip().lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    fh.write(json.dumps(
                        {**row, "lang": lang, "family": family,
                         "generator": "qwen3.8-27b"},
                        ensure_ascii=False) + "\n")
                    fresh += 1
            # The rows are on disk BEFORE the cell is marked: a kill
            # between the two regenerates the cell and dedup drops the
            # copies, where the reverse order would lose the batch
            # forever behind a sidecar that says it exists. A cell whose
            # reply parsed to nothing stays unmarked for the same
            # reason: a retry may parse; a hole never does.
            written += fresh
            if rows:
                with done_path.open("a", encoding="utf-8") as dp:
                    dp.write(f"{index}\n")
            print(f"  {written:6d}  {lang}/{family}: {fresh}/{BATCH}")
        return fresh

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, numbered))
    if counts["failstreak"] >= 5:
        raise SystemExit("aborted after 5 straight failures: a service is "
                         "down, not a bad batch.")
    print(f"\nwritten to {out_path}: {written} rows; refused by the gates "
          f"{counts['refused']} (see {refused_path.name}); kept with a reader "
          f"gap {counts['reader_gap']} (forms the engine's vocabulary does not "
          f"spell yet)")


if __name__ == "__main__":
    main()
