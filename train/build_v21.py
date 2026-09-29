"""v21's clean base: the v19 rows with the defects the 2026-09-28 audit measured removed.

Every rule below names one defect a served repair must never learn, and is
deterministic over the row alone or over the whole corpus:

- a template leak: the generator's own "EXAMPLE 3" copied into a target;
- a value changed: the target drops a number of the request AND adds one it
  never had ("um 14 Uhr" becoming "um 2 Uhr"), outside a numbered list;
- a category line: a target line that answers five or more different
  requests, which describes a request instead of repeating it and drops its
  names, places and values, or asks for something the request never did;
- an English target for a request in another language;
- the same line twice in one target, or a line repeated in English beside
  its own language: the repeat is removed and the row kept.

Numbers, capitalised words or content words missing from a target are
not rules by themselves: a numbered list's markers are rightly dropped,
German capitalises every noun, and a request wrapped in small talk keeps
only its request.

Rows about the capabilities SDG serves join the base when `--roster` names
their routed file (pipeline/generate_roster.py, then route_roster.py on the
live roster). A row is kept only when every line goes, confidently under the
chosen floor and margin, to the capability it was written for, in the
message's language, with every number and name of the message kept and none
added; a message asking nothing is kept as NO_REQUEST. Trap rows stay out:
no judge read them, and a lure the generator wrote as a real request would
teach dropping it. One row in twenty goes to valid, chosen by a hash of its
message.

    python3 train/build_v21.py                                      # the clean base alone
    python3 train/build_v21.py --roster routed.jsonl --floor F --margin M
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path(__file__).parent / "data_v19"
TARGET = Path(__file__).parent / "data_v21"
PROMPT = re.compile(r"^(?P<language>[A-Z][a-z]+): (?P<request>.*)\n=>\n$", re.S)
STOP = {
    "English": {"the", "and", "of", "to", "in", "is", "for", "with", "on", "my", "me", "what", "how", "a", "an"},
    "Italian": {"il", "la", "di", "che", "e", "per", "con", "un", "una", "del", "della", "mi", "nel", "le", "gli"},
    "French": {"le", "la", "les", "de", "des", "et", "pour", "avec", "un", "une", "du", "mon", "ma", "est", "dans"},
    "German": {"der", "die", "das", "und", "ist", "mit", "für", "ein", "eine", "den", "dem", "mein", "nicht", "zu", "von"},
    "Spanish": {"el", "la", "los", "las", "de", "y", "para", "con", "un", "una", "del", "mi", "en", "que", "por"},
}
NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")
WORD = re.compile(r"[\w'’-]+", re.U)
LEAK = re.compile(r"\b(EXAMPLE|EJEMPLO|EXEMPLE|BEISPIEL|ESEMPIO)\s*\d+", re.I)
LISTED = re.compile(r"^\s*1[.)]")
NO_REQUEST = "NO_REQUEST"


def fold(text):
    return unicodedata.normalize("NFKC", text).casefold()


def language_of(text):
    words = [fold(word) for word in WORD.findall(text)]
    scores = {name: sum(word in stop for word in words) for name, stop in STOP.items()}
    best = max(scores, key=scores.get)
    ranked = sorted(scores.values(), reverse=True)
    return best if ranked[0] >= 2 and ranked[0] > ranked[1] else None


def parsed(row):
    match = PROMPT.match(row["prompt"])
    if not match:
        raise ValueError(f"malformed prompt: {row['prompt'][:80]!r}")
    return match["language"], match["request"]


def lines_of(completion):
    return [line.strip() for line in completion.split("\n") if line.strip()]


splits = {name: [json.loads(line) for line in (SOURCE / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
          for name in ("train", "valid", "test")}
answering = defaultdict(set)
for rows in splits.values():
    for row in rows:
        _, request = parsed(row)
        if row["completion"].strip() != NO_REQUEST:
            for line in lines_of(row["completion"]):
                answering[fold(line)].add(fold(request))
category_lines = {line for line, requests in answering.items() if len(requests) >= 5 and len(WORD.findall(line)) >= 4}


def cleaned(row, tally):
    """The row as v21 keeps it, or None with the rule that removed it counted."""
    language, request = parsed(row)
    completion = row["completion"].strip()
    if completion == NO_REQUEST:
        return {"prompt": row["prompt"], "completion": NO_REQUEST}
    if LEAK.search(completion):
        tally["template_leak"] += 1
        return None
    lost = [n for n in NUMBER.findall(request) if n not in completion]
    added = [n for n in NUMBER.findall(completion) if n not in request]
    if lost and added and not LISTED.match(request):
        tally["value_changed"] += 1
        return None
    lines = lines_of(completion)
    if any(fold(line) in category_lines for line in lines):
        tally["category_line"] += 1
        return None
    detected = [language_of(line) for line in lines]
    if language != "English" and len(lines) == 1 and detected[0] == "English" and language_of(request) == language:
        tally["english_target"] += 1
        return None
    if language != "English" and len(lines) >= 2 and "English" in detected and language in detected:
        lines = [line for line, found in zip(lines, detected, strict=True) if found != "English"]
        tally["translated_repeat_removed"] += 1
    unique = list(dict.fromkeys(lines))
    if len(unique) != len(lines):
        tally["repeated_line_removed"] += 1
    return {"prompt": row["prompt"], "completion": "\n".join(unique)}


def names_of(message):
    """Capitalised words that do not open a sentence."""
    found = set()
    for sentence in re.split(r"[.!?]\s+|\n", message):
        for token in WORD.findall(sentence)[1:]:
            if token[:1].isupper() and not token.isupper() and len(token) > 2:
                found.add(token)
    return found


def roster_row(row, floor, margin, tally):
    """A generated row as v21 keeps it, or None with the reason counted."""
    language = LANGUAGE_NAMES[row["lang"]]
    prompt = f"{language}: {row['message']}\n=>\n"
    if not row["requests"]:
        tally["roster_no_request"] += 1
        return {"prompt": prompt, "completion": NO_REQUEST}
    if row["family"] == "trap":
        tally["roster_trap_unjudged"] += 1
        return None
    for route, capability in zip(row["routes"], row["capabilities"], strict=True):
        if route["winner"] != capability or route["top"] < floor or route["margin"] < margin:
            tally["roster_not_routed"] += 1
            return None
    joined = fold(" ".join(row["requests"]))
    message = fold(row["message"])
    if any(n not in joined for n in NUMBER.findall(row["message"])):
        tally["roster_number_lost"] += 1
        return None
    if any(n not in message for n in NUMBER.findall(" ".join(row["requests"]))):
        tally["roster_number_invented"] += 1
        return None
    if language != "German" and any(fold(name) not in joined for name in names_of(row["message"])):
        tally["roster_name_lost"] += 1
        return None
    if language != "German" and any(fold(name) not in message for line in row["requests"] for name in names_of(line)):
        tally["roster_name_invented"] += 1
        return None
    if any(language_of(line) not in (None, language) for line in row["requests"]):
        tally["roster_language"] += 1
        return None
    tally["roster_kept"] += 1
    return {"prompt": prompt, "completion": "\n".join(row["requests"])}


LANGUAGE_NAMES = {"it": "Italian", "en": "English", "fr": "French", "de": "German", "es": "Spanish"}
ap = argparse.ArgumentParser()
ap.add_argument("--roster", type=Path)
ap.add_argument("--floor", type=float)
ap.add_argument("--margin", type=float)
args = ap.parse_args()
if (args.roster is None) != (args.floor is None) or (args.roster is None) != (args.margin is None):
    raise SystemExit("--roster, --floor and --margin go together")
added = {"train": [], "valid": []}
roster_tally = Counter()
if args.roster is not None:
    for line in args.roster.read_text(encoding="utf-8").splitlines():
        kept_row = roster_row(json.loads(line), args.floor, args.margin, roster_tally)
        if kept_row is not None:
            share = int(hashlib.sha256(kept_row["prompt"].encode()).hexdigest(), 16) % 20
            added["valid" if share == 0 else "train"].append(kept_row)

TARGET.mkdir(exist_ok=True)
report = {"category_lines": len(category_lines),
          **({"roster": {"file": str(args.roster), "floor": args.floor, "margin": args.margin, **roster_tally}}
             if args.roster is not None else {})}
for name, rows in splits.items():
    tally = Counter()
    kept = [item for item in (cleaned(row, tally) for row in rows) if item is not None] + added.get(name, [])
    (TARGET / f"{name}.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in kept),
                                          encoding="utf-8")
    report[name] = {"rows_in": len(rows), "rows_out": len(kept), **dict(sorted(tally.items()))}
(TARGET / "build_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
print(json.dumps(report, indent=1))
