"""Phase 1 of v23: every row of the corpus v22 was built from, checked by deterministic rules.

    cd <sdg>/server && uv run --frozen python ~/progetti/semantic-repair-270m-v23/train/audit_v23.py

Reads the v19 corpus (`train/data_v19`) and `data/rows_v22.jsonl` and writes `data/audit_v23.jsonl`:
one record per row with its source, message, language, target lines and every flag it raises. Each
check stands on its own, so a row losing a number and a day carries both flags.

Names are capitalised words past the first word of a sentence. German capitalises every noun, so
German rows get no name flags: that is a stated gap, not a pass.
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from routing_reward import date_words, flattened, time_said  # noqa: E402
from sdg.language import language_of  # noqa: E402

ROOT = HERE.parent
PROMPT = re.compile(r"^(?P<language>[A-Z][a-z]+): (?P<message>.*)\n=>\n$", re.S)
NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")
LISTED = re.compile(r"^\s*1[.)]")
LEAK = re.compile(r"\b(EXAMPLE|EJEMPLO|EXEMPLE|BEISPIEL|ESEMPIO)\s*\d+", re.I)
WORD = re.compile(r"[\w'’-]+", re.U)
SENTINEL = "NO_REQUEST"


def fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def names(text: str) -> list[str]:
    """Capitalised words that do not open a sentence."""
    found = []
    for sentence in re.split(r"(?<=[.!?:;])\s+|\n", text):
        words = WORD.findall(sentence)
        found += [word for word in words[1:] if word[:1].isupper() and not word.isupper()]
    return found


def flags_of(message: str, language: str, lines: list[str], words: dict) -> list[str]:
    completion = "\n".join(lines)
    flags = []
    if not lines:
        return ["no_request"]
    if len(lines) > 1:
        flags.append("multi")
    listed = bool(LISTED.match(message))
    in_message = Counter(NUMBER.findall(message))
    in_lines = NUMBER.findall(completion)
    if any(number not in completion for number in in_message) and not listed:
        flags.append("number_lost")
    if any(number not in message for number in in_lines):
        flags.append("number_added")
    try:
        said = time_said(message, language, words)
    except ValueError:
        # The engine's reader refuses several explicit dates without a range
        # phrase; such a message is checked by its numbers only.
        said = None
        flags.append("date_unread")
    if said and flattened(said) not in flattened(completion):
        flags.append("date_lost")
    if language != "German":
        message_folded = fold(message)
        completion_folded = fold(completion)
        if any(fold(name) not in completion_folded for name in names(message)):
            flags.append("name_lost")
        if any(fold(name) not in message_folded for line in lines for name in names(line)):
            flags.append("name_added")
    if len({fold(line) for line in lines}) < len(lines):
        flags.append("repeated_line")
    if any(language_of(line, language) != language for line in lines):
        flags.append("wrong_language")
    if LEAK.search(completion):
        flags.append("template_leak")
    return flags


def main() -> None:
    words = date_words()
    sources = [(f"v19:{name}", HERE / "data_v19" / f"{name}.jsonl") for name in ("train", "valid", "test")]
    sources.append(("v22", ROOT / "data" / "rows_v22.jsonl"))
    tally: Counter = Counter()
    out = []
    for source, path in sources:
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            row = json.loads(line)
            match = PROMPT.match(row["prompt"])
            if match is None:
                tally["unparsed prompt"] += 1
                continue
            completion = row["completion"].strip()
            lines = [] if completion.upper().rstrip(".") == SENTINEL else [
                part.strip() for part in completion.splitlines() if part.strip()]
            flags = flags_of(match["message"], match["language"], lines, words)
            tally.update(flags)
            tally["rows"] += 1
            out.append({"source": source, "index": index, "family": row.get("family", ""),
                        "language": match["language"], "message": match["message"], "lines": lines,
                        "flags": flags})
    (ROOT / "data" / "audit_v23.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in out), encoding="utf-8")
    print(json.dumps(dict(sorted(tally.items())), indent=1))


if __name__ == "__main__":
    main()
