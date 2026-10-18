"""Draws raw examples about the capabilities SDG serves: one batch per
(family, language, capability draw), written as they arrive so a stopped
run keeps what it had.

    python pipeline/generate_roster.py --roster roster.json --model-url URL --model NAME --generator LABEL \
        --sampling CARD.json [--key-file KEY] [--batches-per-cell 1] [--out data/raw_roster.jsonl] \
        [--families a,b] [--languages it,en]

CARD.json holds the request-body keys of the generator's own card, thinking off; KEY is the endpoint's bearer key.

`roster.json` maps each workspace language to its routable capabilities,
{"en": {"<id>": {"title": ..., "description": ...}}}; the English contracts
describe the capabilities to the generator. Every row keeps its provenance
and the capability each request line was written for, which is what the
routing filter checks later. Nothing is judged or filtered here.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import httpx

from languages import LANGUAGES

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("compound", "trap", "terse", "colloquial", "place", "statement")
# v22's families, each bound to the capabilities its gap was measured on;
# an acknowledgement asks nothing, like a statement.
TARGETED = {
    "conversation": ["summarize-conversation"],
    "topic": ["opendata-statistics"],
    "news": ["web-search"],
    "lowercase": ["locate-place", "presentations"],
    "acknowledgement": ["summarize-conversation", "opendata-statistics", "web-search"],
    "tangle": ["summarize-conversation", "opendata-statistics", "web-search", "locate-place"],
    # Round 2: the complete questions the router leaves under its bars, whose line must say the kind of answer.
    "question": ["opendata-statistics", "web-search", "locate-place", "opendata-records"],
}
SILENT = {"statement", "acknowledgement"}
BATCH = 10
# A batch of ten three-line examples measures under 1,500 tokens; reasoning
# is off, so nothing else shares the budget.
MAX_TOKENS = 2500
# A brief is one long message a batch: up to 900 words and a line for each of
# its four to nine requests, whose conditions travel in the request's line.
BRIEF = {"batch": 1, "max_tokens": 8000, "sizes": (4, 9)}
# One brief in three is written the way people write a prompt for an AI assistant.
OPENING = ("This brief opens the way people write a prompt for an AI assistant: it casts the assistant in a role of "
           "its own that fits the work (\"Act as…\", \"You are…\", \"Behave like…\" and what follows, in the "
           "brief's language and in words of its own) and hands it the work in the second person; the role is no "
           "request, the work it hands over is.")
BLOCK = re.compile(r"^MESSAGE:[ \t]*(\S.*?)\s*\nREQUESTS:[ \t]*(\S.*?)\s*\nCAPABILITIES:[ \t]*(\S.*?)\s*$",
                   re.MULTILINE)


LONGEST_LINE = 160
COPIED_WORDS = 5


def copies(line: str, contracts: dict) -> bool:
    """Whether a line repeats a capability's id, title, or five words in a row
    of its description: the generator reading the contract back, which the
    router would place confidently and the model must never learn."""
    folded = " ".join(re.findall(r"\w+", line.casefold()))
    for key, value in contracts.items():
        if key in line or value["title"].casefold() in line.casefold():
            return True
        words = re.findall(r"\w+", value["description"].casefold())
        if any(" ".join(words[i:i + COPIED_WORDS]) in folded for i in range(len(words) - COPIED_WORDS + 1)):
            return True
    return False


def parse(text: str, contracts: dict, family: str, asked: list[str]) -> list[dict]:
    """Every example that has the batch's shape: no request for a statement,
    one line per asked capability for a compound, one line otherwise, each
    line for a capability asked, no line twice, none reading a contract
    back. A block that breaks the shape is dropped rather than repaired."""
    out = []
    for message, raw_requests, raw_capabilities in BLOCK.findall(text):
        requests = [part.strip() for part in raw_requests.split("|") if part.strip()]
        capabilities = [part.strip() for part in raw_capabilities.split("|") if part.strip()]
        silent = [part.upper() for part in requests] == ["NONE"] and [part.upper() for part in capabilities] == ["NONE"]
        if family in SILENT:
            if silent:
                out.append({"message": message, "requests": [], "capabilities": []})
            continue
        if (silent or len(requests) != len(capabilities) or sorted(capabilities) != sorted(asked)
                or len({part.casefold() for part in requests}) != len(requests)
                or any((family != "brief" and len(part) > LONGEST_LINE) or copies(part, contracts)
                       for part in requests)):
            continue
        out.append({"message": message, "requests": requests, "capabilities": capabilities})
    return out


def plan(roster: list[str], batches_per_cell: int, families: list[str],
         languages: list[str], brief_sets: list[list[str]] = ()) -> list[tuple[str, str, list[str], str]]:
    """Every (family, language) cell over every capability, shuffled: a
    compound batch draws two or three capabilities, a trap batch a lure,
    a targeted family only its own capabilities."""
    cells = []
    for language in languages:
        for family in families:
            if family == "brief":
                # A brief asks four or more of the capabilities one piece of work brings together.
                for _ in range(batches_per_cell):
                    whole = [item for item in random.choice(brief_sets) if item in roster]
                    size = random.randint(min(BRIEF["sizes"][0], len(whole)), len(whole))
                    cells.append(("brief", language, random.sample(whole, size), ""))
                continue
            for capability in TARGETED.get(family, roster):
                for _ in range(batches_per_cell):
                    others = [item for item in roster if item != capability]
                    if family == "tangle":
                        others = [item for item in TARGETED["tangle"] + ["presentations"] if item != capability]
                    chosen = ([capability, *random.sample(others, random.choice((1, 2)))]
                              if family in ("compound", "tangle") else [capability])
                    lure = random.choice(others) if family == "trap" else ""
                    cells.append((family, language, chosen, lure))
    random.shuffle(cells)
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", type=Path, required=True)
    ap.add_argument("--model-url", required=True)
    ap.add_argument("--model", required=True, help="the served model's name")
    ap.add_argument("--generator", required=True, help="the label every row keeps as its generator")
    ap.add_argument("--sampling", type=Path, required=True, help="JSON of the generator card's request-body keys")
    ap.add_argument("--key-file", type=Path, help="the endpoint's bearer key")
    ap.add_argument("--batches-per-cell", type=int, default=1)
    ap.add_argument("--out", default="data/raw_roster.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--languages", default=",".join(LANGUAGES))
    ap.add_argument("--brief-sets", type=Path,
                    help="JSON of the pieces of work a brief draws its capabilities from: [{\"steps\": [{\"id\"}]}]")
    args = ap.parse_args()

    random.seed(args.seed)
    sampling = json.loads(args.sampling.read_text(encoding="utf-8"))
    headers = {"Authorization": f"Bearer {args.key_file.read_text().strip()}"} if args.key_file else {}
    contracts = json.loads(args.roster.read_text(encoding="utf-8"))["en"]
    roster = sorted(contracts)
    listing = "\n".join(f"- {key}: {value['title']}. {' '.join(value['description'].split())}"
                        for key, value in contracts.items())
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["cell"] for line in out_path.read_text(encoding="utf-8").splitlines() if line}
    written = 0
    started = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as sink, httpx.Client(base_url=args.model_url, timeout=1800, headers=headers) as client:
        sets = ([[step["id"] for step in item["steps"]] for item in json.loads(args.brief_sets.read_text(encoding="utf-8"))]
                if args.brief_sets else [])
        for index, (family, language, chosen, lure) in enumerate(plan(roster, args.batches_per_cell, args.families.split(","), args.languages.split(","), sets)):
            cell = f"{args.seed}:{index}"
            if cell in done:
                continue
            # read every batch, never once at startup: a correction to the
            # prompt takes effect without restarting a run this long
            prompt = (ROOT / "prompts" / "roster_request.md").read_text(encoding="utf-8")
            filled = (prompt
                      .replace("{capabilities}", listing)
                      .replace("{batch_size}", str(BRIEF["batch"] if family == "brief" else BATCH))
                      .replace("{family}", family)
                      .replace("{output_language}", LANGUAGES[language])
                      .replace("{count}", str(len(chosen)))
                      .replace("{chosen}", ", ".join(chosen))
                      .replace("{lure}", lure or "another capability")
                      .replace("{opening}", OPENING if family == "brief" and index % 3 == 0 else ""))
            batch_started = time.perf_counter()
            try:
                response = client.post("/v1/chat/completions", json={
                    "model": args.model, "messages": [{"role": "user", "content": filled}],
                    "max_tokens": BRIEF["max_tokens"] if family == "brief" else MAX_TOKENS, **sampling,
                })
                response.raise_for_status()
            except httpx.HTTPError as error:
                print(f"  batch {index} ({family}/{language}): {error}", flush=True)
                continue
            rows = parse(response.json()["choices"][0]["message"]["content"] or "", contracts, family, chosen)
            for row in rows:
                row.update(family=family, lang=language, asked=chosen, lure=lure, cell=cell,
                           generator=args.generator)
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            written += len(rows)
            print(f"  batch {index:>4} {family:<10} {language} +{len(rows):>2} total {written:>5} "
                  f"{time.perf_counter() - batch_started:.0f}s", flush=True)
    print(f"{written} raw examples in {(time.perf_counter() - started) / 60:.1f} min -> {out_path}")


if __name__ == "__main__":
    main()
