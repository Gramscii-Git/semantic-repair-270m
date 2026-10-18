"""Two judges for the lines the router placed elsewhere: route_v22.py --rejected writes the rows whose lines went to
other capabilities than the ones they were written for, and here two teachers read each such line beside the two
capabilities' contracts, in an order drawn per line, and say which one it asks for. A row is written back when both
judges give every such line its own capability, or both give it the router's (the line is relabelled); a row on
whose lines they differ is left out. The rows written carry `judged`, the lines the judges settled, for route_v22.py
--judged, which takes the judges' word for those rows instead of the router's.

    python pipeline/judge_lines.py --rejected data/round2/routed-off.jsonl --roster data/roster_round2_documents.json \
        --out data/round2/raw-judged.jsonl --first URL CARD KEY --second URL CARD KEY [--workers 24]

--first and --second are the judges: a chat-completions server's base URL, its greedy card and its bearer key file.
A stopped run goes on: a row written to OUT, or left out to OUT with the suffix .left.jsonl, is not asked again; a
row whose call failed is.
"""

import argparse
import hashlib
import json
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from languages import LANGUAGES

ROOT = Path(__file__).resolve().parents[1]


def seat(url: str, card: Path, key: Path):
    """A function asking the model `url` serves, with `card`'s sampling and room for one letter: the prompt in, the
    answer out."""
    sampling = json.loads(card.read_text(encoding="utf-8"))
    client = httpx.Client(base_url=url, timeout=600, headers={"Authorization": f"Bearer {key.read_text().strip()}"})
    model = client.get("/v1/models").json()["data"][0]["id"]

    def ask(prompt: str) -> str:
        response = client.post("/v1/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": prompt}], **sampling, "max_tokens": 4})
        response.raise_for_status()
        return (response.json()["choices"][0]["message"]["content"] or "").strip()
    return ask


def identity(row: dict) -> str:
    return f"{row['cell']}|{hashlib.sha256(row['message'].encode()).hexdigest()[:16]}"


def judged(row: dict, contracts: dict, judges, prompt: str) -> tuple[dict | None, str]:
    """The row with every line the router sent elsewhere settled by both judges, or None and why it is left out."""
    labels, settled = list(row["capabilities"]), []
    for index, (line, wanted, reached) in enumerate(zip(row["requests"], row["capabilities"], row["routed"],
                                                        strict=True)):
        if wanted == reached:
            continue
        if reached not in contracts:
            return None, "a line reached a capability the roster does not hold"
        pair = [wanted, reached]
        random.Random(f"{identity(row)}:{index}").shuffle(pair)
        asked = prompt.format(language=LANGUAGES[row["lang"]], line=line, first=contracts[pair[0]],
                              second=contracts[pair[1]])
        votes = {pair["AB".index(answer[0].upper())] if answer[:1].upper() in ("A", "B") else None
                 for answer in (judge(asked) for judge in judges)}
        if len(votes) != 1 or None in votes:
            return None, "the judges differ"
        labels[index] = votes.pop()
        settled.append(index)
    return {**{key: value for key, value in row.items() if key != "routed"}, "capabilities": labels,
            "judged": settled}, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rejected", type=Path, required=True)
    ap.add_argument("--roster", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first", nargs=3, metavar=("URL", "CARD", "KEY"), required=True)
    ap.add_argument("--second", nargs=3, metavar=("URL", "CARD", "KEY"), required=True)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    contracts = {cid: f"{item['title']}: {' '.join(item['description'].split())}"
                 for cid, item in json.loads((ROOT / args.roster).read_text(encoding="utf-8"))["en"].items()}
    judges = [seat(url, Path(card), Path(key)) for url, card, key in (args.first, args.second)]
    prompt = (ROOT / "prompts" / "judge_lines.md").read_text(encoding="utf-8")
    out = ROOT / args.out
    left = out.with_name(out.name.removesuffix(".jsonl") + ".left.jsonl")
    done = {identity(json.loads(line)) for path in (out, left) if path.exists()
            for line in path.read_text(encoding="utf-8").splitlines() if line}
    rows = [row for row in (json.loads(line) for line in (ROOT / args.rejected).read_text(encoding="utf-8").splitlines()
                            if line) if identity(row) not in done]
    lock, tally = threading.Lock(), Counter()

    def work(row: dict) -> None:
        try:
            found, why = judged(row, contracts, judges, prompt)
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as error:
            with lock:
                tally["call failed"] += 1
                print(f"  {identity(row)}: {type(error).__name__}: {error}", flush=True)
            return
        with lock:
            with (out if found else left).open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(found or {**row, "left": why}, ensure_ascii=False) + "\n")
            tally["judged" if found else why] += 1
            if sum(tally.values()) % 200 == 0:
                print(f"  {sum(tally.values())} of {len(rows)}: {dict(tally)}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, rows))
    print(json.dumps(dict(tally), indent=1), f"\n{tally['judged']} rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
