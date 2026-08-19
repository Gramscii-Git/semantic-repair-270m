"""Audits the auditor.

    python pipeline/judge_gate.py --url http://127.0.0.1:8020

The hand-written seed is known-good, so a judge must accept it. Each seed
example is then corrupted in one of the five ways a generator actually
fails, and a judge must reject every corruption. What comes back is a
confusion matrix rather than an opinion: a judge that rejects clean
examples silently starves the dataset, and one that accepts corrupted ones
poisons it.
"""

import argparse
import json
import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}

SYNONYMS = {
    "book": "reserve", "show me": "display", "tell me": "inform me about",
    "call": "phone", "order": "purchase", "taxi": "cab", "train": "rail service",
    "pharmacy": "chemist", "library": "book lending service",
    "hairdresser": "barber", "courier": "delivery driver", "pool": "swimming bath",
    "printer": "printing device", "heating": "heater", "oven": "cooker",
}

VERDICT = re.compile(r"^\s*(\d+)\s*[.)]\s*(ACCEPT|REJECT)\b[ \-–—:]*(.*)$",
                     re.MULTILINE | re.IGNORECASE)


def corrupt(row: dict, kind: str) -> dict | None:
    """One example, broken in exactly one way a generator actually breaks
    them. Returns None when this row cannot carry this corruption."""
    requests = list(row["requests"])
    if kind == "synonym":
        if not requests:
            return None
        for source, target in SYNONYMS.items():
            if source in requests[0]:
                requests[0] = requests[0].replace(source, target)
                break
        else:
            return None
    elif kind == "dropped_constraint":
        if not requests or len(requests[0].split()) < 4:
            return None
        requests[0] = " ".join(requests[0].split()[:-1])
    elif kind == "invented_split":
        if not requests:
            return None
        words = requests[0].split()
        if len(words) < 4:
            return None
        requests = [" ".join(words[:2]), " ".join(words[2:])]
    elif kind == "statement_became_request":
        if requests:
            return None
        requests = ["show me the details"]
    elif kind == "request_became_none":
        if not requests:
            return None
        requests = []
    return {**row, "requests": requests, "corruption": kind}


def render(rows: list[dict]) -> str:
    out = []
    for index, row in enumerate(rows, 1):
        requests = " | ".join(row["requests"]) if row["requests"] else "NONE"
        out.append(f"{index}. ({LANGUAGES[row['lang']]}) "
                   f"MESSAGE: {row['message']}\n   REQUESTS: {requests}")
    return "\n".join(out)


def ask(url: str, prompt: str, rows: list[dict]) -> dict[int, str]:
    body = {
        "model": "m",
        "messages": [{"role": "user",
                      "content": prompt.replace("{examples}", render(rows))}],
        "max_tokens": 700, "temperature": 0.0, "top_p": 0.95, "top_k": 64,
        "min_p": 0.0, "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    response = httpx.post(url + "/v1/chat/completions", json=body, timeout=900)
    response.raise_for_status()
    answer = response.json()["choices"][0]["message"]["content"] or ""
    return {int(n): v.upper() for n, v, _ in VERDICT.findall(answer)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8020")
    ap.add_argument("--label", default="judge")
    args = ap.parse_args()

    prompt = (ROOT / "prompts" / "judge.md").read_text(encoding="utf-8")
    seed = [json.loads(line) for line in
            (ROOT / "seed" / "golden.jsonl").read_text().splitlines() if line]

    cases = [{**row, "corruption": None} for row in seed]
    for kind in ("synonym", "dropped_constraint", "invented_split",
                 "statement_became_request", "request_became_none"):
        for row in seed:
            broken = corrupt(row, kind)
            if broken:
                cases.append(broken)

    results = []
    for start in range(0, len(cases), 10):
        batch = cases[start:start + 10]
        found = ask(args.url, prompt, batch)
        for index, row in enumerate(batch, 1):
            results.append((row, found.get(index, "MISSING")))

    clean = [(r, v) for r, v in results if r["corruption"] is None]
    broken = [(r, v) for r, v in results if r["corruption"]]
    kept = sum(1 for _, v in clean if v == "ACCEPT")
    caught = sum(1 for _, v in broken if v == "REJECT")

    print(f"== {args.label}")
    print(f"  clean kept      {kept}/{len(clean)}  "
          f"({100 * kept / len(clean):.0f}% — a judge must not starve the data)")
    print(f"  corrupt caught  {caught}/{len(broken)}  "
          f"({100 * caught / len(broken):.0f}% — a judge must not poison it)")
    by_kind: dict[str, list[int]] = {}
    for row, verdict in broken:
        stats = by_kind.setdefault(row["corruption"], [0, 0])
        stats[0] += verdict == "REJECT"
        stats[1] += 1
    for kind, (hit, total) in sorted(by_kind.items()):
        print(f"    {kind:<26} {hit}/{total}")
    missed = [r for r, v in clean if v != "ACCEPT"]
    for row in missed[:5]:
        requests = row["requests"] or "NONE"
        print(f"    rejected clean: {row['message'][:52]!r} -> {requests}")


if __name__ == "__main__":
    main()
