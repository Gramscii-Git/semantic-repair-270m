"""Writes synthetic workspaces, one model call each, checked before kept.

    python pipeline/make_graphs.py --count 20 --out data/graphs_smoke.jsonl
    python pipeline/make_graphs.py --count 3000 --out data/graphs_v3.jsonl

Resumable: a run reads what is already in `--out` and asks only for the
rest, so a night that is interrupted continues rather than starts again.

Sizes follow the workspaces people actually draw rather than the largest
one imaginable: most between four and twenty-five capabilities, a
deliberate tail of large ones so the size a model stops coping at is a
number somebody measured instead of a case nobody covered.

Every graph is checked by `graphs.problems` and a failing one is DROPPED
with its reason printed. Nothing is repaired: a graph half-written by a
model and half-patched here is a graph nobody designed, and it would teach
whatever the patch happened to do.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from graphs import problems  # noqa: E402

# The lines of work a workspace can be about, read from a file rather than
# written here: a list in the code is a vocabulary in the engine, and it
# caps the variety at however many somebody had the patience to type. A
# first version held 47, which over three thousand graphs would have meant
# reusing each trade sixty-four times.
DOMAINS_FILE = ROOT / "data" / "domains.txt"

LANGUAGES = {"en": "English", "it": "Italian", "fr": "French",
             "de": "German", "es": "Spanish"}


def chat(url: str, prompt: str, seed: int, max_tokens: int) -> str:
    """One completion, insisting through transport errors: a dropped call
    redone is a graph, a dropped call skipped is a hole in the run."""
    from sampling import body as request_body
    body = request_body(prompt, seed, max_tokens)
    for attempt in range(4):
        try:
            with httpx.Client(timeout=600) as client:
                r = client.post(f"{url}/v1/chat/completions", json=body)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
        except (httpx.TransportError, httpx.HTTPStatusError):
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("unreachable")


def size(rng: random.Random) -> int:
    """How many capabilities this workspace draws. Nine in ten sit where
    real ones do; one in ten is deliberately large, so where a model stops
    coping is measured rather than avoided."""
    if rng.random() < 0.1:
        return rng.randint(26, 55)
    return rng.randint(4, 25)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8021")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    taken = set()
    have = 0
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line:
                taken.add(json.loads(line)["name"])
                have += 1
    # Names the set being extended already uses, so a new workspace is a new
    # workspace rather than a second map under a name already trained on.
    existing = ROOT / "data" / "existing_graph_names.txt"
    if existing.exists():
        taken |= set(existing.read_text(encoding="utf-8").split())

    domains = [
        line.strip()
        for line in DOMAINS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not domains:
        sys.exit(f"{DOMAINS_FILE} is empty: no line of work to draw a graph for")
    print(f"{len(domains)} lines of work, {args.count} graphs asked for: "
          f"each reused about {args.count / len(domains):.0f} times", flush=True)
    template = (ROOT / "prompts" / "graph.md").read_text(encoding="utf-8")
    rng = random.Random(args.seed + have)
    kept, dropped = 0, 0
    reasons: dict[str, int] = {}

    while have + kept < args.count:
        index = have + kept + dropped
        count = size(rng)
        lang = rng.choice(list(LANGUAGES))
        prompt = template.format(
            domain=rng.choice(domains), count=count,
            edges_low=0, edges_high=max(1, count // 3),
            output_language=LANGUAGES[lang],
        )
        from graphs import parse
        graph = parse(chat(args.url, prompt, args.seed + index, 200 * count + 400))
        if graph is None:
            dropped += 1
            reasons["no json"] = reasons.get("no json", 0) + 1
            continue
        wrong = problems(graph)
        if graph.get("name") in taken:
            wrong.append("name already used")
        if wrong:
            dropped += 1
            for reason in wrong[:1]:
                key = reason.split(":")[0]
                reasons[key] = reasons.get(key, 0) + 1
            continue
        graph["language"] = lang
        taken.add(graph["name"])
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(graph, ensure_ascii=False) + "\n")
        kept += 1
        if kept % 10 == 0:
            print(f"{have + kept}/{args.count} kept, {dropped} dropped",
                  flush=True)

    print(f"\n{have + kept} graphs in {args.out}, {dropped} dropped")
    for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {n:>4}  {reason}")


if __name__ == "__main__":
    main()
