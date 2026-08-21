"""Rebuilds the SFT set from what the two teachers already said.

The first gate found the shape of v1 wrong rather than its size: 42% of
its answers were the sentinel, and it never split a compound message,
because 37% of the rows were abstentions and 0.8% carried more than one
request. Both numbers are made here, not by the teachers, and both are
made by rules this script relaxes.

Two changes, each measured in the report it prints:

**Agreement is semantic, not literal.** The consensus pass called two
rewrites a disagreement whenever their strings differed, so "if the water
is still hot" and "if the water is still warm" went to the pile of
discards. Agreement is decided here in the embedding space the router
itself routes in: two lines agree when they sit closer than --threshold,
which is the only sense of "the same request" this system ever acts on.
Multi-request rows paid for the old rule twice over — every line had to
match — and they are the rows the model most needs.

**The sentinel is capped.** Abstention rows are trimmed to --sentinel-cap
of the total, keeping the families spread rather than the first N. The
model must learn when nothing was asked, not that nothing usually is.

    uv run --with httpx --with numpy --with python-dotenv \
        --with pydantic-settings python pipeline/recurate.py

Nothing is generated and nothing is judged: this reads the two files the
night already produced, so a run costs one embedding pass and no GPU.
"""

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402

SENTINEL = "NO_REQUEST"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def is_sentinel(row: dict) -> bool:
    req = row.get("requests") or []
    return not req or (len(req) == 1 and str(req[0]).upper().startswith(SENTINEL))


def semantic_match(embed, first: list[str], second: list[str],
                   threshold: float) -> bool:
    """Same requests, allowing the wording to differ. Every line of one
    must have a partner in the other above the threshold, and the counts
    must match: a teacher that dropped a request did not agree, however
    close the lines it kept."""
    if len(first) != len(second) or not first:
        return False
    vectors_a = [embed(line) for line in first]
    vectors_b = [embed(line) for line in second]
    free = list(range(len(second)))
    for va in vectors_a:
        best, score = None, threshold
        for j in free:
            s = cosine(va, vectors_b[j])
            if s >= score:
                best, score = j, s
        if best is None:
            return False
        free.remove(best)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agreed", default="data/dataset_v1.jsonl")
    ap.add_argument("--pairs", default="data/preference_pairs.jsonl")
    ap.add_argument("--out", default="data/dataset_v11.jsonl")
    ap.add_argument("--threshold", type=float, default=0.93)
    ap.add_argument("--sentinel-cap", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    settings = get_settings()
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )
    cache: dict[str, list[float]] = {}

    def embed(line: str) -> list[float]:
        if line not in cache:
            cache[line] = embedder.embed_query(line)
        return cache[line]

    agreed = rows(ROOT / args.agreed)
    pairs = rows(ROOT / args.pairs)
    print(f"agreed {len(agreed)}  disagreements {len(pairs)}")

    recovered = []
    for pair in pairs:
        first, second = pair.get("first") or [], pair.get("second") or []
        # A sentinel against a rewrite is a real disagreement about
        # whether anything was asked, which no distance can settle.
        if not first or not second:
            continue
        if semantic_match(embed, first, second, args.threshold):
            recovered.append({
                "index": pair.get("index"), "message": pair["message"],
                "lang": pair.get("lang"), "family": pair.get("family"),
                "requests": first, "consensus": f"semantic>={args.threshold}",
            })
    print(f"recuperate per accordo semantico: {len(recovered)} "
          f"({100 * len(recovered) / max(len(pairs), 1):.1f}% dei disaccordi)")

    pool = agreed + recovered
    sentinels = [r for r in pool if is_sentinel(r)]
    rest = [r for r in pool if not is_sentinel(r)]
    # The cap is a share of the final set, so it is solved for rather than
    # applied to the pool: keeping c% of a set whose size the trim changes
    # would land somewhere else.
    allowed = int(args.sentinel_cap * len(rest) / (1 - args.sentinel_cap))
    random.Random(args.seed).shuffle(sentinels)
    if len(sentinels) > allowed:
        by_family: dict[str, list[dict]] = {}
        for r in sentinels:
            by_family.setdefault(r.get("family") or "?", []).append(r)
        kept: list[dict] = []
        families = sorted(by_family)
        while len(kept) < allowed and any(by_family[f] for f in families):
            for f in families:
                if by_family[f] and len(kept) < allowed:
                    kept.append(by_family[f].pop())
        sentinels = kept
    final = rest + sentinels
    random.Random(args.seed).shuffle(final)

    out = ROOT / args.out
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final),
                   encoding="utf-8")

    multi = sum(1 for r in final if len(r.get("requests") or []) > 1)
    sent = sum(1 for r in final if is_sentinel(r))
    print(f"\n{args.out}: {len(final)} esempi")
    print(f"  multi-richiesta {multi} ({100 * multi / len(final):.1f}%)  "
          f"[v1: 0.8%]")
    print(f"  astensioni      {sent} ({100 * sent / len(final):.1f}%)  "
          f"[v1: 37%]")
    langs = Counter(r.get("lang") for r in final)
    print("  lingue: " + "  ".join(f"{k} {v}" for k, v in langs.most_common()))


if __name__ == "__main__":
    main()
