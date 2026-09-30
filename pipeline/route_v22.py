"""Keeps the v22 rows the live SDG roster agrees with, as prompt/completion pairs.

    cd <sdg>/server && uv run --frozen python ~/progetti/semantic-repair-270m/pipeline/route_v22.py \
        [--raw data/raw_v22.jsonl] [--out data/rows_v22.jsonl]

A request row is kept when every line's top winner, on the workspace of its
language, is the capability it was written for (the floor is not asked: the
rows teach the lines that fall under it), when its numbers are the message's
numbers, and when every capitalised word of a line past the first is in the
message. A silent row is kept as NO_REQUEST. Rows sharing most trigrams with
a probe, a real held-out question or an earlier row are dropped. Node vectors
are embedded here as the router embeds them; the database is never opened.
"""
import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

REPAIR = Path(__file__).resolve().parents[1]
SDG = Path.home() / "progetti/semantic-deterministic-graph"
LANGUAGE = {"it": "Italian", "en": "English"}
NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")
NEAR = 0.6


def fold(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def trigrams(text: str) -> set[str]:
    words = fold(text).split()
    return {" ".join(words[i:i + 3]) for i in range(max(1, len(words) - 2))}


def near(grams: set[str], seen: list[set[str]]) -> bool:
    return any(len(grams & other) / len(grams | other) >= NEAR for other in seen if grams | other)


def faithful(message: str, lines: list[str]) -> bool:
    """Same numbers, and no capitalised word the message never had."""
    if Counter(NUMBER.findall(message)) != Counter(n for line in lines for n in NUMBER.findall(line)):
        return False
    words = set(fold(message).split())
    return all(fold(word) in words or not fold(word)
               for line in lines for word in line.split()[1:] if word[:1].isupper())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw_v22.jsonl")
    ap.add_argument("--out", default="data/rows_v22.jsonl")
    args = ap.parse_args()

    from sdg.capability_runs import routable_nodes
    from sdg.config import get_settings
    from sdg.embeddings import Embedder
    from sdg.plugins import enabled_roots, load_plugins
    from sdg.graph import bars
    from sdg.registry import language_dir, load_workspace
    from sdg.router import route_graph

    settings = get_settings()
    embedder = Embedder(settings.embedder_url, prompts_path=settings.embedder_prompts_path,
                        dense2_path=settings.embedder_dense2_path, dense3_path=settings.embedder_dense3_path)
    registry = load_plugins(settings.plugins_dir)

    held = [json.loads(line)["question"] for line in (REPAIR / "train/probes_v22.jsonl").read_text().splitlines()]
    held += [json.loads(line)["question"] for line in (SDG / "bench/dev/real-heldout.jsonl").read_text().splitlines()]
    held_grams = [trigrams(text) for text in held]
    seen: list[set[str]] = []
    tally: Counter = Counter()
    kept = []
    rows = [json.loads(line) for line in (REPAIR / args.raw).read_text(encoding="utf-8").splitlines() if line]
    for code in LANGUAGE:
        graph = load_workspace(language_dir(settings.workspace_dir, code), settings.http_credentials,
                               plugins=enabled_roots(registry, code),
                               installed=[plugin.manifest.id for plugin in registry.installed])
        graph_bars = bars(graph, settings.bars())
        allowed = routable_nodes(graph, {"document": []})
        vectors = {node.id: embedder.embed_document(f"{node.title}\n{node.description}") for node in graph.nodes}
        for row in (item for item in rows if item["lang"] == code):
            message = row["message"].strip()
            lines = [line.strip().rstrip(".") for line in row["requests"]]
            grams = trigrams(message)
            if near(grams, held_grams):
                tally["near a held-out question"] += 1
                continue
            if near(grams, seen):
                tally["near an earlier row"] += 1
                continue
            if lines:
                if not faithful(message, lines):
                    tally["numbers or names changed"] += 1
                    continue
                winners = [route_graph(embedder.embed_query(line), graph, vectors, graph_bars,
                                       allowed).winner_id for line in lines]
                if winners != row["capabilities"]:
                    tally[f"routed off {row['family']}"] += 1
                    continue
            seen.append(grams)
            tally[f"kept {row['family']} {code}"] += 1
            kept.append({"prompt": f"{LANGUAGE[code]}: {message}\n=>\n",
                         "completion": "\n".join(lines) or "NO_REQUEST", "family": row["family"]})
    (REPAIR / args.out).write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in kept),
                                   encoding="utf-8")
    print(json.dumps(dict(sorted(tally.items())), indent=1), f"\n{len(kept)} rows -> {args.out}")


if __name__ == "__main__":
    main()
