"""Keeps the v22 rows the live SDG roster agrees with, as prompt/completion pairs.

    cd <sdg>/server && uv run --frozen python ~/progetti/semantic-repair-270m/pipeline/route_v22.py \
        [--raw data/raw_v22.jsonl] [--out data/rows_v22.jsonl] [--rejected data/routed_off.jsonl]

A request row is kept when every line's top winner, on the workspace of its
language (the English one for a language SDG has no workspace for), is the
capability it was written for (the floor is not asked: the
rows teach the lines that fall under it; with --confident every line must be
placed confidently and the message itself must not be, so the row teaches a
repair the router needs), when its numbers are the message's
numbers (a brief's lines only bring none of their own), when every
capitalised word of a line past the first is in the message, and when the
message is read as written in its language (or in none). A silent row is kept as NO_REQUEST. Rows sharing most trigrams with
a probe, a real held-out question, a --held message or an earlier row are
dropped. Node vectors
are embedded here as the router embeds them; the database is never opened.
With --rejected, the rows whose lines went elsewhere are written there, each
with the capability every line reached (`routed`), for pipeline/judge_lines.py;
with --judged, a row that pipeline settled keeps the judges' capabilities and
is not routed again.
"""
import argparse
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

REPAIR = Path(__file__).resolve().parents[1]
SDG = Path.home() / "progetti/semantic-deterministic-graph"
LANGUAGE = {"it": "Italian", "en": "English", "fr": "French", "de": "German", "es": "Spanish"}
# The graph a message is routed on: its language's own workspace, else the English one, as an English SDG reads a
# reader writing in a language it has no workspace for.
GRAPH = {"it": "it", "en": "en", "fr": "en", "de": "en", "es": "en"}
NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")
NEAR = 0.6


def fold(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def trigrams(text: str) -> set[str]:
    words = fold(text).split()
    return {" ".join(words[i:i + 3]) for i in range(max(1, len(words) - 2))}


def near(grams: set[str], seen: list[set[str]]) -> bool:
    return any(len(grams & other) / len(grams | other) >= NEAR for other in seen if grams | other)


def faithful(message: str, lines: list[str], whole: bool = True) -> bool:
    """The message's numbers, and no capitalised word the message never had. With `whole` every number of the message
    is in the lines; a brief's numbers of method ("at least three years", "a weight changed by 20%") bind the work,
    not a request, so there the lines only bring no number of their own."""
    written = Counter(n for line in lines for n in NUMBER.findall(line))
    held = Counter(NUMBER.findall(message))
    if (written != held) if whole else (written - held):
        return False
    words = set(fold(message).split())
    # A name folds into its words ("Emilia-Romagna" into "emilia romagna"): each of them is the message's.
    return all(inflected(token, words) for line in lines for word in line.split()[1:] if word[:1].isupper()
               for token in fold(word).split())


def inflected(token: str, words: set[str]) -> bool:
    """Whether the message holds a word, itself or in another inflection: a word sharing with it, from the start, four
    fifths of the shorter one and five letters at least ("Margenstruktur" in "Margenstrukturen"), as German writes
    every noun with a capital."""
    return token in words or len(token) >= 5 and any(
        len(common := os.path.commonprefix([token, word])) >= max(5, 0.8 * min(len(token), len(word)))
        for word in words)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw_v22.jsonl")
    ap.add_argument("--out", default="data/rows_v22.jsonl")
    ap.add_argument("--held", action="append", default=[], type=Path,
                    help="a JSONL file whose lines' \"message\" are held out as well (repeatable)")
    ap.add_argument("--confident", action="store_true",
                    help="keep a request row only when its lines route confidently and its message does not")
    ap.add_argument("--rejected", type=Path,
                    help="a JSONL file of the rows whose lines went elsewhere, each with where they went")
    ap.add_argument("--judged", action="store_true",
                    help="a row carrying `judged` (pipeline/judge_lines.py) keeps its lines' capabilities unrouted")
    args = ap.parse_args()

    from sdg.capability_runs import routable_nodes
    from sdg.config import get_settings
    from sdg.embeddings import Embedder
    from sdg.plugins import enabled_roots, load_plugins
    from sdg.graph import bars
    from sdg.language import language_of
    from sdg.registry import language_dir, load_workspace
    from sdg.router import route_graph

    settings = get_settings()
    embedder = Embedder(settings.embedder_url, prompts_path=settings.embedder_prompts_path,
                        dense2_path=settings.embedder_dense2_path, dense3_path=settings.embedder_dense3_path)
    registry = load_plugins(settings.plugins_dir)

    held = [json.loads(line)["question"] for line in (REPAIR / "train/probes_v22.jsonl").read_text().splitlines()]
    held += [json.loads(line)["question"] for line in (SDG / "bench/dev/real-heldout.jsonl").read_text().splitlines()]
    held += [json.loads(line)["message"] for path in args.held for line in path.read_text().splitlines() if line]
    held_grams = [trigrams(text) for text in held]
    seen: list[set[str]] = []
    tally: Counter = Counter()
    kept, off = [], []
    rows = [json.loads(line) for line in (REPAIR / args.raw).read_text(encoding="utf-8").splitlines() if line]
    for code in sorted(set(GRAPH.values())):
        graph = load_workspace(language_dir(settings.workspace_dir, code), settings.http_credentials,
                               plugins=enabled_roots(registry, code),
                               installed=[plugin.manifest.id for plugin in registry.installed])
        graph_bars = bars(graph, settings.bars())
        allowed = routable_nodes(graph, {"document": []})
        # A brief works on the files the reader uploaded: it routes as a chat with documents selected.
        documented = routable_nodes(graph, {"document": ["selected"]})
        vectors = {node.id: embedder.embed_document(f"{node.title}\n{node.description}") for node in graph.nodes}
        for row in (item for item in rows if GRAPH[item["lang"]] == code):
            message = row["message"].strip()
            lines = [line.strip().rstrip(".") for line in row["requests"]]
            grams = trigrams(message)
            if near(grams, held_grams):
                tally["near a held-out question"] += 1
                continue
            if (written := language_of(message, "")) and written != LANGUAGE[row["lang"]]:
                tally["not written in its language"] += 1
                continue
            if near(grams, seen):
                tally["near an earlier row"] += 1
                continue
            if lines:
                if not faithful(message, lines, whole=row["family"] != "brief"):
                    tally["numbers or names changed"] += 1
                    continue
                scope = documented if row["family"] == "brief" else allowed
                routed = [] if args.judged and "judged" in row else [
                    route_graph(embedder.embed_query(line), graph, vectors, graph_bars, scope) for line in lines]
                if routed and [result.winner_id for result in routed] != row["capabilities"]:
                    tally[f"routed off {row['family']}"] += 1
                    off.append({**row, "routed": [result.winner_id for result in routed]})
                    continue
                if args.confident and any(result.state != "confident" for result in routed):
                    tally[f"a line under the bars {row['family']}"] += 1
                    continue
                if args.confident and route_graph(embedder.embed_query(message), graph, vectors, graph_bars,
                                                  allowed).state == "confident":
                    tally[f"the message routes alone {row['family']}"] += 1
                    continue
            seen.append(grams)
            tally[f"kept {row['family']} {row['lang']}"] += 1
            kept.append({"prompt": f"{LANGUAGE[row['lang']]}: {message}\n=>\n",
                         "completion": "\n".join(lines) or "NO_REQUEST", "family": row["family"]})
    (REPAIR / args.out).write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in kept),
                                   encoding="utf-8")
    if args.rejected:
        (REPAIR / args.rejected).write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in off),
                                            encoding="utf-8")
    print(json.dumps(dict(sorted(tally.items())), indent=1), f"\n{len(kept)} rows -> {args.out}")


if __name__ == "__main__":
    main()
