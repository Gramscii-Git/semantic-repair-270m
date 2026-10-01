"""Keeps the v23 gap rows the live SDG roster and the phase-1 rules agree with.

    cd <sdg>/server && uv run --frozen python ~/progetti/semantic-repair-270m-v23/pipeline/route_v23.py \
        [--raw data/raw_v23.jsonl] [--out data/gap_v23_audit.jsonl]

A row is kept when its message is in the language it is labelled with, its lines raise no phase-1
flag (no number, date or name lost or added, no repeated line, no wrong language), and routing
agrees: every line's top winner is the capability it was written for, as a multiset, for a
supported family; no line confident for an `unsupported` row. A silent row is kept as NO_REQUEST.
Rows sharing most trigrams with a probe (v22 or v23), a real held-out question or an earlier row are
dropped. Written in the audit's shape (source `gap`), so the phase-2 judge reads them next. Node
vectors are embedded here; the database is never opened.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPAIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPAIR / "train"))
sys.path.insert(0, str(REPAIR / "pipeline"))

from audit_v23 import flags_of  # noqa: E402
from route_v22 import near, trigrams  # noqa: E402
from routing_reward import date_words  # noqa: E402

SDG = Path.home() / "progetti/semantic-deterministic-graph"
LANGUAGE = {"it": "Italian", "en": "English"}
CLEAN = {"multi", "no_request"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw_v23.jsonl")
    ap.add_argument("--out", default="data/gap_v23_audit.jsonl")
    args = ap.parse_args()

    from sdg.capability_runs import routable_nodes
    from sdg.config import get_settings
    from sdg.embeddings import Embedder
    from sdg.graph import bars
    from sdg.language import language_of
    from sdg.plugins import enabled_roots, load_plugins
    from sdg.registry import language_dir, load_workspace
    from sdg.router import route_graph

    settings = get_settings()
    embedder = Embedder(settings.embedder_url, prompts_path=settings.embedder_prompts_path,
                        dense2_path=settings.embedder_dense2_path, dense3_path=settings.embedder_dense3_path)
    registry = load_plugins(settings.plugins_dir)
    words = date_words()

    held = [json.loads(line)["question"] for name in ("probes_v22.jsonl", "probes_v23.jsonl")
            for line in (REPAIR / "train" / name).read_text().splitlines()]
    held += [json.loads(line)["question"] for line in (SDG / "bench/dev/real-heldout.jsonl").read_text().splitlines()]
    held_grams = [trigrams(text) for text in held]
    seen: list[set[str]] = []
    tally: Counter = Counter()
    kept = []
    rows = [json.loads(line) for line in (REPAIR / args.raw).read_text(encoding="utf-8").splitlines() if line]
    for code, language in LANGUAGE.items():
        graph = load_workspace(language_dir(settings.workspace_dir, code), settings.http_credentials,
                               plugins=enabled_roots(registry, code),
                               installed=[plugin.manifest.id for plugin in registry.installed])
        graph_bars = bars(graph, settings.bars())
        allowed = routable_nodes(graph, {"document": []})
        vectors = {node.id: embedder.embed_document(f"{node.title}\n{node.description}") for node in graph.nodes}
        for index, row in enumerate(rows):
            if row["lang"] != code:
                continue
            message = row["message"].strip()
            lines = [line.strip().rstrip(".") for line in row["requests"]]
            grams = trigrams(message)
            if language_of(message, language) != language:
                tally["message not in its language"] += 1
                continue
            if near(grams, held_grams):
                tally["near a held-out question"] += 1
                continue
            if near(grams, seen):
                tally["near an earlier row"] += 1
                continue
            flags = flags_of(message, language, lines, words)
            # A correction drops the value it corrects: only what a line adds is a defect there.
            allowed_flags = CLEAN | ({"number_lost", "name_lost", "date_lost"} if row["family"] == "correction" else set())
            if set(flags) - allowed_flags:
                tally[f"flag {row['family']}"] += 1
                continue
            if lines:
                results = [route_graph(embedder.embed_query(line), graph, vectors, graph_bars, allowed)
                           for line in lines]
                if row["family"] == "unsupported":
                    if any(result.state == "confident" for result in results):
                        tally["unsupported line confident"] += 1
                        continue
                elif Counter(result.winner_id for result in results) != Counter(row["capabilities"]):
                    tally[f"routed off {row['family']}"] += 1
                    continue
            seen.append(grams)
            tally[f"kept {row['family']} {code}"] += 1
            kept.append({"source": "gap", "index": index, "family": row["family"], "language": language,
                         "message": message, "lines": lines, "capabilities": row["capabilities"],
                         "flags": flags})
    (REPAIR / args.out).write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in kept),
                                   encoding="utf-8")
    print(json.dumps(dict(sorted(tally.items())), indent=1), f"\n{len(kept)} rows -> {args.out}")


if __name__ == "__main__":
    main()
