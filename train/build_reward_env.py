"""The reward environment: many small graphs, none of them ours.

GRPO needs a reward, and the only reward this system cares about is
whether a rewritten line makes the right capability run. Computing that
needs graphs to route against — and using the demo graph would teach the
model our own workspace, turning the held-out gate into a mirror. So the
environment is built from a corpus of a thousand unrelated graphs: help
desks, pharmacies, schools, letting agencies, each with its own
capabilities and its own messages, and the model is rewarded for placing
lines crisply in graphs it will never see again.

Two filters decide which graphs are usable, both borrowed from the
linter, because a graph whose own capabilities cannot be told apart
rewards noise:

* **self-routing** — each capability's description, asked as a question,
  must land on that capability. One that does not is not a capability
  the router could ever reach.
* **separation** — the winner must lead the runner-up by at least
  --margin. Two descriptions closer than that are one capability wearing
  two names, and no rewrite can choose between them.

A capability failing either test is PRUNED, and the graph is judged
again without it; the graph is only abandoned when fewer than two
survive. Dropping the whole graph for one bad pair threw away six good
capabilities to be rid of two, and a reward environment wants both
cleanliness and size — pruning buys them together, where lowering the
bar would trade one for the other. It has to be clean: a policy learns
from the ranking among its own samples, so a graph that punishes a right
answer for landing on a neighbour half a hundredth away does not teach a
harder lesson, it teaches noise.

    uv run --with httpx --with numpy --with python-dotenv \
        --with pydantic-settings python train/build_reward_env.py

Writes the graphs with their node vectors and the tasks that route
against them. Nothing here touches the SDG workspace or its questions.
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402

LANGUAGES = {"en": "English", "it": "Italian", "fr": "French",
             "de": "German", "es": "Spanish"}


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def route(vector, nodes: dict) -> tuple[str, float]:
    """The flat contest the router runs: the closest capability, and how
    far ahead of the next it finished."""
    scored = sorted(((cosine(vector, v), k) for k, v in nodes.items()),
                    reverse=True)
    margin = scored[0][0] - scored[1][0] if len(scored) > 1 else scored[0][0]
    return scored[0][1], margin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(
        Path.home() / "progetti" / "semantic-repair-270m" / "data" /
        "wave1_router_source.jsonl"))
    ap.add_argument("--graphs-out", default="data/reward_graphs.json")
    ap.add_argument("--tasks-out", default="data/reward_tasks.jsonl")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--max-routes", type=int, default=12)
    args = ap.parse_args()

    rows = [json.loads(line) for line in
            Path(args.source).read_text(encoding="utf-8").splitlines() if line]

    # A graph is one capability list, not one domain. The corpus names a
    # handful of domains and generated thousands of different capability
    # sets under each — "software-helpdesk" alone carries 1,702 distinct
    # capability names across its 1,385 messages — so treating a domain as
    # a graph welds a thousand unrelated graphs into one impossible
    # object. The list a message was shown IS its graph.
    graph_rows: dict[tuple, list] = defaultdict(list)
    for r in rows:
        graph_rows[(r["domain"],
                    tuple(sorted(x["name"] for x in r["routes"])))].append(r)

    descriptions: dict[tuple, Counter] = defaultdict(Counter)
    for sig, group in graph_rows.items():
        for r in group:
            for x in r["routes"]:
                descriptions[(sig, x["name"])][x["description"].strip()] += 1

    stable = {sig: sig[1] for sig in graph_rows
              if 2 <= len(sig[1]) <= args.max_routes}
    print(f"grafi distinti {len(graph_rows)} -> di taglia usabile {len(stable)}")

    settings = get_settings()
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )

    graphs, dropped = {}, Counter()
    for domain, names in stable.items():  # the (domain, capability list) key
        # One description per capability: the one the corpus used most,
        # ties broken by length, so a graph is a fixed thing.
        nodes = {}
        for name in names:
            best = max(descriptions[(domain, name)].items(),
                       key=lambda kv: (kv[1], len(kv[0])))[0]
            nodes[name] = embedder.embed_document(f"{name}\n{best}")
        texts = {name: max(descriptions[(domain, name)].items(),
                           key=lambda kv: (kv[1], len(kv[0])))[0]
                 for name in names}

        # Prune, do not abandon: the worst offender goes and the rest are
        # judged again, because a capability that cannot be reached says
        # nothing about the ones that can.
        probes = {name: embedder.embed_query(texts[name]) for name in names}
        while len(nodes) >= 2:
            failures = []
            for name in nodes:
                winner, margin = route(probes[name], nodes)
                if winner != name:
                    failures.append((-1.0, name, "non si instrada su se stessa"))
                elif margin < args.margin:
                    failures.append((margin, name, "capacita' troppo vicine"))
            if not failures:
                break
            _, worst, why = min(failures)
            dropped[why] += 1
            del nodes[worst]
            del texts[worst]
        if len(nodes) >= 2:
            # Texts only: a graph per capability list means tens of
            # thousands of graphs, and their vectors belong in memory at
            # rollout time, not in a file nobody can read. The key is the
            # capability list as GENERATED, before pruning: it is what
            # identifies the messages that were shown this graph, and a
            # key rebuilt from the survivors would match none of them.
            graphs["|".join((domain[0], *domain[1]))] = {"texts": texts}
        else:
            dropped["grafo esaurito dalla potatura"] += 1

    print(f"grafi usabili {len(graphs)}  " +
          "  ".join(f"[{k}: {v}]" for k, v in dropped.most_common()))

    tasks = []
    for sig, group in graph_rows.items():
        key = "|".join((sig[0], *sorted(sig[1])))
        if key not in graphs:
            continue
        for r in group:
            if r.get("language") not in LANGUAGES:
                continue
            # Every goal must survive in the graph. A task whose second
            # capability was pruned would punish the model for writing
            # that second line correctly, which is the worst noise a
            # reward can carry: being wrong for being right.
            nodes = graphs[key]["texts"]
            gold = sorted({g for g in r["gold"] if g in nodes})
            if not gold or len(gold) != len(set(r["gold"])):
                continue
            tasks.append({
                "graph": key, "language": LANGUAGES[r["language"]],
                "message": r["query"], "gold": gold,
            })

    Path(ROOT / args.graphs_out).write_text(
        json.dumps(graphs), encoding="utf-8")
    Path(ROOT / args.tasks_out).write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks),
        encoding="utf-8")
    multi = sum(1 for t in tasks if len(t["gold"]) > 1)
    langs = Counter(t["language"] for t in tasks)
    print(f"\ncompiti {len(tasks)} su {len(graphs)} grafi | "
          f"multi-capacita' {multi} ({100 * multi / max(len(tasks), 1):.0f}%)")
    print("  " + "  ".join(f"{k} {v}" for k, v in langs.most_common()))


if __name__ == "__main__":
    main()
