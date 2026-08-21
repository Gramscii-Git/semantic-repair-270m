"""Why a checkpoint produced nothing, one abstention at a time.

The dev bench counts abstentions in a single column, and three different
failures land in it: the model answers the sentinel and asks for nothing;
it writes a line that routes but misses the confident margin, which is a
rewrite that is right and not decisive; or it writes something no line of
which reaches any capability at all.

They have opposite cures. Only the first is a model that misread the
request. The second is a margin away from executing and is often cured on
the graph or in the reward rather than by more training. Counting them
together is what makes a second training round a guess.

    uv run --with "mlx-lm>=0.31.1" python train/why_abstain.py \\
        --adapters runs/grpo-epoch/best --sample 250
"""

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402

SENTINEL = "NO_REQUEST"


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default=str(PROJECT / "runs" / "grpo-epoch" / "best"))
    ap.add_argument("--model", default=str(HERE / "model-sft-12000"))
    ap.add_argument("--graphs", default=str(PROJECT / "data" / "reward_graphs.json"))
    ap.add_argument("--tasks", default=str(PROJECT / "data" / "dev_tasks.jsonl"))
    ap.add_argument("--sample", type=int, default=250)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    graphs = json.loads(Path(args.graphs).read_text(encoding="utf-8"))
    tasks = [json.loads(line) for line in
             Path(args.tasks).read_text(encoding="utf-8").splitlines() if line]
    random.Random(args.seed).shuffle(tasks)
    tasks = tasks[: args.sample]

    settings = get_settings()
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )
    node_cache: dict[str, dict] = {}

    def nodes_of(graph_id: str) -> dict:
        if graph_id not in node_cache:
            node_cache[graph_id] = {
                name: embedder.embed_document(f"{name}\n{text}")
                for name, text in graphs[graph_id]["texts"].items()
            }
        return node_cache[graph_id]

    model, tokenizer = load(args.model, adapter_path=args.adapters)
    sampler = make_sampler(temp=0.0)

    reasons = Counter()
    near_misses = []
    for task in tasks:
        if not task["gold"]:
            continue  # a message that asks for nothing: silence is the answer
        out = generate(model, tokenizer,
                       prompt=f"{task['language']}: {task['message']}\n=>\n",
                       max_tokens=96, sampler=sampler, verbose=False)
        out = out.strip().split("\n=>")[0].strip()
        said_nothing = out.upper().startswith(SENTINEL)
        lines = ([] if said_nothing
                 else [x.strip() for x in out.splitlines() if x.strip()])
        nodes = nodes_of(task["graph"])

        best_margin, best_node, executed = 0.0, "", set()
        for line in lines:
            scored = sorted(((cosine(embedder.embed_query(line), v), k)
                             for k, v in nodes.items()), reverse=True)
            margin = (scored[0][0] - scored[1][0] if len(scored) > 1
                      else scored[0][0])
            if margin >= args.margin:
                executed.add(scored[0][1])
            if margin > best_margin:
                best_margin, best_node = margin, scored[0][1]
        if executed:
            continue

        if said_nothing:
            reasons["sentinel: asked for nothing"] += 1
        elif not lines:
            reasons["wrote nothing at all"] += 1
        elif best_margin >= args.margin * 0.5:
            reasons["routed, missed the margin"] += 1
            near_misses.append((best_margin, best_node, task["gold"],
                                task["message"][:70], lines[0][:70]))
        else:
            reasons["reached no capability"] += 1

    total = sum(reasons.values())
    print(f"\n{total} astensioni su compiti che chiedevano qualcosa\n")
    for reason, n in reasons.most_common():
        print(f"  {n:>4}  {100 * n / total:5.1f}%  {reason}")

    near_misses.sort(reverse=True)
    print(f"\nle {min(12, len(near_misses))} più vicine a eseguire:")
    for margin, node, gold, message, line in near_misses[:12]:
        print(f"  {margin:.4f} -> {node} (atteso {gold})")
        print(f"      chiesto:  {message}")
        print(f"      riscritto: {line}")


if __name__ == "__main__":
    main()
