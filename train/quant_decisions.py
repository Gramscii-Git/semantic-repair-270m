"""BF16 against QAT-Q8, compared where it matters: on decisions.

An embedder quant is not judged on vector fidelity but on what the
router does with it: same winner, same state, and how far every margin
moved. A quant that changes no decision and shifts margins by noise is
free weight savings; one that flips a single confident answer is not,
whatever its cosine similarity says.

    cd server && uv run python ../../semantic-repair-270m/train/quant_decisions.py \
        --candidate-url http://127.0.0.1:9233

Routes the frozen 112 questions through the production graph under both
embedders — documents AND queries re-embedded per embedder, because a
space is only comparable to itself — and prints every disagreement.
"""

import argparse
import sys
from pathlib import Path

SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))
sys.path.insert(0, str(SDG / "bench"))

from answer_key import answer_key  # noqa: E402
from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402
from sdg.registry import load_workspace  # noqa: E402
from sdg.router import route_graph  # noqa: E402


def decisions(embedder, graph, confident, uncertain):
    nodes = {n.id: embedder.embed_document(f"{n.title}\n{n.description}")
             for n in graph.nodes}
    out = {}
    for text in answer_key():
        r = route_graph(embedder.embed_query(text), graph, nodes,
                        confident, uncertain)
        out[text] = (r.winner_id, r.state, r.margin)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-url", required=True)
    args = ap.parse_args()

    settings = get_settings()
    graph = load_workspace(SDG / "workspace.example" / "en")
    confident = graph.confident_margin or settings.confident_margin
    uncertain = graph.uncertain_margin or settings.uncertain_margin

    base = Embedder(settings.embedder_url,
                    prompts_path=settings.embedder_prompts_path,
                    dense2_path=settings.embedder_dense2_path,
                    dense3_path=settings.embedder_dense3_path)
    cand = Embedder(args.candidate_url,
                    prompts_path=settings.embedder_prompts_path,
                    dense2_path=settings.embedder_dense2_path,
                    dense3_path=settings.embedder_dense3_path)

    a = decisions(base, graph, confident, uncertain)
    b = decisions(cand, graph, confident, uncertain)

    winner_flips = state_flips = 0
    deltas = []
    for text in a:
        (wa, sa, ma), (wb, sb, mb) = a[text], b[text]
        deltas.append(abs(ma - mb))
        if wa != wb:
            winner_flips += 1
            print(f"VINCITORE DIVERSO  {wa}->{wb}  {text[:56]!r}")
        elif sa != sb:
            state_flips += 1
            print(f"stato diverso      {sa}->{sb}  (margine {ma:.4f}->{mb:.4f})  {text[:48]!r}")

    deltas.sort()
    n = len(deltas)
    print(f"\n{n} domande | vincitori cambiati: {winner_flips} | "
          f"stati cambiati: {state_flips}")
    print(f"spostamento margini: mediana {deltas[n // 2]:.4f}  "
          f"p95 {deltas[int(n * 0.95)]:.4f}  max {deltas[-1]:.4f}")


if __name__ == "__main__":
    main()
