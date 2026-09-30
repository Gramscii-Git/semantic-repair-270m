"""How sure the served repair is when it answers NO_REQUEST, and what it would have written instead.

    cd <sdg>/server && uv run --frozen python ~/progetti/semantic-repair-270m/train/calibrate_v22.py \
        --model http://127.0.0.1:9652 --out ~/progetti/semantic-repair-270m/runs/calibrate_v22

For every Italian or English question of the dev set (bench/dev/it-live, the threshold is chosen here) and of the
481 real held-out questions (only measured): the greedy completion with the probability of its first
token; when that completion is the sentinel, the best first token that is not "NO", continued greedily,
is the alternative. Every line is routed on its language's roster with node vectors embedded here, so
the database is never opened. A question counts as fired when its own route is not confident, as the
engine's repair condition reads (the catalogue evidence is not applied).
"""
import argparse
import json
import math
from pathlib import Path

import httpx

SDG = Path.home() / "progetti/semantic-deterministic-graph"
SENTINEL = "NO_REQUEST"
LANGUAGE = {"it": "Italian", "en": "English"}


def ask(client: httpx.Client, prompt: str) -> tuple[str, list[dict]]:
    """The raw completion up to the stop, leading space kept: a continuation is joined to its first token."""
    response = client.post("/v1/completions", json={
        "prompt": prompt, "stop": ["\n=>"], "temperature": 0.0, "repeat_penalty": 1.0,
        "max_tokens": 96, "logprobs": 5,
    })
    response.raise_for_status()
    choice = response.json()["choices"][0]
    return choice["text"].split("\n=>")[0], choice["logprobs"]["content"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from sdg.capability_runs import routable_nodes
    from sdg.config import get_settings
    from sdg.embeddings import Embedder
    from sdg.graph import bars
    from sdg.plugins import enabled_roots, load_plugins
    from sdg.registry import language_dir, load_workspace
    from sdg.router import route_graph

    settings = get_settings()
    embedder = Embedder(settings.embedder_url, prompts_path=settings.embedder_prompts_path,
                        dense2_path=settings.embedder_dense2_path, dense3_path=settings.embedder_dense3_path)
    registry = load_plugins(settings.plugins_dir)
    rosters = {}
    for code in LANGUAGE:
        graph = load_workspace(language_dir(settings.workspace_dir, code), settings.http_credentials,
                               plugins=enabled_roots(registry, code),
                               installed=[plugin.manifest.id for plugin in registry.installed])
        vectors = {node.id: embedder.embed_document(f"{node.title}\n{node.description}") for node in graph.nodes}
        rosters[code] = (graph, vectors, bars(graph, settings.bars()), routable_nodes(graph, {"document": []}))

    def route(code: str, text: str):
        graph, vectors, graph_bars, allowed = rosters[code]
        return route_graph(embedder.embed_query(text), graph, vectors, graph_bars, allowed)

    items = [{"set": "dev", "question": row["text"], "lang": row["lang"], "label": row["label"]}
             for row in map(json.loads, (SDG / "bench/dev/it-live/dev_questions.jsonl").read_text().splitlines())
             if row["lang"] in LANGUAGE]
    items += [{"set": "real", "question": row["question"], "lang": "it", "label": row["label"]}
              for row in map(json.loads, (SDG / "bench/dev/real-heldout.jsonl").read_text().splitlines())]
    client = httpx.Client(base_url=args.model, timeout=None)
    for index, item in enumerate(items):
        prompt = f"{LANGUAGE[item['lang']]}: {item['question']}\n=>\n"
        original = route(item["lang"], item["question"])
        item["fired"] = original.state != "confident" or len(original.called) > 1
        completion, tokens = ask(client, prompt)
        item["completion"] = completion.strip()
        first = tokens[0]
        item["p_first"] = math.exp(first["logprob"])
        if item["completion"] == SENTINEL:
            others = [top for top in first["top_logprobs"] if top["token"].strip() and top["token"] != "NO"]
            if others:
                head = others[0]["token"]
                rest, _ = ask(client, prompt + head)
                item["alternative"] = (head + rest).strip()
                item["p_alternative"] = math.exp(others[0]["logprob"])
                lines = [line.strip() for line in item["alternative"].splitlines() if line.strip()]
                results = [route(item["lang"], line) for line in lines]
                item["alternative_winners"] = [result.winner_id for result in results]
                item["alternative_states"] = [result.state for result in results]
        if index % 200 == 0:
            print(f"{index}/{len(items)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
                                                encoding="utf-8")
    print(f"{len(items)} questions -> {args.out / 'calibration.jsonl'}")


if __name__ == "__main__":
    main()
