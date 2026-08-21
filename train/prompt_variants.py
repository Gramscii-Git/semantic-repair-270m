"""Does a fine-tuned model still profit from being told what to do?

The model was trained on one surface and nothing else, so any instruction
is text it has never read. Whether that costs or helps is a measurement,
not an opinion: each variant runs the served model over the held-out dev
tasks and is graded the way production grades — by routing, with only
lines clearing the margin executing.

Both directions are measured, because an instruction can buy coverage by
spending silence. Request-tasks score exact/safe/abstain/harm; silence
tasks (empty gold) score one number only: how often something executed
that should not have.

    cd server && uv run python \
        ~/progetti/semantic-repair-270m/train/prompt_variants.py --sample 220
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import httpx

PROJECT = Path(__file__).resolve().parents[1]
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402

SENTINEL = "NO_REQUEST"

# The trained surface, and instructions that try to help it. Each states
# something the model already learned; the question is what the words cost.
VARIANTS = {
    "nuda": "{lang}: {q}\n=>\n",
    "una-riga": "One line per request.\n{lang}: {q}\n=>\n",
    "spezza": "Split every request onto its own line.\n{lang}: {q}\n=>\n",
    "spezza-taci": ("Split every request onto its own line. "
                    "If nothing is asked, answer NO_REQUEST.\n{lang}: {q}\n=>\n"),
    "dopo": "{lang}: {q}\n(one line per request)\n=>\n",
    "etichetta": "task: restate requests\n{lang}: {q}\n=>\n",
}


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-url", default="http://127.0.0.1:9250")
    ap.add_argument("--tasks", default=str(PROJECT / "data" / "dev_tasks.jsonl"))
    ap.add_argument("--graphs", default=str(PROJECT / "data" / "reward_graphs.json"))
    ap.add_argument("--sample", type=int, default=220)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    graphs = json.loads(Path(args.graphs).read_text(encoding="utf-8"))
    tasks = [json.loads(line) for line in
             Path(args.tasks).read_text(encoding="utf-8").splitlines() if line]
    random.Random(args.seed).shuffle(tasks)
    tasks = tasks[: args.sample]
    asked = [t for t in tasks if t["gold"]]
    silent = [t for t in tasks if not t["gold"]]
    multi = [t for t in asked if len(t["gold"]) > 1]
    print(f"{len(asked)} con richiesta ({len(multi)} a piu' capacita') + "
          f"{len(silent)} di silenzio\n")

    settings = get_settings()
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )
    client = httpx.Client(base_url=args.model_url, timeout=None)
    node_cache: dict[str, dict] = {}
    line_cache: dict[str, list] = {}

    def nodes_of(gid: str) -> dict:
        if gid not in node_cache:
            node_cache[gid] = {
                name: embedder.embed_document(f"{name}\n{text}")
                for name, text in graphs[gid]["texts"].items()
            }
        return node_cache[gid]

    def executed_of(lines: list[str], gid: str) -> set:
        nodes = nodes_of(gid)
        out = set()
        for line in lines:
            if line not in line_cache:
                line_cache[line] = embedder.embed_query(line)
            ranked = sorted(((cosine(line_cache[line], v), k)
                             for k, v in nodes.items()), reverse=True)
            lead = ranked[0][0] - ranked[1][0] if len(ranked) > 1 else ranked[0][0]
            if lead >= args.margin:
                out.add(ranked[0][1])
        return out

    def answer(prompt: str) -> list[str]:
        r = client.post("/v1/completions", json={
            "model": "r", "prompt": prompt, "max_tokens": 96,
            "temperature": 0.0, "repeat_penalty": 1.0, "stop": ["\n=>"]})
        r.raise_for_status()
        text = r.json()["choices"][0]["text"].strip()
        if text.upper().startswith(SENTINEL):
            return []
        return [x.strip() for x in text.splitlines() if x.strip()]

    print(f"{'variante':<14} {'exact':>6} {'safe':>5} {'astiene':>8} "
          f"{'SBAGLIA':>8} {'spezza':>8} {'rompe il silenzio':>18}")
    for name, template in VARIANTS.items():
        counts = {"exact": 0, "safe": 0, "abstain": 0, "harm": 0}
        split_right = 0
        for task in asked:
            lines = answer(template.format(lang=task["language"], q=task["message"]))
            executed = executed_of(lines, task["graph"])
            gold = set(task["gold"])
            if not executed:
                counts["abstain"] += 1
            elif executed == gold:
                counts["exact"] += 1
            elif executed <= gold:
                counts["safe"] += 1
            else:
                counts["harm"] += 1
            if len(gold) > 1 and len(lines) > 1:
                split_right += 1
        broke = 0
        for task in silent:
            lines = answer(template.format(lang=task["language"], q=task["message"]))
            if executed_of(lines, task["graph"]):
                broke += 1
        print(f"{name:<14} {counts['exact']:>6} {counts['safe']:>5} "
              f"{counts['abstain']:>8} {counts['harm']:>8} "
              f"{f'{split_right}/{len(multi)}':>8} "
              f"{f'{broke}/{len(silent)}':>18}")


if __name__ == "__main__":
    main()
