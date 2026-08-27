"""Builds what the GRPO run was missing: silence, and a judge that is not
also the teacher.

Two artifacts:

* **dev_tasks.jsonl** — the checkpoint-selection bench. Until now the dev
  bench sampled from the same file the trainer draws from, so selection
  rewarded memorisation it could not distinguish from skill. This file is
  the held-out split only, plus none-tasks the trainer never sees.

* **grpo_train_v2.jsonl** — the training tasks plus ~1,800 tasks whose gold
  is EMPTY: messages whose SFT target was the NO_REQUEST sentinel, each
  paired with a real graph. Without them every sampled group rewards
  writing and prices silence at zero, 2,380 iterations of gradient against
  the abstention the SFT paid for.

The pairing is screened, not random: a message is only paired with a graph
where its own embedding places NO capability with a lead approaching the
margin. An unscreened pair would punish the model for a rewrite that
legitimately routes there — being wrong for being right, the worst noise a
reward can carry. Train and dev none-messages are disjoint.

    cd ~/progetti/semantic-deterministic-graph/server && \
        uv run python ~/progetti/semantic-repair-270m/train/build_dev_and_none.py
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402

LANGUAGES = {"English", "Italian", "French", "German", "Spanish"}
SAFE_LEAD = 0.06     # comfortably under the 0.10 execution margin
DEV_NONE = 300
TRAIN_NONE = 1800
GRAPH_POOL = 500


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def parse_surface(prompt: str) -> tuple[str, str] | None:
    """The trained surface back into (language, message)."""
    if ": " not in prompt or not prompt.endswith("\n=>\n"):
        return None
    language, rest = prompt.split(": ", 1)
    if language not in LANGUAGES:
        return None
    return language, rest[: -len("\n=>\n")]


def main() -> None:
    # Which rendering the silence comes from. Named rather than fixed: the
    # none-tasks are the messages whose SFT target is the sentinel, so they
    # have to come from the SAME rendering the SFT trains on. A path frozen
    # here would keep teaching silence from a dataset nobody trains on.
    ap = argparse.ArgumentParser()
    ap.add_argument("--rendered", default="train/data_all")
    ap.add_argument("--out-dev", default="data/dev_tasks.jsonl")
    ap.add_argument("--out-train", default="data/grpo_train_v2.jsonl")
    args = ap.parse_args()

    rng = random.Random(7)
    graphs = json.loads(
        (PROJECT / "data" / "reward_graphs.json").read_text(encoding="utf-8"))

    # 1. The dev bench: held-out tasks the trainer never draws from.
    dev_tasks = []
    for line in (PROJECT / "data" / "grpo_holdout.jsonl").read_text(
            encoding="utf-8").splitlines():
        msgs = json.loads(line)["messages"]
        parsed = parse_surface(msgs[1]["content"])
        spec = json.loads(msgs[2]["content"])
        if parsed is None:
            continue
        language, message = parsed
        dev_tasks.append({"graph": spec["graph"], "language": language,
                          "message": message, "gold": spec["gold"]})
    print(f"held-out ripristinati come banco: {len(dev_tasks)}")

    # 2. Silence: messages whose SFT target was the sentinel.
    none_messages = []
    seen = set()
    for line in (PROJECT / args.rendered / "train.jsonl").read_text(
            encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["completion"].strip().upper() != "NO_REQUEST":
            continue
        parsed = parse_surface(row["prompt"])
        if parsed is None or parsed in seen:
            continue
        seen.add(parsed)
        none_messages.append(parsed)
    rng.shuffle(none_messages)
    print(f"messaggi-sentinella unici: {len(none_messages)}")

    settings = get_settings()
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )
    pool = rng.sample(sorted(graphs), min(GRAPH_POOL, len(graphs)))
    node_cache: dict[str, dict] = {}

    def nodes_of(gid: str) -> dict:
        if gid not in node_cache:
            node_cache[gid] = {
                name: embedder.embed_document(f"{name}\n{text}")
                for name, text in graphs[gid]["texts"].items()
            }
        return node_cache[gid]

    accepted, rejected = [], 0
    target = DEV_NONE + TRAIN_NONE
    for language, message in none_messages:
        if len(accepted) >= target:
            break
        vector = embedder.embed_query(message)
        for gid in rng.sample(pool, 3):
            scored = sorted((cosine(vector, v) for v in nodes_of(gid).values()),
                            reverse=True)
            lead = scored[0] - scored[1] if len(scored) > 1 else scored[0]
            if lead < SAFE_LEAD:
                accepted.append({"graph": gid, "language": language,
                                 "message": message, "gold": []})
                break
        else:
            rejected += 1
    print(f"coppie schermate accettate: {len(accepted)}  "
          f"(messaggi senza grafo sicuro su 3 tentativi: {rejected})")

    dev_none, train_none = accepted[:DEV_NONE], accepted[DEV_NONE:]

    dev_all = dev_tasks + dev_none
    rng.shuffle(dev_all)
    (PROJECT / args.out_dev).write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in dev_all),
        encoding="utf-8")

    train_rows = (PROJECT / "data" / "grpo_train.jsonl").read_text(
        encoding="utf-8").splitlines()
    for t in train_none:
        train_rows.append(json.dumps({"messages": [
            {"role": "system", "content": ""},
            {"role": "user",
             "content": f"{t['language']}: {t['message']}\n=>\n"},
            {"role": "assistant",
             "content": json.dumps({"graph": t["graph"], "gold": []})},
        ]}, ensure_ascii=False))
    rng.shuffle(train_rows)
    (PROJECT / args.out_train).write_text(
        "\n".join(train_rows) + "\n", encoding="utf-8")

    print(f"banco di sviluppo: {len(dev_all)} ({len(dev_none)} silenzio) | "
          f"addestramento v2: {len(train_rows)} ({len(train_none)} silenzio)")


if __name__ == "__main__":
    main()
