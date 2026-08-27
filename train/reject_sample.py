"""L4: the model's own successes over its current failures.

    uv run --with "mlx-lm>=0.31.1" python train/reject_sample.py \
        --adapters runs/gemma3-270m-v14 --out data/rejection_v15.jsonl

Rejection sampling with the routing reward as the filter, no judge model
and no human labels: the round-one judge cost seven exact matches and
deleted the same-language behaviour this round is for.

    1. every task the current model fails, greedily;
    2. K continuations each, sampled warm;
    3. each scored by `routing_reward`, the same function the bench grades
       checkpoints with and GRPO will optimise;
    4. keep the ones that execute the gold exactly, or a strict subset with
       nothing outside — and never one that changed language or lost the
       day the question named;
    5. cap what one task contributes, so an easy task cannot flood the mix.

The pairs are supervised data whose targets are good BY THE MEASURE THAT
WILL LATER GRADE THEM. The SFT that uses them trains from the BASE model,
never on top of the GRPO'd one: training on top would pull the policy back
toward the one round one already left.

Written as they arrive and resumable: a stopped run keeps what it had, and
running it again skips the tasks already in the file.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SDG / "server"))

from dotenv import load_dotenv  # noqa: E402
from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from routing_reward import Router, date_words, served_bars, time_said  # noqa: E402
from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402

# Verdicts worth keeping. `safe` is here because a rewrite that fires a
# genuine subset of the goal and nothing outside is a correct rewrite of
# part of the message, and the seat learns more from it than from nothing.
KEEP = {"exact", "safe"}


def load_tasks(args) -> tuple[list, int]:
    """The scorable tasks, in the language they were asked in, each
    carrying the day it names. Same filter as the bench: a task whose graph
    has no translation yet is left out rather than scored across
    languages."""
    graphs = json.loads(Path(args.graphs).read_text(encoding="utf-8"))
    multi_path = Path(args.graphs_multi)
    translated = (json.loads(multi_path.read_text(encoding="utf-8"))
                  if multi_path.exists() else {})
    rows = [json.loads(line) for line in
            Path(args.tasks).read_text(encoding="utf-8").splitlines() if line]
    kept, dropped = [], 0
    for task in rows:
        if task["language"] == "English" or task["graph"] in translated.get(
            task["language"], {}
        ):
            kept.append(task)
        else:
            dropped += 1
    words = date_words()
    for task in kept:
        task["_said"] = time_said(task["message"], task["language"], words)
    return kept, dropped, graphs, translated


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "model"))
    ap.add_argument("--adapters", default=None,
                    help="the CURRENT model, whose failures are sampled")
    ap.add_argument("--tasks", default=str(PROJECT / "data" / "reward_tasks.jsonl"))
    ap.add_argument("--graphs", default=str(PROJECT / "data" / "reward_graphs.json"))
    ap.add_argument("--graphs-multi",
                    default=str(PROJECT / "data" / "reward_graphs_multi.json"))
    ap.add_argument("--out", default=str(PROJECT / "data" / "rejection_v15.jsonl"))
    ap.add_argument("--k", type=int, default=8, help="continuations per failure")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--keep", type=int, default=2, help="kept per task, at most")
    ap.add_argument("--limit", type=int, default=0, help="0 = every task")
    ap.add_argument("--bars", default="served",
                    help='"served" (the workspaces\' floor + margin) or a flat margin')
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tasks, dropped, graphs, translated = load_tasks(args)
    rng = random.Random(args.seed)
    rng.shuffle(tasks)
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"{len(tasks)} compiti ({dropped} lasciati fuori: grafo non tradotto)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Resumable on the task's own message: the file IS the record of what
    # has been tried, so a restart never re-samples what it already paid
    # for.
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["message"])
        print(f"{len(done)} compiti gia' campionati, saltati")

    load_dotenv(SDG / "server" / ".env", override=False)
    settings = get_settings()
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )
    router = Router(embedder, graphs, translated,
                    served_bars() if args.bars == "served" else float(args.bars))
    model, tokenizer = load(args.model, adapter_path=args.adapters)
    # Greedy to decide what the model already gets right, warm to look for
    # something better: the same sampler for both would either miss
    # failures or never vary the candidates.
    cold = make_sampler(temp=0.0)
    warm = make_sampler(temp=args.temp)

    counts = Counter()
    sink = out_path.open("a", encoding="utf-8")
    for n, task in enumerate(tasks, 1):
        if task["message"] in done:
            continue
        prompt = f"{task['language']}: {task['message']}\n=>\n"
        verdict, _ = router.judge(
            generate(model, tokenizer, prompt=prompt, max_tokens=96,
                     sampler=cold, verbose=False), task)
        counts[f"greedy:{verdict}"] += 1
        if verdict == "exact":
            continue

        seen, kept = set(), 0
        for _ in range(args.k):
            said = generate(model, tokenizer, prompt=prompt, max_tokens=96,
                            sampler=warm, verbose=False)
            candidate_verdict, lines = router.judge(said, task)
            counts[f"sampled:{candidate_verdict}"] += 1
            if candidate_verdict not in KEEP or not lines:
                continue
            completion = "\n".join(lines)
            if completion in seen:
                continue
            seen.add(completion)
            sink.write(json.dumps(
                {"prompt": prompt, "completion": completion,
                 "message": task["message"], "language": task["language"],
                 "verdict": candidate_verdict, "had_date": bool(task["_said"])},
                ensure_ascii=False) + "\n")
            kept += 1
            if kept >= args.keep:
                break
        sink.flush()
        counts["tenute"] += kept
        if n % 50 == 0:
            print(f"  {n}/{len(tasks)}  tenute {counts['tenute']}  "
                  f"gia' esatte {counts['greedy:exact']}", flush=True)
    sink.close()

    print(f"\n{counts['tenute']} coppie in {out_path}")
    for key in sorted(counts):
        if key != "tenute":
            print(f"  {key}: {counts[key]}")


if __name__ == "__main__":
    main()
