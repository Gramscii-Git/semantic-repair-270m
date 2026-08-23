"""Scores checkpoints on the dev bench: routing, on graphs that are not ours.

Picking a checkpoint by how often its text matches the target measures
the wrong thing — the model is paid for lines that ROUTE, and two
wordings of the same request score identically on text while landing a
hundredth apart in the space that decides. This scores what the frozen
gate scores, on thirteen thousand tasks from a thousand unrelated graphs,
so a checkpoint can be chosen without ever reading the gate's questions.

    uv run --with "mlx-lm>=0.31.1" python train/score_on_env.py \
        --adapters runs/gemma3-270m-all --sample 300

Grading is the fire bench's, verbatim in spirit: only lines that clear
the confident margin execute; exact means the executed capabilities are
the goal, safe a genuine subset, abstain nothing executed, harm anything
outside. Decoding is greedy, so a score is a fact rather than a sample.

The same routing function is what a GRPO reward will call: whatever is
measured here is what will later be optimised, which is the point.

Language is part of the grade, not a detail beside it. A rewrite is meant
to route inside a workspace written in the language it was asked in, so
the contracts it is compared against are in that language too, and an
answer that changed language is counted as its own failure rather than as
a routing miss. The detector agreed with the tasks' own labels on 399 of
400 sampled messages; re-measure if the tasks change.
"""

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402
from sdg.language import language_of  # noqa: E402

SENTINEL = "NO_REQUEST"


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def grade(executed: set, gold: set) -> str:
    # An empty gold is a message that asks for nothing: executing anything
    # on it is the harm this system exists to avoid, and abstaining is the
    # exact answer, not a miss.
    if not gold:
        return "exact" if not executed else "harm"
    if not executed:
        return "abstain"
    if executed == gold:
        return "exact"
    if executed <= gold:
        return "safe"
    return "harm"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default=str(PROJECT / "runs" / "gemma3-270m-all"))
    ap.add_argument("--model", default=str(HERE / "model"))
    ap.add_argument("--graphs", default=str(PROJECT / "data" / "reward_graphs.json"))
    ap.add_argument("--graphs-multi",
                    default=str(PROJECT / "data" / "reward_graphs_multi.json"),
                    help="the same graphs with their descriptions translated, "
                         "by language: a non-English task is scored against "
                         "these or not scored at all")
    ap.add_argument("--tasks", default=str(PROJECT / "data" / "reward_tasks.jsonl"))
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--every", type=int, default=1,
                    help="judge one checkpoint in N, oldest first")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    graphs = json.loads(Path(args.graphs).read_text(encoding="utf-8"))
    # The same graphs in the question's own language. A rewrite is meant to
    # route inside a workspace written in the language it was asked in, so
    # scoring an Italian rewrite against English contracts measures whether
    # the EMBEDDER crosses languages and reports it as the rewrite's fault:
    # two effects, one number, and the wrong one moves.
    translated = {}
    multi_path = Path(args.graphs_multi)
    if multi_path.exists():
        translated = json.loads(multi_path.read_text(encoding="utf-8"))
    tasks = [json.loads(line) for line in
             Path(args.tasks).read_text(encoding="utf-8").splitlines() if line]
    # A task whose graph has not been translated yet is left out rather than
    # scored across languages, and how many were left out is printed: a
    # bench that quietly drops a fifth of its tasks reads as a bench that
    # covered everything.
    kept, dropped = [], 0
    for task in tasks:
        if task["language"] == "English" or task["graph"] in translated.get(
            task["language"], {}
        ):
            kept.append(task)
        else:
            dropped += 1
    tasks = kept
    # Sampled once and reused for every checkpoint: candidates compared on
    # different tasks are not compared at all.
    #
    # And sampled evenly across languages, not off the top of the shuffled
    # pile. English is a third of the tasks and every one of them is
    # scorable, while the others depend on how far the translation got: a
    # straight draw would be 61% English and would measure the one language
    # the seat already handles. A language short of its share gives what it
    # has, and the shortfall is printed rather than quietly redistributed.
    rng = random.Random(args.seed)
    rng.shuffle(tasks)
    by_language: dict[str, list] = {}
    for task in tasks:
        by_language.setdefault(task["language"], []).append(task)
    share = args.sample // max(1, len(by_language))
    drawn = []
    for language in sorted(by_language):
        pool = by_language[language]
        drawn += pool[:share]
        if len(pool) < share:
            print(f"{language}: solo {len(pool)} compiti scorabili, "
                  f"ne servivano {share}")
    rng.shuffle(drawn)
    tasks = drawn
    multi = sum(1 for t in tasks if len(t["gold"]) > 1)
    print(f"{len(tasks)} compiti ({multi} a piu' capacita') su "
          f"{len({t['graph'] for t in tasks})} grafi")
    if dropped:
        print(f"{dropped} lasciati fuori: il loro grafo non e' ancora "
              f"tradotto nella lingua della domanda")
    print()

    settings = get_settings()
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )
    node_cache: dict[str, dict] = {}
    line_cache: dict[str, list] = {}

    def nodes_of(graph_id: str, language: str) -> dict:
        """The graph's contracts, in the language the question was asked
        in: English from the originals, anything else from the translated
        set, which is the same capabilities with only their surface moved."""
        key = f"{language}|{graph_id}"
        if key not in node_cache:
            texts = (graphs[graph_id]["texts"] if language == "English"
                     else translated[language][graph_id])
            node_cache[key] = {
                name: embedder.embed_document(f"{name}\n{text}")
                for name, text in texts.items()
            }
        return node_cache[key]

    def place(line: str, nodes: dict) -> tuple[str, float]:
        if line not in line_cache:
            line_cache[line] = embedder.embed_query(line)
        scored = sorted(((cosine(line_cache[line], v), k)
                         for k, v in nodes.items()), reverse=True)
        margin = scored[0][0] - scored[1][0] if len(scored) > 1 else scored[0][0]
        return scored[0][1], margin

    # Two checkpoint layouts exist. SFT runs write flat numbered files next
    # to one adapter_config.json; GRPO runs write one DIRECTORY per
    # checkpoint, each already a complete adapter dir. Directories load as
    # they are; flat files are staged over adapters.safetensors as before.
    # Either way --model must be the model the adapters were trained ON —
    # for GRPO checkpoints that is the fused SFT, not the base.
    adapter_dir = Path(args.adapters)
    subdirs = sorted(d for d in adapter_dir.iterdir()
                     if d.is_dir() and (d / "adapters.safetensors").exists())
    if subdirs:
        candidates = subdirs[args.every - 1::args.every]
        staged = None
    else:
        final = adapter_dir / "adapters.safetensors"
        kept = adapter_dir / "final_adapters.safetensors"
        if not kept.exists():
            shutil.copy(final, kept)
        numbered = sorted(adapter_dir.glob("0*_adapters.safetensors"))
        candidates = numbered[args.every - 1::args.every] + [kept]
        staged = final
    print(f"modello base: {args.model}")

    sampler = make_sampler(temp=0.0)
    results = []
    # The untrained model, on the same tasks, first: a table of checkpoints
    # alone says which one is best and nothing about whether any of them
    # beat the model they started from.
    for ckpt in [None, *candidates]:
        if ckpt is None:
            load_from = None
        elif staged is not None:
            shutil.copy(ckpt, staged)
            load_from = adapter_dir
        else:
            load_from = ckpt
        model, tokenizer = load(
            args.model,
            adapter_path=None if load_from is None else str(load_from),
        )
        counts = {"exact": 0, "safe": 0, "abstain": 0, "harm": 0, "lingua": 0}
        split_right = 0
        for task in tasks:
            out = generate(model, tokenizer,
                           prompt=f"{task['language']}: {task['message']}\n=>\n",
                           max_tokens=96, sampler=sampler, verbose=False)
            out = out.strip().split("\n=>")[0].strip()
            lines = ([] if out.upper().startswith(SENTINEL)
                     else [x.strip() for x in out.splitlines() if x.strip()])
            # Answered in another language than it was asked in: a failure
            # of its own, before routing is looked at. It cannot route —
            # the contracts it would be compared against are in the
            # question's language — and counting it as a miss would hide
            # WHY it missed behind a number that also holds real routing
            # mistakes.
            wrong_language = bool(lines) and any(
                language_of(line, task["language"]) != task["language"]
                for line in lines
            )
            nodes = nodes_of(task["graph"], task["language"])
            executed = set()
            for line in lines:
                winner, margin = place(line, nodes)
                if margin >= args.margin:
                    executed.add(winner)
            verdict = "lingua" if wrong_language else grade(
                executed, set(task["gold"])
            )
            counts[verdict] += 1
            if len(task["gold"]) > 1 and len(lines) > 1:
                split_right += 1
        label = "SFT nudo (nessun adapter)" if ckpt is None else ckpt.name
        results.append((ckpt, counts, split_right, label))
        print(f"  {label:<32} exact {counts['exact']:>4}  "
              f"safe {counts['safe']:>3}  astiene {counts['abstain']:>3}  "
              f"SBAGLIA {counts['harm']:>3}  lingua {counts['lingua']:>3}  "
              f"spezza {split_right}/{multi}")

    # Wrong executions live inside the primary criterion, not in a
    # tie-break: a point of coverage bought with a wrong execution is not
    # a point, it is the failure the whole system is designed around. An
    # answer in the wrong language is subtracted for the same reason: it
    # is unusable where it lands, so counting it as merely absent would
    # let a checkpoint win by translating instead of by rewriting.
    winner, best, _, won_by = max(results, key=lambda r: (
        r[1]["exact"] + r[1]["safe"] - r[1]["harm"] - r[1]["lingua"],
        -r[1]["harm"]))
    print(f"\nvincitore: {won_by}: exact {best['exact']}, "
          f"safe {best['safe']}, sbagliate {best['harm']}, "
          f"lingua sbagliata {best['lingua']}")
    if winner is None:
        print("nessun checkpoint batte il modello di partenza")
    if staged is not None and winner is not None:
        shutil.copy(winner, staged)
        print(f"messo in {staged.name}")


if __name__ == "__main__":
    main()
