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
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SDG / "server"))

from dotenv import load_dotenv  # noqa: E402
from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from routing_reward import Router, date_words, is_echo, served_bars, time_said  # noqa: E402
from sdg.config import get_settings  # noqa: E402
from sdg.embeddings import Embedder  # noqa: E402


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
    # How much of each language's draw must name a day. One task in ten
    # does naturally, which would leave the `data` verdict scoring thirty
    # of three hundred. Not 1.0: a bench of nothing but dated questions
    # would stop measuring the routing the seat is mostly paid for.
    ap.add_argument("--date-share", type=float, default=0.40)
    ap.add_argument("--every", type=int, default=1,
                    help="judge one checkpoint in N, oldest first")
    # The bars a line executes by. "served" reads the workspaces (floor +
    # margin, per language), which is what production applies; a number
    # is the flat margin the bench used before 2026-08-26, with no floor,
    # kept only to reproduce an old table.
    ap.add_argument("--bars", default="served",
                    help='"served" or a flat confident margin such as 0.10')
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dump", default="",
                    help="write one JSON row per (checkpoint, task) here: "
                         "message, language, rewrite lines, verdict, echo — "
                         "so a verdict column can be taken apart afterwards "
                         "(which lingua failures are short, which exacts are "
                         "copies) without a second pass through the model")
    args = ap.parse_args()
    dump = open(args.dump, "w", encoding="utf-8") if args.dump else None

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
    # Which tasks name a day, decided ONCE with the engine's own reader and
    # carried on the task. Before the draw, because the draw stratifies on
    # it: one task in ten names a day, so a straight sample would give the
    # `data` verdict a voice on thirty tasks out of three hundred and eight
    # hours of GRPO would optimise almost only routing.
    words = date_words()
    senza_vocabolario = 0
    for task in tasks:
        if task["language"] not in words:
            senza_vocabolario += 1
            continue
        task["_said"] = time_said(task["message"], task["language"], words)
    if senza_vocabolario:
        # Not a defect of the bench: date words are stated per language and
        # a language with no file has none. Saying so is the difference
        # between "no dates were destroyed" and "nobody looked".
        print(f"{senza_vocabolario} compiti senza vocabolario date "
              f"({', '.join(sorted({t['language'] for t in tasks} - set(words)))}): "
              f"il verdetto 'data' non puo' scattare su di loro")

    rng = random.Random(args.seed)
    rng.shuffle(tasks)
    by_language: dict[str, list] = {}
    for task in tasks:
        by_language.setdefault(task["language"], []).append(task)
    share = args.sample // max(1, len(by_language))
    wanted_dates = round(share * args.date_share)
    drawn = []
    for language in sorted(by_language):
        pool = by_language[language]
        # Two piles per language, so the quota is met IN each language
        # rather than filled by whichever one happens to hold more dated
        # questions.
        named = [t for t in pool if t.get("_said")]
        plain = [t for t in pool if not t.get("_said")]
        take_named = min(wanted_dates, len(named))
        picked = named[:take_named] + plain[:share - take_named]
        drawn += picked
        if len(pool) < share:
            print(f"{language}: solo {len(pool)} compiti scorabili, "
                  f"ne servivano {share}")
        if take_named < wanted_dates:
            print(f"{language}: solo {take_named} compiti con una data, "
                  f"ne servivano {wanted_dates}")
    rng.shuffle(drawn)
    tasks = drawn
    multi = sum(1 for t in tasks if len(t["gold"]) > 1)
    con_data = sum(1 for t in tasks if t.get("_said"))
    print(f"{len(tasks)} compiti ({multi} a piu' capacita', {con_data} con "
          f"una data) su {len({t['graph'] for t in tasks})} grafi")
    if dropped:
        print(f"{dropped} lasciati fuori: il loro grafo non e' ancora "
              f"tradotto nella lingua della domanda")
    print()

    # The engine's settings read a `.env` relative to the working
    # directory, so this bench would resolve them or not depending on where
    # it was launched from. Named here instead: the same file the engine
    # itself runs on, and an already-exported value still wins.
    load_dotenv(SDG / "server" / ".env", override=False)
    settings = get_settings()
    embedder = Embedder(
        settings.embedder_url,
        prompts_path=settings.embedder_prompts_path,
        dense2_path=settings.embedder_dense2_path,
        dense3_path=settings.embedder_dense3_path,
    )
    bars = served_bars() if args.bars == "served" else float(args.bars)
    print(f"barre: {bars if isinstance(bars, float) else {k: v for k, v in bars.items() if k in ('English', 'Italian')}}")
    router = Router(embedder, graphs, translated, bars)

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
        counts = {"exact": 0, "safe": 0, "abstain": 0, "harm": 0,
                  "lingua": 0, "data": 0}
        # Multi-capability questions answered WHOLE. Counting split
        # attempts instead would pay a checkpoint for breaking a question
        # into two lines that both miss: the split is only worth something
        # when every capability the question asks for is reached.
        exact_multi = 0
        # Echoes are counted apart, and the exact matches BOUGHT with one
        # separately again: handing the question back satisfies language
        # and date at once and routes wherever the question routed, so a
        # bench blind to it scores doing nothing as doing the job.
        echoes = echo_exact = 0
        label = "senza adapter" if ckpt is None else ckpt.name
        for done, task in enumerate(tasks, 1):
            out = generate(model, tokenizer,
                           prompt=f"{task['language']}: {task['message']}\n=>\n",
                           max_tokens=96, sampler=sampler, verbose=False)
            verdict, lines = router.judge(out, task)
            counts[verdict] += 1
            # A line every fifty, because a run that speaks only at the end
            # has never spoken at all if it dies in the middle — and this
            # one is asked to walk thirty-four checkpoints.
            if done % 50 == 0:
                print(f"    {label}: {done}/{len(tasks)}  exact "
                      f"{counts['exact']}  lingua {counts['lingua']}",
                      flush=True)
            echo = is_echo(lines, task["message"])
            if echo:
                echoes += 1
                echo_exact += verdict == "exact"
            if len(task["gold"]) > 1 and verdict == "exact":
                exact_multi += 1
            if dump is not None:
                dump.write(json.dumps({
                    "checkpoint": label, "message": task["message"],
                    "language": task["language"], "graph": task["graph"],
                    "gold": task["gold"], "said": task.get("_said"),
                    "lines": lines, "verdict": verdict, "echo": echo,
                }, ensure_ascii=False) + "\n")
                dump.flush()
        results.append((ckpt, counts, exact_multi, label))
        print(f"  {label:<32} exact {counts['exact']:>4}  "
              f"safe {counts['safe']:>3}  astiene {counts['abstain']:>3}  "
              f"SBAGLIA {counts['harm']:>3}  lingua {counts['lingua']:>3}  "
              f"data {counts['data']:>3}  copia {echoes:>3} (di cui exact "
              f"{echo_exact:>3})  multi {exact_multi}/{multi}")

    # Wrong executions live inside the primary criterion, not in a
    # tie-break: a point of coverage bought with a wrong execution is not
    # a point, it is the failure the whole system is designed around. An
    # answer in the wrong language is subtracted for the same reason: it
    # is unusable where it lands, so counting it as merely absent would
    # let a checkpoint win by translating instead of by rewriting.
    # A multi-capability question answered whole counts twice: once as an
    # exact, once for the split it needed. Two thirds of this bench asks
    # for one capability, so without that second point a checkpoint can
    # climb by getting easy questions right and never learn to break a
    # compound one apart. The extra point cannot be bought by splitting
    # blindly, because a line that lands outside the goal is harm.
    winner, best, best_multi, won_by = max(results, key=lambda r: (
        r[1]["exact"] + r[2] + r[1]["safe"] - r[1]["harm"] - r[1]["lingua"],
        -r[1]["harm"]))
    print(f"\nvincitore: {won_by}: exact {best['exact']}, "
          f"multi {best_multi}/{multi}, "
          f"safe {best['safe']}, sbagliate {best['harm']}, "
          f"lingua sbagliata {best['lingua']}")
    if winner is None:
        print("nessun checkpoint batte il modello di partenza")
    if staged is not None and winner is not None:
        shutil.copy(winner, staged)
        print(f"messo in {staged.name}")


if __name__ == "__main__":
    main()
