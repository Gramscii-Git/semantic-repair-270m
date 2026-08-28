"""GRPO rows that ask for more than one capability, with the gold proved.

    python pipeline/gap_graphs.py --target 3000 [--workers 4]

The gate of phase G now counts compound questions answered whole, and
nothing in the GRPO corpus teaches them: of 14,283 rows, 9,543 name one
capability and 2,940 name more. The two gap generators cannot fill that
cell, because a reward row needs a graph and a gold list and they write
neither.

So this one goes the other way round. It picks a graph and a subset of its
capabilities FIRST, so the gold is known by construction, and only then
asks the 27B to write a message that requests exactly those.

Then it checks, and the check is the whole point. A declared gold the
rewrite cannot reach is the worst row this corpus can carry: the reward
pays -1.0 per capability executed outside the gold, so a model that writes
the RIGHT line for a capability sitting outside the declared gold is paid
to stop writing it. Every row here is routed through the served embedder
with the served bars, and kept only when the request lines execute exactly
the capabilities declared. What the check proves is reachability: if these
clean, purpose-written lines cannot reach the gold, no rewrite will.

Two files come out. `data/raw_graphs.jsonl` carries message and requests
and is SFT material the mix picks up on its own. `data/grpo_train_graphs
.jsonl` carries the reward rows, and its name keeps it out of the SFT mix.

Written as they arrive: a stopped run keeps what it had, and running it
again appends.
"""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx

from generate import parse
from languages import LANGUAGES
from sampling import SETS, body

ROOT = Path(__file__).resolve().parents[1]
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
URL = "http://127.0.0.1:8021/v1/chat/completions"

sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(SDG / "server"))

# How many capabilities one message asks for. Three is the shape that broke
# live; four is the one nothing has seen; two is here so the model does not
# learn that "several" always means three.
COUNTS = {2: 0.25, 3: 0.45, 4: 0.30}
BATCH = 8
# Eight messages of up to four request lines each, measured against the 27B
# with thinking off.
MAX_TOKENS = 2600


def graph_pool(language: str, graphs: dict, translated: dict) -> dict:
    """The graphs a message in this language may be written against.

    English draws from the whole environment. Every other language draws
    ONLY from the translated set, because the reward falls back to the
    English contracts for a graph it cannot find and then scores a foreign
    rewrite in the wrong space: measured on fifty non-English tasks, that
    fallback pays +0.330 for answering in English against +0.180 for
    answering in the question's language. A row scored there teaches the
    seat to translate.
    """
    if language == "English":
        return {key: value["texts"] for key, value in graphs.items()}
    return translated.get(language, {})


def held_out() -> set[str]:
    """Every message the checkpoint benches judge on, so no row can be
    generated onto a bench that will later grade it.

    Two shapes live in these files: the dev sets carry `message`, the
    holdout carries the trained surface `{Language}: {message}\\n=>\\n` and
    the message has to be cut back out of it."""
    out: set[str] = set()
    for name in ("dev_tasks_v13.jsonl", "dev_tasks_v12.jsonl",
                 "dev_tasks.jsonl", "grpo_holdout.jsonl"):
        path = ROOT / "data" / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "message" in row:
                out.add(row["message"].strip().lower())
                continue
            surface = row["messages"][1]["content"]
            _, _, message = surface.partition(": ")
            out.add(message.split("\n=>")[0].strip().lower())
    return out


def capabilities_block(names: list[str], texts: dict) -> str:
    return "\n".join(f"- {name}: {texts[name]}" for name in names)


def reachable(names, key, language, texts, router, bars, executes) -> bool:
    """Whether these capabilities can be reached at all, before the 27B is
    asked to write anything about them.

    A capability that does not route to itself when its OWN description is
    the query is reachable by nothing a person could write, and a graph
    admitted by `build_reward_env` can still fail here: that screen used
    the margin alone, and the served rule puts the floor first. Without
    this, an unreachable subset costs a full generation batch and then
    loses every row at the gate.
    """
    these = bars.get(language, bars["English"])
    nodes = router.nodes_of(key, language)
    for name in names:
        winner, top, lead = router.place(texts[name], nodes)
        if winner != name or not executes(top, lead,
                                          these["confident_margin"],
                                          these["confident_floor"]):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=3000)
    ap.add_argument("--out", default="data/raw_graphs.jsonl")
    ap.add_argument("--out-grpo", default="data/grpo_train_graphs.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    # Which server writes the messages. The gate is the same whoever wrote
    # them, so pointing this at a smaller model and comparing kept rows per
    # batch answers "is the big one worth it" with a number instead of an
    # opinion. Same --seed and --target draw the same plan, so two runs are
    # comparable job by job.
    ap.add_argument("--url", default=URL)
    ap.add_argument("--generator", default="qwen3.8-27b",
                    help="what to record as the writer of these rows")
    # The card belongs to the model, never to the job: a set is chosen by
    # name here so pointing --url elsewhere without moving this is a visible
    # mistake rather than a silent one.
    ap.add_argument("--sampling", default="qwen-instruct",
                    choices=sorted(SETS))
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(SDG / "server" / ".env", override=False)
    from routing_reward import (Router, date_words, executes, flattened,
                                served_bars, time_said)
    from sdg.config import get_settings
    from sdg.embeddings import Embedder

    settings = get_settings()
    embedder = Embedder(settings.embedder_url,
                        prompts_path=settings.embedder_prompts_path,
                        dense2_path=settings.embedder_dense2_path,
                        dense3_path=settings.embedder_dense3_path)
    if not embedder.available():
        raise SystemExit("l'embedder non risponde: accendilo con "
                         f"{SDG}/server/run.sh")

    graphs = json.loads((ROOT / "data" / "reward_graphs.json")
                        .read_text(encoding="utf-8"))
    translated = json.loads((ROOT / "data" / "reward_graphs_multi.json")
                            .read_text(encoding="utf-8"))
    bars = served_bars()
    router = Router(embedder, graphs, translated, bars)
    words = date_words()
    benched = held_out()
    print(f"{len(graphs)} grafi, {len(benched)} domande del banco tenute fuori")

    random.seed(args.seed)
    prompt_path = ROOT / "prompts" / "graph_request.md"

    # One plan drawn up front and shuffled, so a run stopped early is still
    # balanced across languages and counts rather than deep in one cell.
    # Graphs are drawn WITH replacement on purpose: the non-English pools
    # are small (Italian 432, Spanish 238, French 137, German 135) and the
    # same graph with a different subset is a different routing question.
    plan: list[tuple[str, int, str, tuple[str, ...]]] = []
    per_language = args.target / len(LANGUAGES)
    for code, language in LANGUAGES.items():
        pool = graph_pool(language, graphs, translated)
        for count, share in COUNTS.items():
            usable = [key for key, texts in pool.items() if len(texts) > count]
            if not usable:
                print(f"  {language} x{count}: nessun grafo abbastanza "
                      f"grande, cella saltata")
                continue
            for _ in range(max(1, round(per_language * share / BATCH))):
                key = random.choice(usable)
                names = sorted(random.sample(sorted(pool[key]), count))
                plan.append((code, count, key, tuple(names)))
    random.shuffle(plan)

    lock = Lock()
    written = kept = seen_batches = 0
    # `ridotte` is not a drop: it counts kept rows whose gold came out
    # smaller than the batch asked for, which is how honest this file is.
    dropped = {"irraggiungibile": 0, "formato": 0, "instrada": 0,
               "banco": 0, "doppia": 0, "ridotte": 0,
               "data_persa": 0}
    seen: set[str] = set()
    started = time.perf_counter()
    client = httpx.Client()
    sink = (ROOT / args.out).open("a", encoding="utf-8")
    sink_grpo = (ROOT / args.out_grpo).open("a", encoding="utf-8")

    def one(job) -> None:
        nonlocal written, kept, seen_batches
        index, (code, count, key, names) = job
        if kept >= args.target:
            return
        language = LANGUAGES[code]
        texts = graph_pool(language, graphs, translated)[key]
        if not reachable(names, key, language, texts, router, bars, executes):
            with lock:
                dropped["irraggiungibile"] += BATCH
            return
        # Read per batch, never once at startup: a run this long outlives
        # the prompt that started it, and a correction that needs a restart
        # to take effect is a correction nobody made.
        prompt = prompt_path.read_text(encoding="utf-8").format(
            batch_size=BATCH,
            output_language=language,
            count=count,
            capabilities=capabilities_block(list(names), texts),
            forbidden=", ".join(sorted(set(texts) - set(names))) or "none",
        )
        try:
            reply = client.post(args.url, json=body(prompt, index, MAX_TOKENS, args.sampling),
                                timeout=None)
            reply.raise_for_status()
            said = reply.json()["choices"][0]["message"]["content"] or ""
        except Exception as err:
            with lock:
                print(f"  batch {index} {code}/{count}: {err}", flush=True)
            return

        rows = [r for r in parse(said) if len(r["requests"]) == count]
        intended = sorted(names)
        for row in rows:
            message = row["message"].strip()
            flat = message.lower()
            with lock:
                if flat in benched:
                    dropped["banco"] += 1
                    continue
                if flat in seen:
                    dropped["doppia"] += 1
                    continue
                seen.add(flat)
            task = {"graph": key, "language": language,
                    "message": message, "gold": intended}
            # The gate. The gold is not what the batch asked for, it is what
            # the served router on the served bars PROVES it reaches. A
            # capability the lines cannot reach is dropped from the gold
            # rather than dropping the whole row: an unreachable gold makes
            # the reward pay -1.0 to a model that writes the right line.
            # What is never allowed is a line landing OUTSIDE the intended
            # set, because then the message asks for something the gold
            # denies. Two capabilities is the floor: this file exists to
            # teach compound questions.
            try:
                executed = router.executed(row["requests"], task)
            except KeyError:
                executed = set()
            if not executed <= set(intended) or len(executed) < 2:
                with lock:
                    dropped["instrada"] += 1
                continue
            gold = sorted(executed)
            if len(gold) < len(intended):
                with lock:
                    dropped["ridotte"] += 1
            # The date is stamped only when a request line actually carries
            # it. Stamping it because the MESSAGE names a day, while the
            # target lines drop it, writes a row that contradicts itself:
            # the reward reads `said`, finds no line carrying it, and
            # returns the `data` failure to a model that reproduced our
            # target exactly. Teaching a target and punishing it in the
            # same row is worse than teaching nothing about dates here.
            said_when = time_said(message, language, words)
            if said_when and not any(flattened(said_when) in flattened(line)
                                     for line in row["requests"]):
                said_when = ""
                with lock:
                    dropped["data_persa"] += 1
            spec = {"graph": key, "gold": gold, "language": language}
            if said_when:
                spec["said"] = said_when
            with lock:
                sink.write(json.dumps(
                    row | {"lang": code, "family": f"graph{len(gold)}",
                           "graph": key, "gold": gold,
                           "generator": args.generator, "index": index},
                    ensure_ascii=False) + "\n")
                sink_grpo.write(json.dumps({"messages": [
                    {"role": "system", "content": ""},
                    {"role": "user", "content": f"{language}: {message}\n=>\n"},
                    {"role": "assistant",
                     "content": json.dumps(spec, ensure_ascii=False)},
                ]}, ensure_ascii=False) + "\n")
                kept += 1
        with lock:
            written += len(rows)
            dropped["formato"] += BATCH - len(rows)
            sink.flush()
            sink_grpo.flush()
            seen_batches += 1
            if seen_batches % 10 == 0:
                rate = kept / max(1e-9, time.perf_counter() - started) * 60
                print(f"  batch {seen_batches}/{len(plan)}  tenute {kept}"
                      f"  {rate:.0f}/min  scartate {dropped}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, enumerate(plan)))
    sink.close()
    sink_grpo.close()

    print(f"\n{kept} righe tenute su {written} generate")
    for reason, n in dropped.items():
        print(f"  scartate per {reason}: {n}")


if __name__ == "__main__":
    main()
