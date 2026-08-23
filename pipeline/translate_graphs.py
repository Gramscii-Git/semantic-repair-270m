"""The reward environment, in the language each question was asked in.

    python pipeline/translate_graphs.py --workers 4

A reward task hands the model a question and a graph, and scores the
rewrite by whether it routes to the right capability. Every description in
`reward_graphs.json` is English, so an Italian question was being scored
against English contracts: what that measures is whether the embedder
crosses languages, and the rewrite's own quality arrives inseparable from
it. Two effects, one number.

Translating the existing graphs rather than writing new ones keeps the
capability semantics identical and moves only the surface language, which
is the whole point: with the contracts in the question's language, a lower
score is the rewrite's fault and nothing else's.

Graphs are done in the order of how many tasks use them, so stopping the
run early leaves the most valuable ones done rather than an arbitrary
prefix. Every graph already in the output file is skipped, so the run
resumes by re-reading its own result.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx

from sampling import body

ROOT = Path(__file__).resolve().parents[1]
PROMPT = (ROOT / "prompts" / "translate_graph.md").read_text(encoding="utf-8")
# The one reasoning model. Alone on the machine by design.
URL = "http://127.0.0.1:8021/v1/chat/completions"


def render(texts: dict[str, str]) -> str:
    return "\n".join(f"{key}: {text}" for key, text in texts.items())


def parse(reply: str, keys: list[str]) -> dict[str, str] | None:
    """The reply read back, or nothing.

    A translation missing a capability, or inventing one, is not a
    translation of this graph: it would leave a contract in English inside
    an otherwise translated set, and the routing that follows would be
    scored against a mixture nobody chose. Partial results are refused
    rather than repaired."""
    out: dict[str, str] = {}
    for line in reply.splitlines():
        key, sep, text = line.partition(":")
        key, text = key.strip(), text.strip()
        if sep and key in keys and text:
            out.setdefault(key, text)
    return out if len(out) == len(keys) else None


def translate(client: httpx.Client, texts: dict[str, str], language: str,
              seed: int) -> dict[str, str] | None:
    prompt = PROMPT.format(
        source_language="English",
        output_language=language,
        lines=render(texts),
    )
    # Room for the sentences themselves and nothing else: the longest graph
    # here carries 2043 characters of description.
    budget = 200 + 2 * len(prompt) // 3
    reply = client.post(URL, json=body(prompt, seed, budget), timeout=None)
    reply.raise_for_status()
    said = reply.json()["choices"][0]["message"]["content"].strip()
    return parse(said, list(texts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/reward_tasks.jsonl")
    ap.add_argument("--graphs", default="data/reward_graphs.json")
    ap.add_argument("--out", default="data/reward_graphs_multi.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many graphs; 0 means all of them")
    args = ap.parse_args()

    graphs = json.loads((ROOT / args.graphs).read_text(encoding="utf-8"))
    tasks = [json.loads(line) for line
             in (ROOT / args.tasks).read_text(encoding="utf-8").splitlines()]

    # Which graph, in which language, and how many tasks are waiting on it.
    demand = Counter((t["language"], t["graph"]) for t in tasks
                     if t["language"] != "English")
    out_path = ROOT / args.out
    done: dict[str, dict[str, dict[str, str]]] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists() else {}
    )

    todo = [(lang, key) for (lang, key), _ in demand.most_common()
            if key in graphs and key not in done.get(lang, {})]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(demand)} graph-language pairs asked for, "
          f"{sum(len(v) for v in done.values())} already done, "
          f"{len(todo)} to translate")

    lock = Lock()
    counts = Counter()
    client = httpx.Client()

    def one(job: tuple[int, tuple[str, str]]) -> None:
        index, (lang, key) = job
        try:
            texts = translate(client, graphs[key]["texts"], lang, seed=index)
        except Exception as err:  # a graph that fails is left for the next run
            with lock:
                counts["failed"] += 1
                print(f"  {lang} {key[:40]}: {err}")
            return
        with lock:
            if texts is None:
                counts["refused"] += 1
            else:
                done.setdefault(lang, {})[key] = texts
                counts["done"] += 1
            n = counts["done"] + counts["refused"] + counts["failed"]
            if n % 100 == 0:
                out_path.write_text(
                    json.dumps(done, ensure_ascii=False), encoding="utf-8")
                print(f"  {n}/{len(todo)}  done {counts['done']}  "
                      f"refused {counts['refused']}  failed {counts['failed']}",
                      flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, enumerate(todo)))

    out_path.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    per_lang = {lang: len(v) for lang, v in sorted(done.items())}
    print(f"\ntranslated {counts['done']}, refused {counts['refused']}, "
          f"failed {counts['failed']}")
    print(f"graphs per language now: {per_lang}")
    print(f"written to {out_path}")


if __name__ == "__main__":
    main()
