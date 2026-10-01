"""SemanticRepair candidates side by side (PLAN-SFT-v23.md's acceptance), each served by its own llama-server and asked the way the seat asks.

Three measures, the same items for every candidate, and per item the wins and losses between the first two:

- split: the round's held-back test rows; exact match of the whole completion, the sentinel only where it belongs,
  the number of lines;
- env: the reward environment of semantic-repair-270m (graphs from another corpus, five languages), drawn and graded
  as train/score_on_env.py draws and grades it, with the bars the live deployment serves;
- chat: the real held-out questions through the live Chat's routing path: the contest among the capabilities a chat
  without sources is answered from, the catalogue's evidence on an undecided winner, the repair when the route is
  undecided or calls several capabilities, the evidence again on each line, admission only when every line is
  confident. The database is opened read-only, so a roster differing from the served one fails instead of rewriting
  the live node vectors.

- probes: train/probes_v22.jsonl; a request probe passes when the completion is not the sentinel, every line's top
  winner on its language's roster is the expected capability and every `keep` string is in it; a negative probe
  passes on the sentinel alone.

    cd <sdg>/server && uv run --frozen python ~/progetti/semantic-repair-270m/train/accept_v22.py \
        --phase split|env|chat|probes --model v19=http://127.0.0.1:9651 --model v22=http://127.0.0.1:9652 --out <dir>
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import httpx

REPAIR = Path(__file__).resolve().parents[1]
SDG_MAIN = Path.home() / "progetti/semantic-deterministic-graph"
SENTINEL = "NO_REQUEST"
PROBES = [
    ("dov'è sassari?", ["locate-place"]),
    ("dov'è sassari? mostramelo nella mappa e dammi le ultime notizie in italia", ["locate-place", "web-search"]),
    ("Trova il comune di Sassari e mostrane la posizione sulla mappa", ["locate-place"]),
    ("quanti prestiti fanno le biblioteche di Roma?", ["opendata-statistics"]),
    ("quante persone si rivolgono agli sportelli sociali del comune di Bologna?", ["opendata-statistics"]),
]


def completion(client: httpx.Client, prompt: str) -> str:
    """The seat's tuned call: the sampling of models/repair/model.yaml and the stop the client sends."""
    response = client.post("/v1/completions", json={
        "model": "semantic-repair-270m", "prompt": prompt, "stop": ["\n=>"],
        "temperature": 0.0, "repeat_penalty": 1.0, "max_tokens": 96,
    })
    response.raise_for_status()
    return response.json()["choices"][0]["text"]


def paired(first: list[float], second: list[float]) -> dict:
    """Items where the second candidate scores above or below the first, with the exact two-sided sign test."""
    wins = sum(b > a for a, b in zip(first, second))
    losses = sum(b < a for a, b in zip(first, second))
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n if n else 1.0
    return {"wins": wins, "losses": losses, "ties": len(first) - n, "p_two_sided": min(1.0, 2 * tail)}


def split(models: dict[str, str], path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    report, scores, dump = {}, {}, []
    for name, url in models.items():
        client = httpx.Client(base_url=url, timeout=None)
        exact = sentinel_cases = sentinel_right = lines_right = 0
        scores[name] = []
        for index, row in enumerate(rows):
            want = row["completion"].strip()
            got = completion(client, row["prompt"]).split("\n=>")[0].strip()
            exact += got == want
            if want == SENTINEL or got == SENTINEL:
                sentinel_cases += 1
                sentinel_right += (got == SENTINEL) == (want == SENTINEL)
            lines_right += len(got.splitlines()) == len(want.splitlines())
            scores[name].append(float(got == want))
            if len(dump) <= index:
                dump.append({"prompt": row["prompt"], "want": want})
            dump[index][name] = got
        report[name] = {"n": len(rows), "exact": exact, "sentinel_right": sentinel_right,
                        "sentinel_cases": sentinel_cases, "lines_right": lines_right}
    return {"measures": report, "scores": scores, "dump": dump}


def served_bars() -> dict:
    """The live deployment's bars per language, read from its workspaces as the engine reads them."""
    import re

    from routing_reward import WORKSPACE_OF
    out = {}
    for language, code in WORKSPACE_OF.items():
        text = (load().workspace_dir / code / "workspace.md").read_text(encoding="utf-8")
        out[language] = {key: float(re.search(rf"^{key}:\s*([0-9.]+)", text, flags=re.M).group(1))
                         for key in ("confident_margin", "confident_floor")}
    return out


def env_tasks(sample: int, seed: int, date_share: float) -> list[dict]:
    """The draw of train/score_on_env.py, line for line: even across languages, a share naming a day."""
    from routing_reward import date_words, time_said
    translated = json.loads((REPAIR / "data/reward_graphs_multi.json").read_text(encoding="utf-8"))
    tasks = [json.loads(line) for line in
             (REPAIR / "data/reward_tasks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    tasks = [task for task in tasks
             if task["language"] == "English" or task["graph"] in translated.get(task["language"], {})]
    words = date_words()
    for task in tasks:
        if task["language"] in words:
            task["_said"] = time_said(task["message"], task["language"], words)
    rng = random.Random(seed)
    rng.shuffle(tasks)
    by_language: dict[str, list] = {}
    for task in tasks:
        by_language.setdefault(task["language"], []).append(task)
    share = sample // max(1, len(by_language))
    wanted_dates = round(share * date_share)
    drawn = []
    for language in sorted(by_language):
        pool = by_language[language]
        named = [t for t in pool if t.get("_said")]
        plain = [t for t in pool if not t.get("_said")]
        take_named = min(wanted_dates, len(named))
        drawn += named[:take_named] + plain[:share - take_named]
    rng.shuffle(drawn)
    return drawn


ENV_RANK = {"harm": 0, "lingua": 0, "data": 0, "abstain": 1, "safe": 2, "exact": 3}


def env(models: dict[str, str], sample: int, embedder) -> dict:
    from routing_reward import Router, is_echo
    graphs = json.loads((REPAIR / "data/reward_graphs.json").read_text(encoding="utf-8"))
    translated = json.loads((REPAIR / "data/reward_graphs_multi.json").read_text(encoding="utf-8"))
    bars = served_bars()
    router = Router(embedder, graphs, translated, bars)
    tasks = env_tasks(sample, 42, 0.40)
    report, scores, dump = {}, {}, []
    for name, url in models.items():
        client = httpx.Client(base_url=url, timeout=None)
        counts = {verdict: 0 for verdict in ENV_RANK}
        multi = echoes = 0
        scores[name] = []
        for index, task in enumerate(tasks):
            out = completion(client, f"{task['language']}: {task['message']}\n=>\n")
            verdict, lines = router.judge(out, task)
            counts[verdict] += 1
            multi += len(task["gold"]) > 1 and verdict == "exact"
            echoes += is_echo(lines, task["message"])
            scores[name].append(ENV_RANK[verdict])
            if len(dump) <= index:
                dump.append({"message": task["message"], "language": task["language"], "gold": task["gold"]})
            dump[index][name] = {"lines": lines, "verdict": verdict}
        report[name] = {**counts, "multi_exact": multi, "echo": echoes, "n": len(tasks),
                        "score": counts["exact"] + multi + counts["safe"] - counts["harm"] - counts["lingua"]}
    return {"bars": bars, "measures": report, "scores": scores, "dump": dump}


CHAT_RANK = {"harm": 0, "abstain": 1, "safe": 2, "exact": 3}
DEFECTS = {"number_lost", "number_added", "date_lost", "name_lost", "name_added", "repeated_line",
           "wrong_language", "template_leak"}
EXERCISE = (REPAIR / "train/exercise_v23.txt").read_text(encoding="utf-8").strip()


def final(models: dict[str, str]) -> dict:
    """The curated pairs reserved for the final bench: whole-completion equality, reported only."""
    rows = [json.loads(line) for line in (REPAIR / "train/data_v23/final.jsonl").read_text(encoding="utf-8").splitlines()]
    report, scores, dump = {}, {}, [dict(row) for row in rows]
    for name, url in models.items():
        client = httpx.Client(base_url=url, timeout=None)
        got = [completion(client, row["prompt"]).split("\n=>")[0].strip() for row in rows]
        scores[name] = [float(g == row["completion"].strip()) for g, row in zip(got, rows)]
        report[name] = {"n": len(rows), "exact": int(sum(scores[name]))}
        for item, g in zip(dump, got):
            item[name] = g
    return {"measures": report, "scores": scores, "dump": dump}


def chat(models: dict[str, str], settings, embedder, extra: list[tuple[str, list[str]]]) -> dict:
    import copy

    from sdg import store
    from sdg.capability_runs import routable_nodes
    from sdg.language import language_of
    from sdg.plugins.opendata import evidence
    from sdg.plugins.opendata.config import config_path, load_config_file
    from sdg.plugins.opendata.document_policy import load_document_policy
    from sdg.plugins import enabled_roots, load_plugins
    from sdg.registry import Bars, bars, language_dir, load_workspace
    from sdg.repair import RepairModel, repair_style
    from sdg.repair_flow import repair_and_route
    from sdg.router import route

    sys.path.insert(1, str(REPAIR / "train"))
    from audit_v23 import flags_of
    from routing_reward import date_words
    words = date_words()

    registry = load_plugins(settings.plugins_dir)
    graph = load_workspace(language_dir(settings.workspace_dir, "it"), settings.http_credentials,
                           plugins=enabled_roots(registry, "it"),
                           installed=[plugin.manifest.id for plugin in registry.installed])
    graph_bars = bars(graph, Bars(settings.confident_margin, settings.uncertain_margin, settings.confident_floor))
    allowed = routable_nodes(graph, {"document": []})
    stores = load_document_policy(settings.plugins_dir / "opendata").stores("it")
    bar = load_config_file(config_path(settings.plugins_dir)).discovery.evidence_cosine
    nodes = {node.id: node for node in graph.nodes}
    held: dict[str, float] = {}

    def settle(result) -> None:
        """The catalogue's evidence as cascade._decide_by_evidence applies it without sources."""
        if result.state == "confident":
            return
        winner = nodes.get(result.winner_id)
        if winner is None or winner.id not in allowed or winner.evidence != "catalogue":
            return
        if result.query not in held:
            held[result.query] = evidence.nearest(settings.database_url, embedder.embed_query(result.query), stores)
        if held[result.query] >= bar:
            result.winner_id, result.state, result.decided_by, result.path = winner.id, "confident", "evidence", [winner.id]

    def grade(routes, label) -> tuple[str, list[str]]:
        admitted = bool(routes) and all(r.state == "confident" and r.winner_id in allowed for r in routes)
        executed = {r.winner_id for r in routes} if admitted else set()
        if not label:
            return ("abstain" if not executed else "harm"), sorted(executed)
        if not executed:
            return "abstain", []
        if executed == set(label):
            return "exact", sorted(executed)
        return ("safe" if executed <= set(label) else "harm"), sorted(executed)

    questions = [json.loads(line) for line in
                 (SDG_MAIN / "bench/dev/real-heldout.jsonl").read_text(encoding="utf-8").splitlines() if line]
    items = [(row["question"], row["label"], "real") for row in questions] + [(q, l, "probe") for q, l in extra]
    spec = settings.models["repair"]
    seats = {name: RepairModel(url, settings.model_name("repair"),
                               style=repair_style(spec.sampling, settings.repair_prompt_style),
                               sampling=spec.sampling, normalization=spec.normalization)
             for name, url in models.items()}
    report = {name: {kind: {v: 0 for v in CHAT_RANK} for kind in ("real", "probe")} for name in models}
    scores = {name: [] for name in models}
    dump = []
    fired = 0
    with store.connect(settings.database_url, "it") as conn:
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        conn.commit()
        for question, label, kind in items:
            original = route(conn, embedder, graph, question, settings.embedder_space, graph_bars, allowed)
            settle(original)
            entry = {"question": question, "label": label, "kind": kind, "original": {
                "winner": original.winner_id, "state": original.state, "called": original.called,
                "top": round(original.scores[original.winner_id], 4), "margin": round(original.margin, 4)}}
            repairs = original.state != "confident" or len(original.called) > 1
            fired += repairs and kind == "real"
            for name, seat in seats.items():
                if repairs:
                    repaired = repair_and_route(
                        conn, embedder, seat, graph, copy.deepcopy(original), settings.embedder_space,
                        graph.language, language_of(question, graph.user_language or graph.language),
                        settings.repair_candidates, graph_bars, settings.repair_max_attempts, allowed,
                        prefer_requests=len(original.called) > 1,
                    )
                    for result in repaired.routes:
                        settle(result)
                    routes = repaired.routes
                else:
                    routes = [original]
                verdict, executed = grade(routes, label)
                report[name][kind][verdict] += 1
                said = [r.query for r in routes] if repairs else []
                faithful = verdict == "exact" and not (set(flags_of(question, "Italian", said, words)) & DEFECTS)
                report[name][kind]["faithful_exact"] = report[name][kind].get("faithful_exact", 0) + faithful
                if kind == "real":
                    scores[name].append(float(faithful))
                entry[name] = {"verdict": verdict, "executed": executed, "repaired": repairs, "lines": [
                    {"line": r.query, "winner": r.winner_id, "state": r.state, "margin": round(r.margin, 4)}
                    for r in routes] if repairs else []}
            dump.append(entry)
    reachable = sum(1 for row in questions if row["label"] and set(row["label"]) <= allowed)
    return {"questions": len(questions), "repair_fired": fired, "labels_reachable_without_sources": reachable,
            "measures": report, "scores": scores, "dump": dump}


def load():
    from sdg.config import get_settings
    return get_settings()


def probes(models: dict[str, str], settings, embedder) -> dict:
    """Each probe asked of each candidate; lines routed on its language's roster, node vectors embedded here."""
    from sdg.capability_runs import routable_nodes
    from sdg.graph import bars
    from sdg.plugins import enabled_roots, load_plugins
    from sdg.registry import language_dir, load_workspace
    from sdg.router import route_graph

    registry = load_plugins(settings.plugins_dir)
    rosters = {}
    for code, language in (("it", "Italian"), ("en", "English")):
        graph = load_workspace(language_dir(settings.workspace_dir, code), settings.http_credentials,
                               plugins=enabled_roots(registry, code),
                               installed=[plugin.manifest.id for plugin in registry.installed])
        vectors = {node.id: embedder.embed_document(f"{node.title}\n{node.description}") for node in graph.nodes}
        rosters[language] = (graph, vectors, bars(graph, settings.bars()), routable_nodes(graph, {"document": []}))
    items = [{**json.loads(line), "set": name} for name in ("probes_v22", "probes_v23")
             for line in (REPAIR / f"train/{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    items.append({"set": "exercise", "family": "exercise", "language": "Italian", "question": EXERCISE,
                  "expect": "UNSUPPORTED", "keep": []})
    report, scores, dump = {}, {}, [dict(item) for item in items]
    for name, url in models.items():
        client = httpx.Client(base_url=url, timeout=None)
        report[name] = {}
        scores[name] = []
        for index, item in enumerate(items):
            got = completion(client, f"{item['language']}: {item['question']}\n=>\n").split("\n=>")[0].strip()
            lines = [line.strip() for line in got.splitlines() if line.strip()]
            graph, vectors, graph_bars, allowed = rosters[item["language"]]
            routed = [route_graph(embedder.embed_query(line), graph, vectors, graph_bars, allowed)
                      for line in lines] if got != SENTINEL else []
            winners = [result.winner_id for result in routed]
            kept = all(keep.casefold() in got.casefold() for keep in item["keep"])
            expect = item["expect"]
            if expect == SENTINEL:
                passed = got == SENTINEL
            elif expect == "UNSUPPORTED":
                passed = (got != SENTINEL and kept and len({line.casefold() for line in lines}) == len(lines)
                          and not any(result.state == "confident" for result in routed))
            elif isinstance(expect, list):
                passed = bool(winners) and set(winners) == set(expect) and kept
            else:
                passed = bool(winners) and all(winner == expect for winner in winners) and kept
            kind = "negative" if expect == SENTINEL else "request"
            report[name][f"{item['set']} {kind}"] = report[name].get(f"{item['set']} {kind}", 0) + passed
            report[name][f"{item['set']} {kind} confident"] = report[name].get(
                f"{item['set']} {kind} confident", 0) + (passed and kind == "request"
                                                         and all(result.state == "confident" for result in routed))
            scores[name].append(float(passed))
            dump[index][name] = {"completion": got, "winners": winners, "passed": passed}
        report[name]["by_family"] = {f"{s_} {family}": sum(d[name]["passed"] for d in dump
                                                           if d["family"] == family and d["set"] == s_)
                                     for s_, family in sorted({(d["set"], d["family"]) for d in dump})}
    return {"measures": report, "scores": scores, "dump": dump}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("split", "env", "chat", "probes", "final"), required=True)
    parser.add_argument("--model", action="append", required=True, help="name=url, the baseline first")
    parser.add_argument("--split", type=Path, default=REPAIR / "train/data_v23/test.jsonl")
    parser.add_argument("--sample", type=int, default=900)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = dict(item.split("=", 1) for item in args.model)
    settings = load()
    if args.phase == "split":
        result = split(models, args.split)
    else:
        from sdg.embeddings import Embedder
        embedder = Embedder(settings.embedder_url, prompts_path=settings.embedder_prompts_path,
                            dense2_path=settings.embedder_dense2_path, dense3_path=settings.embedder_dense3_path)
        if args.phase == "probes":
            result = probes(models, settings, embedder)
        elif args.phase == "final":
            result = final(models)
        elif args.phase == "env":
            sys.path.insert(1, str(REPAIR / "train"))
            result = env(models, args.sample, embedder)
        else:
            result = chat(models, settings, embedder, PROBES)
    names = list(models)
    if len(names) > 1:
        result["paired"] = paired(result["scores"][names[0]], result["scores"][names[1]])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.phase}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("scores", "dump")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
