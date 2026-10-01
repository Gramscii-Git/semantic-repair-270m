"""Phase 4 of PLAN-GRPO-v22.md: train, selection and acceptance sets that share nothing.

    cd <sdg>/server && EMBEDDER_URL=http://127.0.0.1:9211/v1 uv run --frozen python \
        ~/progetti/semantic-repair-270m-v23/train/build_grpo_v22.py

- The reward environment's tasks (`data/grpo_train_v2.jsonl`, `data/grpo_holdout.jsonl`) are split by
  DOMAIN, the graph's first field, 75 / 10 / 15 into train, selection and acceptance: graph ids are
  nearly one per task, so splitting by graph would split by row, while a domain holds the paraphrases
  of one service. Acceptance draws 900 of its tasks.
- SDG-roster tasks for train: the v23 gap rows (gold per line, their lines as target) and the v22 rows
  (gold from the generator's capabilities, empty for acknowledgements).
- The dev questions (`bench/dev/it-live`, Italian and English) are split by cell between selection and
  acceptance.
- A train task whose message shares most trigrams (0.6) or nearly its embedding (cosine 0.92) with any
  selection or acceptance item, a real held-out question, a probe or the SFT test split is removed
  from train, and the count is reported.

Writes `train/data_grpo_v22/{train,select_env,select_dev,accept_env,accept_dev}.jsonl` (train in the
trainer's messages shape, the rest as tasks) and `split_report.json`.
"""
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))

from route_v22 import trigrams  # noqa: E402

PROJECT = HERE.parent
SDG = Path.home() / "progetti/semantic-deterministic-graph"
OUT = HERE / "data_grpo_v22"
LANGUAGE = {"it": "Italian", "en": "English"}
PROMPT = re.compile(r"^(?P<language>[A-Z][a-z]+): (?P<message>.*)\n=>\n$", re.S)
NEAR, COSINE = 0.6, 0.92


def bucket(key: str, n: int) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % n


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def env_tasks() -> dict[str, list[dict]]:
    """Only tasks whose graph exists in the question's language, as the reward environment requires."""
    translated = json.loads((PROJECT / "data" / "reward_graphs_multi.json").read_text(encoding="utf-8"))
    out = defaultdict(list)
    for name in ("grpo_train_v2.jsonl", "grpo_holdout.jsonl"):
        for row in read(PROJECT / "data" / name):
            match = PROMPT.match(row["messages"][1]["content"])
            answer = json.loads(row["messages"][2]["content"])
            if match["language"] != "English" and answer["graph"] not in translated.get(match["language"], {}):
                out["untranslated"].append(answer["graph"])
                continue
            task = {"graph": answer["graph"], "language": match["language"], "message": match["message"],
                    "gold": answer["gold"], "target": None}
            slot = bucket(answer["graph"].split("|")[0], 20)
            out["accept" if slot < 3 else "select" if slot < 5 else "train"].append(task)
    return out


def sdg_train_tasks() -> list[dict]:
    tasks = []
    for row in read(PROJECT / "data" / "gap_v23_audit.jsonl"):
        tasks.append({"graph": f"sdg:{row['language']}", "language": row["language"], "message": row["message"],
                      "gold": row["capabilities"], "target": row["lines"] or None})
    raw = {row["message"].strip(): row for name in ("raw_v22.jsonl", "raw_v22b.jsonl")
           for row in read(PROJECT / "data" / name)}
    for row in read(PROJECT / "data" / "rows_v22.jsonl"):
        match = PROMPT.match(row["prompt"])
        source = raw.get(match["message"].strip())
        if source is None:
            continue
        lines = [] if row["completion"] == "NO_REQUEST" else row["completion"].splitlines()
        tasks.append({"graph": f"sdg:{match['language']}", "language": match["language"],
                      "message": match["message"], "gold": source["capabilities"], "target": lines or None})
    return tasks


def dev_tasks() -> dict[str, list[dict]]:
    out = defaultdict(list)
    for row in read(SDG / "bench/dev/it-live/dev_questions.jsonl"):
        if row["lang"] not in LANGUAGE:
            continue
        language = LANGUAGE[row["lang"]]
        task = {"graph": f"sdg:{language}", "language": language, "message": row["text"], "gold": row["label"],
                "target": None}
        out["select" if bucket(row["cell"], 2) == 0 else "accept"].append(task)
    return out


def held_texts() -> list[str]:
    texts = [row["question"] for row in read(SDG / "bench/dev/real-heldout.jsonl")]
    texts += [row["question"] for name in ("probes_v22.jsonl", "probes_v23.jsonl") for row in read(HERE / name)]
    texts += [PROMPT.match(row["prompt"])["message"] for row in read(HERE / "data_v19" / "test.jsonl")]
    return texts


def main() -> None:
    from sdg.config import get_settings
    from sdg.embeddings import Embedder

    settings = get_settings()
    embedder = Embedder(settings.embedder_url, prompts_path=settings.embedder_prompts_path,
                        dense2_path=settings.embedder_dense2_path, dense3_path=settings.embedder_dense3_path)
    env, dev = env_tasks(), dev_tasks()
    rng = random.Random(22)
    accept_env = rng.sample(env["accept"], min(900, len(env["accept"])))
    train = env["train"] + sdg_train_tasks()
    held = ([t["message"] for t in env["select"] + accept_env + dev["select"] + dev["accept"]] + held_texts())

    held_grams = [trigrams(text) for text in held]
    index = defaultdict(list)
    for position, grams in enumerate(held_grams):
        for gram in grams:
            index[gram].append(position)
    common = {gram for gram, where in index.items() if len(where) > 50}

    def near(text: str) -> bool:
        grams = trigrams(text)
        candidates = {p for gram in grams - common for p in index.get(gram, ())}
        return any(len(grams & held_grams[p]) / len(grams | held_grams[p]) >= NEAR for p in candidates)

    def vectors(texts: list[str]) -> np.ndarray:
        out = []
        for start in range(0, len(texts), 64):
            out += [embedder.embed_query(text) for text in texts[start:start + 64]]
        return np.asarray(out, dtype=np.float32)

    held_vectors = vectors(held)
    train_vectors = vectors([t["message"] for t in train])
    nearest = np.zeros(len(train), dtype=np.float32)
    for start in range(0, len(train), 1024):
        nearest[start:start + 1024] = (train_vectors[start:start + 1024] @ held_vectors.T).max(axis=1)

    removed = Counter()
    kept = []
    for task, cosine in zip(train, nearest):
        if near(task["message"]):
            removed["trigrams"] += 1
        elif cosine >= COSINE:
            removed["cosine"] += 1
        else:
            kept.append(task)
    rng.shuffle(kept)

    OUT.mkdir(exist_ok=True)
    with (OUT / "train.jsonl").open("w", encoding="utf-8") as sink:
        for task in kept:
            sink.write(json.dumps({"messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": f"{task['language']}: {task['message']}\n=>\n"},
                {"role": "assistant", "content": json.dumps(task, ensure_ascii=False)}]}, ensure_ascii=False) + "\n")
    for name, tasks in (("select_env", env["select"]), ("select_dev", dev["select"]),
                        ("accept_env", accept_env), ("accept_dev", dev["accept"])):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks),
                                           encoding="utf-8")
    report = {"train": len(kept), "train_sdg": sum(t["graph"].startswith("sdg:") for t in kept),
              "removed_from_train": dict(removed), "select_env": len(env["select"]), "select_dev": len(dev["select"]),
              "accept_env": len(accept_env), "accept_env_pool": len(env["accept"]), "accept_dev": len(dev["accept"]),
              "held_texts_checked": len(held), "env_untranslated_skipped": len(env["untranslated"])}
    (OUT / "split_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
