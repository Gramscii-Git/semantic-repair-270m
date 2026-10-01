"""Phase 8 of PLAN-GRPO-v22.md, the two sets only this phase reads: `accept_env` (900 tasks from the
acceptance domains) and `accept_dev` (the dev questions kept for acceptance), each candidate served by
its own llama-server and asked with the seat's greedy call. The routing Chat, the probes, the SFT test
split and the curated final rows are measured by `train/accept_v23.py`.

    cd <sdg>/server && uv run --frozen --with mlx-lm==0.31.3 python \
        ~/progetti/semantic-repair-270m-v23/train/accept_grpo_v22.py --config <grpo config> \
        --model v22=http://127.0.0.1:9651 --model grpo=http://127.0.0.1:9652 --out <dir>
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grpo_v22 import build_reward, load_config  # noqa: E402
from routing_reward import is_echo, lines_of  # noqa: E402
from select_grpo_v22 import read, verdict  # noqa: E402

RANK = {"harm": 0, "lingua": 0, "data": 0, "abstain": 1, "safe": 2, "exact": 3}


def completion(client: httpx.Client, prompt: str) -> str:
    response = client.post("/v1/completions", json={"prompt": prompt, "stop": ["\n=>"], "temperature": 0.0,
                                                    "repeat_penalty": 1.0, "max_tokens": 96})
    response.raise_for_status()
    return response.json()["choices"][0]["text"]


def sign_test(first: list[int], second: list[int]) -> dict:
    wins = sum(b > a for a, b in zip(first, second))
    losses = sum(b < a for a, b in zip(first, second))
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n if n else 1.0
    return {"wins": wins, "losses": losses, "p_two_sided": min(1.0, 2 * tail)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=url, the baseline first")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    reward = build_reward(load_config(args.config))
    models = dict(item.split("=", 1) for item in args.model)
    data = HERE / "data_grpo_v22"
    report = {}
    for set_name in ("accept_env", "accept_dev"):
        tasks = read(data / f"{set_name}.jsonl")
        measures, scores = {}, {}
        for name, url in models.items():
            client = httpx.Client(base_url=url, timeout=None)
            counts, multi, echoes, ranks = Counter(), 0, 0, []
            for task in tasks:
                text = completion(client, f"{task['language']}: {task['message']}\n=>\n")
                v = verdict(reward, text, task)
                counts[v] += 1
                multi += v == "exact" and len(set(task["gold"])) > 1
                echoes += is_echo(lines_of(text), task["message"])
                ranks.append(RANK[v])
            measures[name] = {**counts, "exact_multi": multi, "echo": echoes, "n": len(tasks)}
            scores[name] = ranks
        names = list(models)
        report[set_name] = {"measures": measures, "paired": sign_test(scores[names[0]], scores[names[1]])}
        print(set_name, json.dumps(report[set_name]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "accept_grpo.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
