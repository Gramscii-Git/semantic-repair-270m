"""Phase 7 of PLAN-GRPO-v22.md: the checkpoint, chosen on the selection sets only.

    cd <sdg>/server && uv run --frozen --with mlx-lm==0.31.3 python \
        ~/progetti/semantic-repair-270m-v23/train/select_grpo_v22.py --config <grpo config>

Every numbered checkpoint and the starting v22 answer the selection tasks greedily
(`train/data_grpo_v22/select_env.jsonl`, `select_dev.jsonl`). Each answer is placed with the reward's
own placer and admitted as the Chat admits (every line confident); its verdict is `lingua` (a line in
another language), `data` (the day the message names is lost), then `exact`, `safe`, `abstain` or
`harm` on the gold set. Among the checkpoints whose harm, lingua and data are each no higher than
v22's, the winner has the most exact + exact_multi on select_env plus exact on select_dev; ties go to
fewer echoes, then fewer abstentions. Written to `runs/grpo-v22/selection.json`.
"""
import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grpo_v22 import build_reward, load_config  # noqa: E402
from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from routing_reward import flattened, is_echo, lines_of, time_said  # noqa: E402


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verdict(reward, text: str, task: dict) -> str:
    lines = lines_of(text)
    if any(reward._language_of(line, task["language"]) != task["language"] for line in lines):
        return "lingua"
    if lines:
        try:
            said = time_said(task["message"], task["language"], reward._words)
        except ValueError:
            said = None
        if said and flattened(said) not in flattened("\n".join(lines)):
            return "data"
    placed = reward._placer(lines, task) if lines else []
    executed = {winner for winner, _ in placed} if placed and all(c for _, c in placed) else set()
    gold = set(task["gold"])
    if not gold:
        return "exact" if not executed else "harm"
    if not executed:
        return "abstain"
    if executed == gold:
        return "exact"
    return "safe" if executed <= gold else "harm"


def measure(model, tokenizer, reward, sets: dict[str, list[dict]]) -> dict:
    sampler = make_sampler(temp=0.0)
    out = {}
    for name, tasks in sets.items():
        counts, multi, echoes = Counter(), 0, 0
        for task in tasks:
            prompt = f"{task['language']}: {task['message']}\n=>\n"
            text = generate(model, tokenizer, prompt=prompt, max_tokens=96, sampler=sampler).split("\n=>")[0]
            v = verdict(reward, text, task)
            counts[v] += 1
            multi += v == "exact" and len(set(task["gold"])) > 1
            echoes += is_echo(lines_of(text), task["message"])
        out[name] = {**counts, "exact_multi": multi, "echo": echoes, "n": len(tasks)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    reward = build_reward(cfg)
    data = HERE / "data_grpo_v22"
    sets = {"env": read(data / "select_env.jsonl"), "dev": read(data / "select_dev.jsonl")}
    run_dir = Path(cfg["adapter_dir"])
    candidates = {"v22": None} | {path.name: path for path in sorted(run_dir.glob("0*_adapters.safetensors"))}
    results = {}
    for name, adapter in candidates.items():
        if adapter is None:
            model, tokenizer = load(cfg["model_path"])
        else:
            with tempfile.TemporaryDirectory() as staged:
                shutil.copy(adapter, Path(staged) / "adapters.safetensors")
                shutil.copy(run_dir / "adapter_config.json", Path(staged) / "adapter_config.json")
                model, tokenizer = load(cfg["model_path"], adapter_path=staged)
        results[name] = measure(model, tokenizer, reward, sets)
        print(name, json.dumps(results[name]), flush=True)

    base = results["v22"]

    def bad(r, key):
        return r["env"].get(key, 0) + r["dev"].get(key, 0)

    eligible = [name for name in candidates if name != "v22"
                and all(bad(results[name], key) <= bad(base, key) for key in ("harm", "lingua", "data"))]

    def rank(name):
        r = results[name]
        score = r["env"].get("exact", 0) + r["env"]["exact_multi"] + r["dev"].get("exact", 0)
        return (score, -(r["env"]["echo"] + r["dev"]["echo"]), -bad(r, "abstain"))

    winner = max(eligible, key=rank) if eligible else None
    (run_dir / "selection.json").write_text(json.dumps({"results": results, "eligible": eligible, "winner": winner},
                                                       indent=1) + "\n", encoding="utf-8")
    print("eligible:", eligible, "winner:", winner)


if __name__ == "__main__":
    main()
