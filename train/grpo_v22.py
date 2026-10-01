#!/usr/bin/env python3
"""GRPO on SemanticRepair v22 (PLAN-GRPO-v22.md), from mlx-finetune-pipeline's grpo_train.py.

    uv run --with mlx-lm==0.31.3 --with python-dotenv --with py3langid --with pydantic \
        --with pydantic-settings --with pyyaml --with httpx --with numpy \
        python train/grpo_v22.py --config train/config_grpo_v22.yaml

What changes from the pipeline's trainer, each in the plan:

- the reward is train/reward_v22.py, every term logged on its own beside the total;
- `inner_steps` optimisation steps per generated batch: with one, the ratio is 1 and no clip binds;
  the clip is asymmetric (`clip_low`, `clip_high`) and the share of clipped tokens is logged;
- dynamic sampling: a prompt whose K rewards are all equal carries no advantage and another is drawn,
  at most `draw_factor` x batch draws per step; a step left with none is skipped and logged;
- calibration is an auxiliary loss, `calibration_weight` x (p(NO | prompt) - y)^2, read from the
  untempered first-token distribution, y = 1 when the task's gold is empty: a reward that depends
  only on the prompt would cancel in the group advantage;
- numbered checkpoints every `save_every` steps; nothing is chosen on the training reward.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import yaml
from mlx.utils import tree_flatten
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grpo_math import group_advantages, response_target_span  # noqa: E402

DEFAULTS = {
    "model_path": "", "data_path": "", "adapter_dir": "", "log_path": "", "roster_path": "",
    "embedder_url": "",
    "n_candidates": 6, "clip_low": 0.2, "clip_high": 0.28, "inner_steps": 2, "draw_factor": 4,
    "kl_coeff": 0.02, "calibration_weight": 0.1, "no_token": 7018,
    "temperature": 0.7, "max_tokens": 96, "n_iters": 1000, "batch_size": 2,
    "learning_rate": 1e-6, "lora_layers": 18, "lora_rank": 32, "lora_scale": 2.0,
    "max_seq_length": 1024, "save_every": 100, "seed": 42,
}


def load_config(path: str) -> dict:
    cfg = dict(DEFAULTS)
    user = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown config keys {sorted(unknown)} in {path}")
    cfg.update(user)
    for key, default in DEFAULTS.items():
        if isinstance(default, float):
            cfg[key] = float(cfg[key])
        elif isinstance(default, int):
            cfg[key] = int(cfg[key])
    missing = [key for key, value in cfg.items() if value == ""]
    if missing:
        raise KeyError(f"config {path} must set {missing}")
    return cfg


def make_logger(log_path: str):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")
    return log


def build_reward(cfg: dict):
    """The reward with its two rosters: the reward environment's graphs, and the live SDG roster."""
    import os

    from dotenv import load_dotenv
    from reward_v22 import Reward
    from routing_reward import SDG, Router, date_words, executes, served_bars

    load_dotenv(SDG / "server" / ".env", override=False)
    os.environ["EMBEDDER_URL"] = cfg["embedder_url"]
    from sdg.config import get_settings
    from sdg.embeddings import Embedder
    from sdg.language import language_of

    settings = get_settings()
    embedder = Embedder(settings.embedder_url, prompts_path=settings.embedder_prompts_path,
                        dense2_path=settings.embedder_dense2_path, dense3_path=settings.embedder_dense3_path)
    project = HERE.parent
    graphs = json.loads((project / "data/reward_graphs.json").read_text(encoding="utf-8"))
    translated = json.loads((project / "data/reward_graphs_multi.json").read_text(encoding="utf-8"))
    bars = served_bars()
    router = Router(embedder, graphs, translated, bars)
    roster = json.loads(Path(cfg["roster_path"]).read_text(encoding="utf-8"))
    sdg_nodes = {language: {node: embedder.embed_document(text) for node, text in nodes.items()}
                 for language, nodes in roster.items()}

    def placer(lines, task):
        language = task["language"]
        nodes = (sdg_nodes[language] if task["graph"].startswith("sdg:")
                 else router.nodes_of(task["graph"], language))
        b = bars.get(language, bars["English"])
        placed = []
        for line in lines:
            winner, top, lead = router.place(line, nodes)
            placed.append((winner, executes(top, lead, b["confident_margin"], b["confident_floor"])))
        return placed

    return Reward(placer, date_words(), language_of)


def load_dataset(path: str) -> list[dict]:
    """{"messages": [system, user, assistant]} rows; the assistant content is the task as JSON."""
    data = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            messages = json.loads(line)["messages"]
            data.append({"system": messages[0]["content"], "prompt": messages[1]["content"],
                         "task": json.loads(messages[2]["content"])})
    return data


def prompt_ids(tokenizer, system: str, user: str) -> list[int]:
    return tokenizer.apply_chat_template([{"role": "system", "content": system},
                                          {"role": "user", "content": user}], add_generation_prompt=True)


def generate_candidate(model, tokenizer, ids: list[int], cfg: dict) -> list[int]:
    sampler = make_sampler(temp=cfg["temperature"])
    tokens, finish = [], None
    for resp in stream_generate(model, tokenizer, prompt=ids, max_tokens=cfg["max_tokens"], sampler=sampler):
        tokens.append(resp.token)
        finish = resp.finish_reason
    eos_ids = set(getattr(tokenizer, "eos_token_ids", None) or [tokenizer.eos_token_id])
    if finish == "stop" and (not tokens or tokens[-1] not in eos_ids):
        tokens.append(tokenizer.eos_token_id)
    return tokens


def sequence_logprobs(model, full_ids: list[int], span: tuple[int, int], temperature: float) -> mx.array:
    tokens = mx.array(full_ids)[None, :]
    logits = model(tokens[:, :-1])
    if temperature > 0 and temperature != 1.0:
        logits = logits / temperature
    logp = -nn.losses.cross_entropy(logits, tokens[:, 1:], reduction="none")
    return logp[0, span[0]:span[1]]


def surrogate(ratio: mx.array, advantage: float, low: float, high: float) -> tuple[mx.array, mx.array]:
    """The clipped surrogate per token, and which tokens the asymmetric clip bound."""
    bounded = mx.clip(ratio, 1 - low, 1 + high)
    return mx.minimum(ratio * advantage, bounded * advantage), mx.stop_gradient(ratio != bounded)


def no_probability(model, ids: list[int], no_token: int) -> mx.array:
    """p(NO) as the first completion token, untempered: the probability the served greedy call reads."""
    logits = model(mx.array(ids)[None, :])[0, -1]
    return mx.softmax(logits)[no_token]


def decode_response(tokenizer, tokens: list[int]) -> str:
    eos_ids = set(getattr(tokenizer, "eos_token_ids", None) or [tokenizer.eos_token_id])
    body = [t for t in tokens if t not in eos_ids]
    return tokenizer.decode(body) if body else ""


def save_adapters(model, out: Path, cfg: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out), dict(tree_flatten(model.trainable_parameters())))
    (out.parent / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": cfg["lora_layers"],
        "lora_parameters": {"rank": cfg["lora_rank"], "scale": cfg["lora_scale"], "dropout": 0.0},
    }, indent=2))


def run(cfg: dict) -> None:
    log = make_logger(cfg["log_path"])
    random.seed(cfg["seed"])
    mx.random.seed(cfg["seed"])
    reward = build_reward(cfg)
    model, tokenizer = load(cfg["model_path"])
    model.freeze()
    linear_to_lora_layers(model, cfg["lora_layers"],
                          {"rank": cfg["lora_rank"], "scale": cfg["lora_scale"], "dropout": 0.0})
    model.train()
    ref_model = None
    if cfg["kl_coeff"] > 0:
        ref_model, _ = load(cfg["model_path"])
        ref_model.freeze()
    data = load_dataset(cfg["data_path"])
    log(f"policy {cfg['model_path']} + LoRA r={cfg['lora_rank']} on {cfg['lora_layers']} layers; "
        f"{len(data)} tasks; K={cfg['n_candidates']} clip {cfg['clip_low']}/{cfg['clip_high']} "
        f"inner {cfg['inner_steps']} KL {cfg['kl_coeff']} calibration {cfg['calibration_weight']}")
    optimizer = optim.Adam(learning_rate=cfg["learning_rate"])
    adapter_dir = Path(cfg["adapter_dir"])

    def loss_fn(m, groups):
        total, n_terms, clipped, counted = mx.array(0.0), 0, mx.array(0.0), 0
        for g in groups:
            for cand in g["candidates"]:
                if cand["span"][1] <= cand["span"][0]:
                    continue
                logp = sequence_logprobs(m, cand["full_ids"], cand["span"], cfg["temperature"])
                ratio = mx.exp(logp - cand["old_logp"])
                adv = cand["advantage"]
                surr, bound = surrogate(ratio, adv, cfg["clip_low"], cfg["clip_high"])
                term = -mx.mean(surr)
                clipped = clipped + mx.sum(bound.astype(mx.float32))
                counted += ratio.size
                if cand.get("ref_logp") is not None:
                    d = cand["ref_logp"] - logp
                    term = term + cfg["kl_coeff"] * mx.mean(mx.exp(d) - d - 1)
                total = total + term
                n_terms += 1
            p_no = no_probability(m, g["ids"], cfg["no_token"])
            total = total + cfg["calibration_weight"] * (p_no - g["empty"]) ** 2
        return total / max(n_terms, 1), clipped / max(counted, 1)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    for it in range(1, cfg["n_iters"] + 1):
        t0 = time.time()
        groups, terms, draws = [], [], 0
        while len(groups) < cfg["batch_size"] and draws < cfg["draw_factor"] * cfg["batch_size"]:
            draws += 1
            item = random.choice(data)
            ids = prompt_ids(tokenizer, item["system"], item["prompt"])
            if len(ids) + cfg["max_tokens"] > cfg["max_seq_length"]:
                continue
            cands, rewards = [], []
            for _ in range(cfg["n_candidates"]):
                gen = generate_candidate(model, tokenizer, ids, cfg)
                full = list(ids) + gen
                span = response_target_span(len(ids), len(full))
                scored = reward.score(decode_response(tokenizer, gen), item["task"])
                rewards.append(scored["total"])
                terms.append(scored)
                old = mx.stop_gradient(sequence_logprobs(model, full, span, cfg["temperature"]))
                ref = (mx.stop_gradient(sequence_logprobs(ref_model, full, span, cfg["temperature"]))
                       if ref_model is not None else None)
                cands.append({"full_ids": full, "span": span, "old_logp": old, "ref_logp": ref})
            if np.std(rewards) < 1e-6:
                continue
            for cand, adv in zip(cands, group_advantages(rewards)):
                cand["advantage"] = adv
            groups.append({"candidates": cands, "ids": ids, "empty": float(not item["task"]["gold"])})
        if not groups:
            log(f"iter {it}: no informative group in {draws} draws, step skipped")
            if it % cfg["save_every"] == 0:
                save_adapters(model, adapter_dir / f"{it:07d}_adapters.safetensors", cfg)
            continue
        clip_share = []
        for _ in range(cfg["inner_steps"]):
            (loss, clipped), grads = loss_and_grad(model, groups)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            clip_share.append(float(clipped.item()))
        means = {name: float(np.mean([t[name] for t in terms])) for name in terms[0]}
        log(f"iter {it}/{cfg['n_iters']}: " + " ".join(f"{k}={v:.3f}" for k, v in means.items())
            + f" loss={float(loss.item()):.4f} clipped={'/'.join(f'{c:.3f}' for c in clip_share)}"
            + f" groups={len(groups)}/{draws} {time.time() - t0:.1f}s")
        if it % cfg["save_every"] == 0:
            save_adapters(model, adapter_dir / f"{it:07d}_adapters.safetensors", cfg)
    save_adapters(model, adapter_dir / "adapters.safetensors", cfg)
    log("GRPO complete")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    run(load_config(ap.parse_args().config))
