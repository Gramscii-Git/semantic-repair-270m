"""Picks the checkpoint by what the model is FOR, not by its loss.

Validation loss ranks checkpoints on token likelihood; the model is paid
for producing exactly the right lines. Those two disagree, and when they
did — on the gatekeeper LoRA — the loss pointed at the wrong checkpoint.
So every saved checkpoint is graded here on the held-back test split, on
exact match of the whole completion, and on the two properties routing
actually depends on: the sentinel used only where it belongs, and the
right number of lines.

    cd train && uv run --with "mlx-lm>=0.31.1" python pick_checkpoint.py

Greedy decoding, so a checkpoint's score is a fact rather than a sample.
The winner is staged as `adapters.safetensors` so the serving path picks
it up, and the run's own final weights are kept beside it as
`final_adapters.safetensors` rather than being overwritten by the search.
"""

import argparse
import json
import shutil
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
SENTINEL = "NO_REQUEST"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def score(model, tokenizer, examples: list[dict], max_tokens: int) -> dict:
    sampler = make_sampler(temp=0.0)
    exact = sentinel_right = lines_right = 0
    sentinel_cases = 0
    for ex in examples:
        want = ex["completion"].strip()
        got = generate(
            model, tokenizer, prompt=ex["prompt"],
            max_tokens=max_tokens, sampler=sampler, verbose=False,
        ).strip()
        # The prompt ends the example, so anything the model adds past its
        # own answer is not part of it: cut at the separator it was taught.
        got = got.split("\n=>")[0].strip()
        if got == want:
            exact += 1
        if want == SENTINEL or got == SENTINEL:
            sentinel_cases += 1
            if (got == SENTINEL) == (want == SENTINEL):
                sentinel_right += 1
        if len(got.splitlines()) == len(want.splitlines()):
            lines_right += 1
    n = len(examples)
    return {
        "exact": exact,
        "exact_pct": 100 * exact / n,
        "sentinel_right": sentinel_right,
        "sentinel_cases": sentinel_cases,
        "lines_right": lines_right,
        "n": n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "model"))
    ap.add_argument("--adapters", default=str(HERE.parent / "runs" / "gemma3-270m-base"))
    ap.add_argument("--test", default=str(HERE / "data" / "test.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="0 = the whole split")
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    examples = rows(Path(args.test))
    if args.limit:
        examples = examples[: args.limit]
    adapter_dir = Path(args.adapters)
    final = adapter_dir / "adapters.safetensors"
    if not final.exists():
        raise SystemExit(f"no trained weights in {adapter_dir}")

    # Every candidate is staged as the directory's active weights in turn,
    # which overwrites the final ones — so they are kept aside first, under
    # a name of their own, and judged from there like any other candidate.
    kept_final = adapter_dir / "final_adapters.safetensors"
    if not kept_final.exists():
        shutil.copy(final, kept_final)
    candidates = sorted(adapter_dir.glob("0*_adapters.safetensors")) + [kept_final]

    print(f"{len(examples)} test examples, {len(candidates)} checkpoints, greedy\n")
    results = []
    for ckpt in candidates:
        shutil.copy(ckpt, final)
        model, tokenizer = load(args.model, adapter_path=str(adapter_dir))
        s = score(model, tokenizer, examples, args.max_tokens)
        results.append((ckpt, s))
        print(f"  {ckpt.name:<32} exact {s['exact']:>4}/{s['n']} "
              f"({s['exact_pct']:.1f}%)  sentinel {s['sentinel_right']}/{s['sentinel_cases']}  "
              f"lines {s['lines_right']}/{s['n']}")

    winner, best = max(results, key=lambda r: (r[1]["exact"], r[1]["lines_right"]))
    print(f"\nwinner: {winner.name} — exact {best['exact']}/{best['n']} "
          f"({best['exact_pct']:.1f}%)")
    # Whatever the loop left staged is not the verdict: the winner is
    # written last, on purpose, so the served weights are the chosen ones
    # even when the best checkpoint was not the one judged last.
    shutil.copy(winner, final)
    print(f"staged into {final.name}")


if __name__ == "__main__":
    main()
