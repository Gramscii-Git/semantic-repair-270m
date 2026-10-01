"""Picks the checkpoint by what the model is FOR, not by its loss.

Validation loss ranks checkpoints on token likelihood; the model is paid
for producing exactly the right lines. Those two disagree, and when they
did — on the gatekeeper LoRA — the loss pointed at the wrong checkpoint.
So every saved checkpoint is graded here on the held-back test split, on
exact match of the whole completion, and on the two properties routing
actually depends on: the sentinel used only where it belongs, and the
right number of lines.

    cd train && uv run --with "mlx-lm==0.31.3" python pick_checkpoint.py

The pin is exact on purpose: uv resolves a loose bound to the newest
release at run time, so training and grading could silently run on two
different loaders. Bump it deliberately, both here and in the training
command, never by resolution.

The score ranks the candidates; a gate, when one is given, decides among
them: the winner is the best score of those that pass it, because at the
top of the ranking the scores differ by less than the split's own error
while the gate is the property the model is accepted for.

Greedy decoding, so a checkpoint's score is a fact rather than a sample.
A run saving every 200 iterations leaves a hundred candidates, and judging
each on the whole split costs a day of generation for a precision the
split cannot carry: on a thousand examples the standard error is above a
point, while neighbouring checkpoints differ by less. So the search is a
coarse sweep first — every Nth candidate on a slice of the split — and
only its best few are judged on the whole of it, which is what decides.
The winner is staged as `adapters.safetensors` so the serving path picks
it up, and the run's own final weights are kept beside it as
`final_adapters.safetensors` rather than being overwritten by the search.
"""

import argparse
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
SENTINEL = "NO_REQUEST"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")
WORD = re.compile(r"[\w'’-]+", re.U)


def unfaithful(prompt: str, got: str, want: str) -> bool:
    """A completion that adds a number or a capitalised name its message does not contain, or drops
    one its target keeps. Measured against the target, a value the message retracts ("New York, no,
    Los Angeles") or a list marker is not a loss. Names are capitalised words past a sentence's first
    word; German capitalises every noun and is checked on numbers only. Dates are not read here: that
    needs the engine's reader."""
    language, _, rest = prompt.partition(": ")
    message = rest.rsplit("\n=>\n", 1)[0]
    if got == SENTINEL:
        return False

    def names(text: str) -> set[str]:
        found = set()
        for sentence in re.split(r"(?<=[.!?:;])\s+|\n", text):
            words = WORD.findall(sentence)
            found |= {w.casefold() for w in words[1:] if w[:1].isupper() and not w.isupper()}
        return found

    def values(text: str) -> set[str]:
        return set(NUMBER.findall(text)) | (set() if language == "German" else names(text))

    said = {w.casefold() for w in WORD.findall(message)} | set(NUMBER.findall(message))
    written = {w.casefold() for w in WORD.findall(got)} | set(NUMBER.findall(got))
    added = {v for v in values(got) if v not in said}
    lost = {v for v in values(want) if v not in written} if want != SENTINEL else set()
    return bool(added or lost)


def score(model, tokenizer, examples: list[dict], max_tokens: int) -> dict:
    sampler = make_sampler(temp=0.0)
    exact = sentinel_right = lines_right = flagged = 0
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
        flagged += unfaithful(ex["prompt"], got, want)
    n = len(examples)
    return {
        "exact": exact,
        "exact_pct": 100 * exact / n,
        "sentinel_right": sentinel_right,
        "sentinel_cases": sentinel_cases,
        "lines_right": lines_right,
        "flagged": flagged,
        "n": n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "model"))
    ap.add_argument("--adapters", default=str(HERE.parent / "runs" / "gemma3-270m-base"))
    ap.add_argument("--test", default=str(HERE / "data" / "test.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="0 = the whole split")
    ap.add_argument("--stride", type=int, default=1,
                    help="the sweep judges every Nth checkpoint; the final weights always stand")
    ap.add_argument("--finalists", type=int, default=0,
                    help="0 = one pass; N = the N best of the sweep are judged on the whole split")
    ap.add_argument("--gate", default="",
                    help="a command run with each finalist staged, best first: the first "
                         "that exits 0 is the winner")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--only", default="", help="comma-separated checkpoint files judged on the whole split")
    args = ap.parse_args()

    examples = rows(Path(args.test))
    sweep = examples[: args.limit] if args.limit else examples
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
    saved = sorted(adapter_dir.glob("0*_adapters.safetensors"))
    candidates = saved[:: args.stride] + [kept_final]
    if args.only:
        candidates = [adapter_dir / name for name in args.only.split(",")]

    def judge(ckpts: list[Path], on: list[dict]) -> list[tuple[Path, dict]]:
        print(f"{len(on)} test examples, {len(ckpts)} checkpoints, greedy\n", flush=True)
        graded = []
        for ckpt in ckpts:
            shutil.copy(ckpt, final)
            model, tokenizer = load(args.model, adapter_path=str(adapter_dir))
            s = score(model, tokenizer, on, args.max_tokens)
            graded.append((ckpt, s))
            print(f"  {ckpt.name:<32} exact {s['exact']:>4}/{s['n']} "
                  f"({s['exact_pct']:.1f}%)  sentinel {s['sentinel_right']}/{s['sentinel_cases']}  "
                  f"lines {s['lines_right']}/{s['n']}  unfaithful {s['flagged']}", flush=True)
        return graded

    def ranked(graded: list[tuple[Path, dict]]) -> list[tuple[Path, dict]]:
        # A completion that loses or adds a value costs what an exact answer earns, so a checkpoint
        # cannot win on wording while losing constraints.
        return sorted(graded, key=lambda r: (r[1]["exact"] - r[1]["flagged"], r[1]["lines_right"]), reverse=True)

    results = judge(candidates, sweep)
    if args.finalists and len(sweep) < len(examples):
        finalists = [ckpt for ckpt, _ in ranked(results)[: args.finalists]]
        if kept_final not in finalists:
            finalists.append(kept_final)
        print(f"\nthe whole split decides among {len(finalists)}\n", flush=True)
        results = judge(sorted(finalists), examples)

    # The score ranks, the gate decides. At the top of the ranking the
    # candidates differ by a couple of examples out of a thousand — far
    # inside the split's own error — while the gate is the property the
    # model is accepted for. So the winner is the best score AMONG those
    # that pass; with nobody passing, the best score is staged and said.
    standing = ranked(results)
    winner, best = standing[0]
    if args.gate:
        for ckpt, s_ in standing:
            shutil.copy(ckpt, final)
            print(f"\ngate on {ckpt.name}", flush=True)
            code = subprocess.call(shlex.split(args.gate))
            print(f"gate on {ckpt.name}: {'PASS' if code == 0 else 'FAIL'}", flush=True)
            if code == 0:
                winner, best = ckpt, s_
                break
        else:
            print("no finalist passed the gate: the best score is staged", flush=True)
    print(f"\nwinner: {winner.name} — exact {best['exact']}/{best['n']} "
          f"({best['exact_pct']:.1f}%)")
    # Whatever the loop left staged is not the verdict: the winner is
    # written last, on purpose, so the served weights are the chosen ones
    # even when the best checkpoint was not the one judged last.
    shutil.copy(winner, final)
    print(f"staged into {final.name}")


if __name__ == "__main__":
    main()
