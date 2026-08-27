"""Does the GRPO reward's 25-character guard hide the language drift?

    uv run python train/check_language_threshold.py --dump runs/dump_<run>.jsonl

Reads the per-task rows `score_on_env.py --dump` wrote and takes the
`lingua` column apart, checkpoint by checkpoint: how many of the rewrites
the bench calls wrong-language are SHORTER than the reward's guard, i.e.
were never fined during training. The bench (`routing_reward.verdict_of`)
judges every line with `sdg.language.language_of` and no length floor;
the reward (`rewards.routing`) judges the joined lines and skips anything
under `--guard` characters. Where the two disagree, training was paid
for what the bench then punishes.

The verdict is pre-registered in PLAN-CHAIN.md and printed here as a
line the orchestrator reads:

    THRESHOLD: HOLE   — at least --share of lingua failures fall under
                        the guard: correction A (the reward reads language
                        exactly as the bench does, no guard)
    THRESHOLD: CLEAR  — the guard is not where the drift lives:
                        correction B (the penalty's weight, not its reach)
    THRESHOLD: NONE   — too few lingua failures to say anything
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--guard", type=int, default=25,
                    help="the reward's length guard, in characters")
    ap.add_argument("--share", type=float, default=0.50,
                    help="share of short lingua failures that names the guard "
                         "as the hole")
    ap.add_argument("--min-failures", type=int, default=10,
                    help="below this many lingua failures (all checkpoints, "
                         "no-adapter row excluded) the check says NONE")
    args = ap.parse_args()

    rows = [json.loads(line) for line in
            Path(args.dump).read_text(encoding="utf-8").splitlines() if line.strip()]
    lingua = [r for r in rows if r["verdict"] == "lingua"]
    by_ckpt = defaultdict(Counter)
    for r in lingua:
        joined = " ".join(r["lines"])
        by_ckpt[r["checkpoint"]]["short" if len(joined) < args.guard else "long"] += 1

    print(f"{len(rows)} rows, {len(lingua)} lingua failures, guard {args.guard} chars")
    print(f"{'checkpoint':<28} {'lingua':>7} {'short':>6} {'long':>5}  share short")
    for ckpt, c in by_ckpt.items():
        total = c["short"] + c["long"]
        print(f"{ckpt:<28} {total:>7} {c['short']:>6} {c['long']:>5}  "
              f"{c['short'] / max(1, total):.0%}")

    trained = [r for r in lingua if r["checkpoint"] != "senza adapter"]
    if len(trained) < args.min_failures:
        print(f"\nTHRESHOLD: NONE — {len(trained)} lingua failures on trained "
              f"checkpoints, under {args.min_failures}")
        return
    short = sum(1 for r in trained if len(" ".join(r["lines"])) < args.guard)
    share = short / len(trained)
    verdict = "HOLE" if share >= args.share else "CLEAR"
    print(f"\nTHRESHOLD: {verdict} — {short}/{len(trained)} = {share:.0%} of lingua "
          f"failures on trained checkpoints are under {args.guard} chars "
          f"(bar {args.share:.0%})")


if __name__ == "__main__":
    main()
