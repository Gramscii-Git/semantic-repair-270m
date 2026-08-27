"""Acceptance gates 1 and 3 of PLAN-SFT-v17.md, measured as pre-registered.

    cd train && uv run --with mlx-lm==0.31.3 --with py3langid python bench_pairs_probe.py \
        --adapters ../runs/gemma3-270m-v17 [--model model]

Gate 1 — the parallel pairs (`data/pairs_en_it_60.json`): sixty requests
in English and the same sixty in Italian, so the content is held still
and only the language moves. Greedy, on the tuned surface. The EN–IT
abstention gap must be at most 10 points AND the Italian side must not
rise above v15's 14/60. v15 measured 2/60 and 14/60 (20 points);
v16's 7 points is contaminated and is not a target.

Gate 3 — the multi-intent probe (`data/probe_multi_intent.json`): three
Italian questions asking weather + client list + news, the last two
adding a temporal clause and a trailing non-request comment. The
candidate must emit one line per request (3), keep the temporal phrase
on the news line only, emit nothing for the comment, and answer in
Italian. 3/3 or out.

Prints one line per gate and a final `VERDICT: PASS|FAIL`, the line the
chain reads. Both files are excluded from every training mix by
build_v17.py, so this is held out by construction.
"""

import argparse
import json
import sys
from pathlib import Path

import py3langid
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SENTINEL = "NO_REQUEST"
GAP_MAX = 10          # points
IT_ABSTAIN_MAX = 14   # v15's own Italian abstentions on the sixty
TEMPORAL = "nell'ultima settimana"
COMMENT = "piove"
NEWS_WORDS = ("news", "notizie")


def lines_of(out: str) -> list[str]:
    """The rewrite as the seat and the reward read it: the block before
    a `\\n=>` pseudo-turn, an abstention when it starts with the
    sentinel, otherwise its non-empty lines."""
    head = (out or "").strip().split("\n=>")[0].strip()
    if head.upper().startswith(SENTINEL):
        return []
    return [ln.strip() for ln in head.splitlines() if ln.strip()]


def grade_probe(question: str, lines: list[str]) -> tuple[bool, str]:
    """One probe question against the four pre-registered conditions."""
    if len(lines) != 3:
        return False, f"{len(lines)} lines, wanted 3"
    if py3langid.classify(" ".join(lines))[0] != "it":
        return False, "not answered in Italian"
    if any(COMMENT in ln.lower() for ln in lines):
        return False, "a line was written for the trailing comment"
    if TEMPORAL in question:
        carriers = [ln for ln in lines if TEMPORAL in ln.lower()]
        if len(carriers) != 1 or not any(w in carriers[0].lower() for w in NEWS_WORDS):
            return False, "the temporal phrase is not on the news line only"
    return True, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "model"))
    ap.add_argument("--adapters", default=None)
    ap.add_argument("--pairs", default=str(PROJECT / "data" / "pairs_en_it_60.json"))
    ap.add_argument("--probe", default=str(PROJECT / "data" / "probe_multi_intent.json"))
    args = ap.parse_args()

    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    probe = json.loads(Path(args.probe).read_text(encoding="utf-8"))["it"]
    model, tokenizer = load(args.model, adapter_path=args.adapters)
    sampler = make_sampler(temp=0.0)

    def ask(language: str, message: str) -> list[str]:
        out = generate(model, tokenizer, prompt=f"{language}: {message}\n=>\n",
                       max_tokens=96, sampler=sampler, verbose=False)
        return lines_of(out)

    abstain = {}
    for code, language in (("en", "English"), ("it", "Italian")):
        abstain[code] = sum(1 for m in pairs[code] if not ask(language, m))
    n = len(pairs["en"])
    gap = abs(abstain["it"] - abstain["en"]) * 100 / n
    gate1 = gap <= GAP_MAX and abstain["it"] <= IT_ABSTAIN_MAX
    print(f"GATE1: gap {gap:.0f} points (en {abstain['en']}/{n}, it {abstain['it']}/{n}; "
          f"bar gap <= {GAP_MAX}, it <= {IT_ABSTAIN_MAX}) {'PASS' if gate1 else 'FAIL'}")

    passed = 0
    for q in probe:
        lines = ask("Italian", q)
        ok, why = grade_probe(q, lines)
        passed += ok
        print(f"  probe: {'ok ' if ok else 'NO '} {why:<48} {lines!r}")
    gate3 = passed == len(probe)
    print(f"GATE3: {passed}/{len(probe)} {'PASS' if gate3 else 'FAIL'}")

    verdict = gate1 and gate3
    print(f"VERDICT: {'PASS' if verdict else 'FAIL'}")
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()
