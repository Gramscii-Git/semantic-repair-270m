"""Does the second seat name the right form, and stay quiet when there is none.

    uv run --with "mlx-lm>=0.31.1" python train/gate_forms.py \
        --adapters runs/<name> --gate data/form_gate.jsonl

This seat does one thing: it reads a message and NAMES the shape of the
time it carries — `last_month`, `day_after_tomorrow`, `none`. It never
computes a day. `sdg/dates.resolve` turns the name into a span with
arithmetic, exactly, and a model that computed the span itself would be
wrong by a day now and then in a way nothing downstream could catch: the
search comes back with fewer notes and looks complete.

So the grading is exact match on a short label, and no judge is needed.
What needs care is which mistakes are counted apart, because they cost
different things:

    right       the form named is the form the message carries
    INVENTED    the message carries no time and the seat named one — the
                worst failure here, because the arithmetic downstream
                believes it and filters on days nobody asked about
    missed      the message carries a time and the seat said `none`
    wrong form  a time was there and the seat named the wrong shape

Decoding is greedy: the same message must produce the same label, or a
gate measures the sampler rather than the weights.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}
SILENT = {"none"}


def verdict(said: str, gold: str) -> str:
    if said == gold:
        return "right"
    if gold in SILENT:
        return "INVENTED"
    if said in SILENT:
        return "missed"
    return "wrong form"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "model"))
    ap.add_argument("--adapters", default=None)
    ap.add_argument("--gate", type=Path,
                    default=PROJECT / "data" / "form_gate.jsonl")
    ap.add_argument("--dump", type=Path, default=None)
    args = ap.parse_args()

    rows = [json.loads(line) for line in
            args.gate.read_text(encoding="utf-8").splitlines() if line.strip()]
    model, tokenizer = load(args.model, adapter_path=args.adapters)
    sampler = make_sampler(temp=0.0)

    counts, by_family, told = Counter(), {}, []
    for n, row in enumerate(rows, 1):
        language = LANGUAGES.get(row["lang"], "English")
        out = generate(model, tokenizer,
                       prompt=f"{language}: {row['message']}\n=>\n",
                       max_tokens=12, sampler=sampler, verbose=False)
        said = out.strip().split("\n")[0].strip().lower()
        found = verdict(said, row["form"])
        counts[found] += 1
        family = row.get("family", "?")
        by_family.setdefault(family, Counter())[found] += 1
        told.append({**row, "said": said, "verdict": found})
        if n % 100 == 0:
            print(f"  {n}/{len(rows)}  giuste {counts['right']}  "
                  f"INVENTATE {counts['INVENTED']}", flush=True)

    total = len(rows)
    print(f"\n{total} domande\n")
    print(f"  forma giusta       {counts['right']:>5}/{total}")
    print(f"  INVENTATA          {counts['INVENTED']:>5}/{total}   <- la peggiore")
    print(f"  tempo non visto    {counts['missed']:>5}/{total}")
    print(f"  forma sbagliata    {counts['wrong form']:>5}/{total}")

    print(f"\n{'famiglia':>12} {'giuste':>8}  {'inventate':>10}")
    for family in sorted(by_family):
        mine = by_family[family]
        n = sum(mine.values())
        print(f"{family:>12} {mine['right']:>5}/{n:<4} {mine['INVENTED']:>8}")

    # A model that answers something outside the list is not making a
    # mistake this bench can grade: it is answering a different question,
    # and counting it as a wrong form would hide that.
    known = {row["form"] for row in rows} | SILENT
    strangers = Counter(t["said"] for t in told if t["said"] not in known)
    if strangers:
        print(f"\netichette fuori dalla lista: {sum(strangers.values())}")
        for label, n in strangers.most_common(6):
            print(f"  {label!r}: {n}")

    if args.dump:
        args.dump.write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in told),
            encoding="utf-8")
        print(f"\n{len(told)} righe in {args.dump}")


if __name__ == "__main__":
    main()
