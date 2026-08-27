"""The v16 mix: the same abstention share in every language.

    uv run --with py3langid python train/build_v16.py

v15 keeps abstentions at 20% of the whole mix, drawn from one shuffled
pool. That pool is not balanced by language and neither, therefore, is
what comes out of it. Measured on `train/data_v15/train.jsonl`:

    English   13,791 real requests   1,045 NO_REQUEST    13.2 : 1
    German     2,306                 1,098                2.1 : 1
    Spanish    1,925                 1,002                1.9 : 1
    French     1,821                 1,160                1.6 : 1
    Italian    1,260                 1,001                1.3 : 1

The abstentions are a flat quota per language; the real requests are not,
because the corpus holds eleven times as many English ones. So the mix
does not teach "this message carries no request". It teaches, language by
language, how often to expect one — and in Italian that is a coin flip
while in English it is one time in fourteen.

The served model learned exactly that. Sixty held-out English requests,
translated to Italian so only the language moves, asked of
`sft-v15-q8_0.gguf` through its own surface: 2 abstentions in English, 14
in Italian. Thirteen of the sixty are answered in English and refused in
Italian; one goes the other way.

Here the share is applied per language instead. Everything else — the
sources, the language filter, the held-out split, the surface — is
`build_v15.py` unchanged, so a difference between the two models is this
one decision and nothing else.

## What this costs

Holding a share per language means dropping rows, and the language with
the fewest real requests decides how many. This is a downsampling
experiment, not the repair: the repair is generating more non-English
requests, and that costs a run of its own. What this answers first is
whether the ratio is the cause, which no amount of generating would tell
you afterwards.

It may also cost the property v15 has and nothing else does: it acts on
none of the messages that carry no request. That likely comes FROM the
abstention share being high. So the model this builds is measured on both
columns — the abstaining and the acting — and a fall in one paid for by a
rise in the other is not an improvement.
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_v15 import as_training, harvest, sift, sources  # noqa: E402

PROJECT = HERE.parent


def per_language(usable: list[dict], abstentions: list[dict],
                 share: float, rng: random.Random) -> tuple[list[dict], dict]:
    """Every language at the same abstention share, and what each one kept.

    A language short of abstentions caps the real requests it can carry at
    that share, and a language short of real requests caps its abstentions
    the same way. Both directions matter: capping only one would leave the
    ratio right in some languages and wrong in the others, which is what
    is being fixed."""
    real = defaultdict(list)
    none = defaultdict(list)
    for row in usable:
        real[row["language"]].append(row)
    for row in abstentions:
        none[row["language"]].append(row)

    kept, report = [], {}
    for language in sorted(set(real) | set(none)):
        r, n = real[language], none[language]
        rng.shuffle(r)
        rng.shuffle(n)
        # n / (r + n) = share, and neither pile can lend to the other.
        want_none = round(share * len(r) / (1 - share))
        take_none = min(len(n), want_none)
        take_real = min(len(r), round(take_none * (1 - share) / share)) if share else len(r)
        kept.extend(r[:take_real])
        kept.extend(n[:take_none])
        report[language] = {
            "real": take_real, "of": len(r),
            "none": take_none, "had": len(n),
            "share": take_none / max(1, take_real + take_none),
        }
    return kept, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJECT / "data"))
    ap.add_argument("--out", default=str(HERE / "data_v16"))
    # The same number v15 used, so the two mixes differ by WHERE it is
    # applied and not by what it is.
    ap.add_argument("--abstain-share", type=float, default=0.20)
    ap.add_argument("--valid", type=int, default=1000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    paths = sources(Path(args.data))
    print(f"{len(paths)} file letti")
    rows, counts = harvest(paths)
    usable, abstentions, dropped = sift(rows)

    rng = random.Random(args.seed)
    kept, report = per_language(usable, abstentions, args.abstain_share, rng)

    mix = [as_training(r) for r in kept]
    rng.shuffle(mix)
    held = args.valid + args.test
    valid, test, train = mix[:args.valid], mix[args.valid:held], mix[held:]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part),
            encoding="utf-8")
    (out / "iters.txt").write_text(
        f"{2 * len(train) // args.batch_size}\n", encoding="utf-8")

    print(f"\n{len(rows)} righe uniche con una risposta")
    print(f"\n{'lingua':10} {'richieste':>10} {'di':>7} "
          f"{'astensioni':>11} {'di':>7} {'quota':>7}")
    for language, r in report.items():
        print(f"{language:10} {r['real']:>10} {r['of']:>7} "
              f"{r['none']:>11} {r['had']:>7} {100*r['share']:>6.0f}%")
    print(f"\nmix: {len(mix)} righe  (train {len(train)}, "
          f"valid {len(valid)}, test {len(test)})")
    print(f"iterazioni per due epoche: {2 * len(train) // args.batch_size}")
    print(f"scartate dal filtro di lingua: {sum(dropped.values())}")


if __name__ == "__main__":
    main()
