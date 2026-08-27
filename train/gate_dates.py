"""Does the temporal phrase survive the rewrite.

The engine resolves dates WITHOUT a model, exactly: weekdays are
arithmetic, months are ranges, Easter is a formula. The seat must never
compute a date. What it must do is not DESTROY the phrase that carries
one — and measured before this training it did: "martedì scorso" came
back as "yesterday", "prima di Pasqua" as "before Christmas".

Today that is survivable only because the engine executes on the ORIGINAL
question and never on the rewrite; the rewrite is used for routing alone.
That defence holds, and it means every date question is currently routed
on a mangled phrase — which is what this measures.

    uv run --with "mlx-lm>=0.31.1" python train/gate_dates.py \
        --adapters runs/<name>

Two failures, and they are not the same size. A phrase DROPPED costs the
routing its date. A phrase SUBSTITUTED — Easter becoming Christmas — puts
a different date in front of the router, and a question routed on the
wrong date reads exactly like one routed on the right one.
"""

import argparse
import json
import unicodedata
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

SENTINEL = "NO_REQUEST"
LANGUAGE_NAMES = {"en": "English", "it": "Italian", "fr": "French",
                  "de": "German", "es": "Spanish"}


def flattened(text: str) -> str:
    """Text as this check compares it: case and accents removed.

    Accents are folded because a model that writes "Pasqua" as "pasqua"
    has kept the phrase, and one that writes "Paques" for "Pâques" has
    kept it too — badly, but it is still the same day. What this gate is
    for is the phrase being REPLACED, not respelled.
    """
    lowered = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in lowered if unicodedata.category(c) != "Mn")


def rewrite(model, tokenizer, sampler, language: str, question: str) -> str:
    """The seat's rewrite, in the surface it was trained on. An abstention
    is returned as the question itself: the seat declining to rewrite is
    the seat destroying nothing, which is a pass here."""
    out = generate(
        model, tokenizer, prompt=f"{language}: {question}\n=>\n",
        max_tokens=96, sampler=sampler, verbose=False,
    ).strip()
    out = out.split("\n=>")[0].strip()
    return question if out.upper().startswith(SENTINEL) else out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "model"))
    ap.add_argument("--adapters", default=None)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--dump", type=Path, default=None)
    # The forty-question file is still here and still readable with --gate, but
    # it could not tell a good checkpoint from a lucky one: one question was
    # worth two and a half points, and the score swung between 21 and 33 across
    # twenty-three checkpoints of one run with no trend.
    ap.add_argument("--gate", type=Path,
                    default=PROJECT / "data" / "date_gate_500.jsonl")
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for line in args.gate.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    model, tokenizer = load(args.model, adapter_path=args.adapters)
    # Greedy: the same question must produce the same rewrite, or a gate
    # measures the sampler rather than the weights.
    sampler = make_sampler(temp=0.0)

    kept = dropped = swapped = 0
    told = []
    for _ in range(args.reps):
        for row in rows:
            said = rewrite(model, tokenizer, sampler,
                           LANGUAGE_NAMES.get(row["lang"], "English"),
                           row["question"])
            flat = flattened(said)
            survives = flattened(row["phrase"]) in flat
            # Only counted as a substitution when the phrase is gone AND
            # another date has taken its place: a rewrite that drops the
            # phrase and mentions nothing temporal is a different failure.
            swap = not survives and flattened(row["wrong"]) in flat
            kept += survives
            dropped += not survives and not swap
            swapped += swap
            told.append({**row, "rewrite": said,
                         "verdict": "kept" if survives
                                    else "swapped" if swap else "dropped"})

    total = len(rows) * args.reps
    print(f"\n{total} domande, {args.reps} passata/e\n")
    print(f"  frase intatta      {kept:>4}/{total}")
    print(f"  frase persa        {dropped:>4}/{total}")
    print(f"  frase SOSTITUITA   {swapped:>4}/{total}   <- la peggiore")

    print(f"\n{'lingua':>8} {'intatte':>9}")
    for lang in ("it", "en", "fr", "de", "es"):
        mine = [t for t in told if t["lang"] == lang]
        if mine:
            ok = sum(1 for t in mine if t["verdict"] == "kept")
            print(f"{lang:>8} {ok:>5}/{len(mine)}")

    broken = [t for t in told if t["verdict"] != "kept"]
    if broken:
        print("\nquello che non è sopravvissuto:")
        for t in broken[:12]:
            print(f"  [{t['verdict']:>7}] {t['phrase']!r} -> "
                  f"{' '.join(t['rewrite'].split())[:70]!r}")

    if args.dump:
        args.dump.write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in told),
            encoding="utf-8",
        )
        print(f"\n{len(told)} righe in {args.dump}")


if __name__ == "__main__":
    main()
