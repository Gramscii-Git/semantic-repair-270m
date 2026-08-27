"""The dates seat's acceptance gates, measured exactly as pre-registered.

    # one checkpoint:
    cd train && uv run --with "mlx-lm==0.31.3" python gate_dates_forms.py \
        --adapters ../runs/gemma3-270m-dates-v1/<checkpoint>

    # every checkpoint of a run, SFT or GRPO, plus the model it started from:
    cd train && uv run --with "mlx-lm==0.31.3" python gate_dates_forms.py \
        --run-dir ../runs/grpo-dates-v1 [--model model-dates-v1]

Loads train/data_dates/test.jsonl (held out by stable hash, never
trained on), generates every answer greedily — a gate number is a fact,
not a sample — and prints the four gates from PLAN-SFT-DATES.md:

1. invention rate on none-gold rows (nothing + trap families): answers
   other than `none`, gate <= 2%;
2. ambiguity discipline: `ambiguous` answered on ambiguous-gold >= 90%,
   and `ambiguous` on date-gold <= 5%;
3. exact form accuracy >= 90% overall AND >= 85% per language — the
   per-language table is the gate, one total lies;
4. any gate failed = the candidate is out, whatever the others say.

With `--run-dir`, the checkpoint rule pre-registered for GRPO applies on
top: among the checkpoints that pass every gate, the highest accuracy
wins, and none wins unless it beats the no-adapter row — a GRPO that did
not improve on its SFT is not served for having run.
"""

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
from languages import LANGUAGES  # noqa: E402


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if (path.parent / "PARTIAL").exists():
        raise SystemExit("test set comes from a PARTIAL build: rebuild "
                         "complete before measuring anything.")
    return rows


def first_line(out: str) -> str:
    """The answer as the seat and the GRPO reward read it: anything past a
    `\\n=>` marker discarded (the model opening a new pseudo-turn in its
    own trained format), then the first non-empty line. The same reading
    as `exact_match_line` in mlx-finetune-pipeline/rewards.py, on purpose:
    a gate and a reward that read one string two ways cannot agree."""
    head = (out or "").split("\n=>")[0]
    lines = [ln.strip() for ln in head.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def answers(model, tokenizer, rows: list[dict]) -> list[str]:
    """One greedy answer per row."""
    sampler = make_sampler(temp=0.0)
    said = []
    for row in rows:
        out = generate(model, tokenizer, prompt=row["prompt"],
                       max_tokens=12, sampler=sampler, verbose=False)
        said.append(first_line(out))
    return said


def measure(rows: list[dict], answered: list[str]) -> dict:
    """The four gates on one set of answers, as numbers and as verdicts."""
    total = Counter()
    right = Counter()
    invented = flagged_none = 0
    amb_right = amb_total = amb_on_date = date_total = 0
    for row, said in zip(rows, answered):
        lang, gold = row["lang"], row["form"]
        total[lang] += 1
        if said == gold:
            right[lang] += 1
        if gold == "none":
            flagged_none += 1
            if said != "none":
                invented += 1
        if gold == "ambiguous":
            amb_total += 1
            amb_right += said == "ambiguous"
        if gold == "date":
            date_total += 1
            amb_on_date += said == "ambiguous"

    invention = invented / max(1, flagged_none)
    discipline = amb_right / max(1, amb_total)
    hedging = amb_on_date / max(1, date_total)
    overall = sum(right.values()) / max(1, sum(total.values()))
    per_language = {lg: right[lg] / max(1, total[lg]) for lg in LANGUAGES
                    if total[lg]}
    verdicts = {
        "invention <= 2%": invention <= 0.02,
        "ambiguous >= 90%": discipline >= 0.90,
        "ambiguous-on-date <= 5%": hedging <= 0.05,
        "accuracy >= 90%": overall >= 0.90,
        "every language >= 85%": all(v >= 0.85 for v in per_language.values()),
    }
    return {
        "invention": invention, "invented": invented, "none_rows": flagged_none,
        "discipline": discipline, "amb_right": amb_right, "amb_total": amb_total,
        "hedging": hedging, "amb_on_date": amb_on_date, "date_total": date_total,
        "accuracy": overall, "per_language": per_language,
        "right": right, "total": total, "verdicts": verdicts,
        "failed": [name for name, ok in verdicts.items() if not ok],
    }


def report(m: dict, rows: int) -> None:
    print(f"test rows {rows}")
    print(f"1. invention on none-gold: {m['invention']:.1%} "
          f"({m['invented']}/{m['none_rows']})")
    print(f"2. ambiguous answered on ambiguous-gold: {m['discipline']:.1%} "
          f"({m['amb_right']}/{m['amb_total']}); ambiguous on date-gold: "
          f"{m['hedging']:.1%} ({m['amb_on_date']}/{m['date_total']})")
    print(f"3. exact form accuracy: {m['accuracy']:.1%}")
    for lg, v in sorted(m["per_language"].items()):
        print(f"   {lg}: {v:.1%} ({m['right'][lg]}/{m['total'][lg]})")
    failed = m["failed"]
    print(f"\nVERDICT: {'PASS' if not failed else 'FAIL — ' + ', '.join(failed)}")


def checkpoints(run_dir: Path, staging: Path) -> list[tuple[str, Path]]:
    """(label, directory) per checkpoint, oldest first, so a table reads
    as the run went.

    Two layouts exist. GRPO runs write one DIRECTORY per stride
    (step000200/, best/, final/), each with its own adapter_config.json:
    loadable as they are. SFT runs write flat numbered FILES next to one
    adapter_config.json, and `mlx_lm.load` wants a directory holding
    `adapters.safetensors` + `adapter_config.json` — so each file is staged
    under `staging` as a directory of two symlinks. Links, not copies, and
    never into the run itself: pick_checkpoint.py stages by overwriting
    the run's final weights, which a gate must not do."""
    dirs = sorted(p for p in run_dir.iterdir()
                  if p.is_dir() and (p / "adapter_config.json").exists())
    if dirs:
        return [(p.name, p) for p in dirs]
    config = run_dir / "adapter_config.json"
    if not config.exists():
        return []
    files = sorted(run_dir.glob("0*_adapters.safetensors"))
    final = run_dir / "adapters.safetensors"
    if final.exists():
        files.append(final)
    staged = []
    for f in files:
        d = staging / f.stem
        d.mkdir(parents=True, exist_ok=True)
        for link, target in ((d / "adapters.safetensors", f),
                             (d / "adapter_config.json", config)):
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(target.resolve())
        staged.append(("final" if f == final else f.stem, d))
    return staged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "model"))
    ap.add_argument("--adapters", default=None)
    ap.add_argument("--run-dir", default=None,
                    help="grade every checkpoint in this run directory")
    ap.add_argument("--test",
                    default=str(HERE / "data_dates" / "test.jsonl"))
    args = ap.parse_args()
    rows = read_rows(Path(args.test))

    if not args.run_dir:
        model, tokenizer = load(args.model, adapter_path=args.adapters)
        m = measure(rows, answers(model, tokenizer, rows))
        report(m, len(rows))
        sys.exit(0 if not m["failed"] else 1)

    run_dir = Path(args.run_dir)
    with tempfile.TemporaryDirectory(prefix="gate_dates_") as tmp:
        found = checkpoints(run_dir, Path(tmp))
        if not found:
            raise SystemExit(f"no checkpoints under {run_dir}")
        grade_run(args, rows, found)


def grade_run(args, rows: list[dict], found: list[tuple[str, Path]]) -> None:
    table = []
    for label, adapters in [("no adapter", None)] + found:
        model, tokenizer = load(args.model, adapter_path=None if adapters is None
                                else str(adapters))
        m = measure(rows, answers(model, tokenizer, rows))
        table.append((label, m))
        print(f"  {label:<22} acc {m['accuracy']:6.1%}  invent {m['invention']:5.1%}  "
              f"amb {m['discipline']:5.1%}  hedge {m['hedging']:5.1%}  "
              f"min-lang {min(m['per_language'].values()):5.1%}  "
              f"{'PASS' if not m['failed'] else 'FAIL: ' + ', '.join(m['failed'])}")

    # The rule, pre-registered: passes every gate, beats the row it started
    # from, highest accuracy among those. Nothing else is looked at.
    base = table[0][1]["accuracy"]
    passing = [(label, m) for label, m in table[1:]
               if not m["failed"] and m["accuracy"] > base]
    if not passing:
        print(f"\nWINNER: none — no checkpoint passes every gate AND beats "
              f"the no-adapter accuracy of {base:.1%}")
        sys.exit(1)
    label, m = max(passing, key=lambda pair: pair[1]["accuracy"])
    print(f"\nWINNER: {label} at {m['accuracy']:.1%} "
          f"(no adapter {base:.1%})")


if __name__ == "__main__":
    main()
