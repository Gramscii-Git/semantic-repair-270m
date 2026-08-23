"""Puts back the rows the judge threw away for the behaviour round two wants.

    python pipeline/readmit.py --in data/all_judged.jsonl --out data/all_judged_v3.jsonl

Round one wanted every rewrite in English and the judge enforced it, so a
question asked in German whose rewrite came back in German was marked
Language and dropped. Round two wants exactly that rewrite. Those rows are
not missing data to be generated: they are collected, judged, and sitting
in the file under a verdict written against a rule that has since changed.

Two corrections, both decided by measurement rather than by a model.

The first re-admits a rejected row when its rewrite is in the same language
as the message it rewrites. Nothing else about the row is touched and no
other reject reason is reopened: Coverage, Form and Fidelity were judged
against rules round two keeps.

The second fixes the language label. It is wrong on rows whose text is
plainly another language, and it is not cosmetic: training "answer in the
question's language" against a label that says English for a Spanish
sentence teaches the opposite of the lesson. The label is replaced by what
the detector reads in the text, which is the same detector the engine uses
at run time, so the training data and the running system agree on what
language a message is in.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
sys.path.insert(0, str(SDG / "server"))

from sdg.language import language_of  # noqa: E402

NAME = {"en": "English", "it": "Italian", "fr": "French",
        "de": "German", "es": "Spanish"}
CODE = {v: k for k, v in NAME.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="source", default="data/all_judged.jsonl")
    ap.add_argument("--out", default="data/all_judged_v3.jsonl")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.source).read_text(
        encoding="utf-8"
    ).splitlines() if line]

    readmitted = relabelled = 0
    reasons = collections.Counter()
    for row in rows:
        seen = CODE.get(language_of(row["message"], "English"))
        if seen and seen != row["lang"]:
            row["lang_declared"] = row["lang"]
            row["lang"] = seen
            relabelled += 1

        if row["verdict"] == "ACCEPT":
            continue
        reason = str(row.get("reason", ""))
        if not reason.startswith("Language") or not row.get("requests"):
            reasons[reason.split("(")[0].strip() or "(none)"] += 1
            continue
        # The rewrite's own language against the message's, both read by
        # the engine's detector. Same means the row is the behaviour round
        # two is being trained toward, and the verdict was written against
        # a rule that no longer holds.
        wants = NAME.get(row["lang"], "English")
        if language_of(" ".join(row["requests"]), "English") == wants:
            row["verdict"] = "ACCEPT"
            row["reason"] = ""
            row["readmitted"] = "same language as the question"
            readmitted += 1
        else:
            reasons["Language, rewrite in a third language"] += 1

    out = Path(args.out)
    out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    accepted = sum(1 for r in rows if r["verdict"] == "ACCEPT")
    print(f"{len(rows)} rows read from {args.source}")
    print(f"  {relabelled} language labels corrected from the text itself")
    print(f"  {readmitted} rows re-admitted: rewrite in the question's language")
    print(f"  accepted now {accepted} ({100 * accepted / len(rows):.1f}%)")
    print(f"\nstill rejected, by reason:")
    for reason, n in reasons.most_common(8):
        print(f"  {n:>5}  {reason}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
