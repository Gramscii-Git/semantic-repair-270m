"""Phase 2's verdicts applied: every row kept, fixed or dropped, with its reason.

    cd <sdg>/server && uv run --frozen python ~/progetti/semantic-repair-270m-v23/train/revise_v23.py

Reads the phase-1 audits (`data/audit_v23.jsonl`, `data/gap_v23_audit.jsonl`) and the judge's
verdicts (`data/judged_v23.jsonl`, `data/judged_gap_v23.jsonl`), and the curated proposals
(`data/curated_v23_audit.jsonl`, `data/judged_curated_v23.jsonl`, their split fields kept), writes `data/revised_v23.jsonl`:
one record per row with `action` (keep, fix, drop), `reason`, and the pair it contributes.

The judge is trusted on new material (v22, gap and curated rows), on rows phase 1 flagged, and on
sentinels; on clean rows its fixes were measured to be mostly identical or stylistic and are ignored.

- `drop`: dropped.
- `fix`: the judge's whole corrected target replaces the row's only when it raises no phase-1 defect
  flag on the same message; otherwise the row is dropped, never kept as it was.
- a flagged row with no usable verdict: dropped.
- in the inherited corpus, a line used as the target of five or more different messages is a category line, which describes
  a request instead of restating it: the row is dropped unless the judge fixed it.
- everything else: kept as it was.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from audit_v23 import flags_of  # noqa: E402
from routing_reward import date_words  # noqa: E402

DATA = HERE.parent / "data"
DEFECTS = {"number_lost", "number_added", "date_lost", "name_lost", "name_added", "repeated_line",
           "wrong_language", "template_leak"}
SENTINEL = "NO_REQUEST"
# Families whose messages retract a value: losing it is the lesson, not a defect.
RETRACTING = {"correction", "correction_retraction"}
# Fields the curated proposals carry so their groups stay in one split.
SPLIT_FIELDS = ("row_id", "split_group_id", "reserved_split")
NEW = {"v22", "gap", "curated", "curated-correction"}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def pair(language: str, message: str, lines: list[str]) -> dict:
    return {"prompt": f"{language}: {message}\n=>\n", "completion": "\n".join(lines) or SENTINEL}


def main() -> None:
    words = date_words()
    rows = read(DATA / "audit_v23.jsonl") + read(DATA / "gap_v23_audit.jsonl") + read(DATA / "curated_v23_audit.jsonl")
    verdicts = {(r["source"], r["index"]): r["judge"]
                for name in ("judged_v23.jsonl", "judged_gap_v23.jsonl", "judged_curated_v23.jsonl")
                for r in read(DATA / name)}
    users = defaultdict(set)
    for row in rows:
        for line in row["lines"]:
            users[line.casefold()].add(row["message"].casefold())
    tally: Counter = Counter()
    out = []
    for row in rows:
        key = (row["source"], row["index"])
        defects = set(row["flags"]) & DEFECTS
        if row.get("family") in RETRACTING:
            defects -= {"number_lost", "name_lost", "date_lost"}
        # Only the inherited corpus had generic category lines; in the new families a short line like
        # "localizza Bari" rightly recurs across messages.
        category = row["source"].startswith("v19") and any(len(users[line.casefold()]) >= 5 for line in row["lines"])
        record = {"source": row["source"], "index": row["index"], "family": row.get("family", ""),
                  "language": row["language"], **{field: row[field] for field in SPLIT_FIELDS if field in row}}
        # The judge is trusted where it was measured to be: new material, rows phase 1 flagged, and
        # sentinels. On clean rows its fixes were mostly identical or stylistic, so they are ignored.
        trusted = row["source"] in NEW or bool(defects) or "no_request" in row["flags"]
        judged = verdicts.get(key) if trusted else None
        if judged is not None and judged["verdict"] == "drop":
            record.update(action="drop", reason="judge drop")
        elif judged is not None and judged["verdict"] == "fix":
            fixed = [] if [line.upper() for line in judged["fix"]] == [SENTINEL] else judged["fix"]
            fixed_defects = set(flags_of(row["message"], row["language"], fixed, words)) & DEFECTS
            if row.get("family") in RETRACTING:
                fixed_defects -= {"number_lost", "name_lost", "date_lost"}
            if fixed_defects:
                record.update(action="drop", reason="judge fix raises " + ",".join(sorted(fixed_defects)))
            else:
                record.update(action="fix", reason="judge fix", **pair(row["language"], row["message"], fixed))
        elif defects and judged is None:
            record.update(action="drop", reason="flagged, no usable verdict")
        elif category:
            record.update(action="drop", reason="category line")
        else:
            record.update(action="keep", reason="judge ok" if judged else "no defect",
                          **pair(row["language"], row["message"], row["lines"]))
        tally[(row["source"].split(":")[0] + ":" + record["action"])] += 1
        tally["reason " + record["reason"].split(" raises")[0]] += 1
        out.append(record)
    (DATA / "revised_v23.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in out),
                                            encoding="utf-8")
    print(json.dumps(dict(sorted(tally.items())), indent=1))


if __name__ == "__main__":
    main()
