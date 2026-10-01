"""The assistant-authored proposals, in the audit's shape, so the judge and the revision read them.

    cd <sdg>/server && uv run --frozen python ~/progetti/semantic-repair-270m-v23/train/curated_v23.py

Reads `data/curated/pairs.proposed.jsonl` (355 pairs, each with its `split_group_id` and
`reserved_split`: train, selection or final) and `data/curated/corrections/pairs.proposed.jsonl`
(4 corrections marked development-only, kept to selection), and writes
`data/curated_v23_audit.jsonl` with every phase-1 flag. Nothing here approves a pair: every one is
judged like any other row before it can enter a split.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from audit_v23 import flags_of  # noqa: E402
from routing_reward import date_words  # noqa: E402

DATA = HERE.parent / "data"
SENTINEL = "NO_REQUEST"


def lines_of(completion: str) -> list[str]:
    text = completion.strip()
    return [] if text.upper().rstrip(".") == SENTINEL else [line.strip() for line in text.splitlines() if line.strip()]


def main() -> None:
    words = date_words()
    out = []
    sources = [("curated", DATA / "curated" / "pairs.proposed.jsonl"),
               ("curated-correction", DATA / "curated" / "corrections" / "pairs.proposed.jsonl")]
    for source, path in sources:
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            row = json.loads(line)
            lines = lines_of(row["completion"])
            out.append({"source": source, "index": index, "family": row.get("source_family", "correction"),
                        "language": row["source_language"], "message": row["message"], "lines": lines,
                        "flags": flags_of(row["message"], row["source_language"], lines, words),
                        "row_id": row["row_id"], "split_group_id": row.get("split_group_id", row["row_id"]),
                        "reserved_split": row.get("reserved_split", "selection")})
    (DATA / "curated_v23_audit.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in out),
                                                 encoding="utf-8")
    print(len(out), "rows ->", DATA / "curated_v23_audit.jsonl")


if __name__ == "__main__":
    main()
