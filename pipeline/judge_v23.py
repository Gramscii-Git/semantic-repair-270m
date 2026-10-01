"""Phase 2 of v23: the 35B judges the rows phase 1 cannot clear by rule.

    python pipeline/judge_v23.py --model-url http://127.0.0.1:8030 [--workers 4] [--sample 2000]

Judged: every NO_REQUEST row, every multi-line row, every row with a phase-1 flag, every v22 row,
and `--sample` other rows drawn with a fixed seed, whose verdicts estimate the error rate of the
rows nobody judged. Greedy, thinking off. Written as they arrive to `data/judged_v23.jsonl`, keyed
by source and index, so a stopped run resumes where it was.
"""
import argparse
import asyncio
import json
import random
import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
# Sources judged whole, flagged or not: new material nobody has checked yet.
ALWAYS = {"v22", "gap", "curated", "curated-correction"}
AUDIT = ROOT / "data" / "audit_v23.jsonl"
OUT = ROOT / "data" / "judged_v23.jsonl"
PROMPT = ROOT / "prompts" / "judge_v23.md"
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0,
            "repeat_penalty": 1.0, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}}
FIELD = re.compile(r"^(ASKS|LINES|MISSING|CONSTRAINTS|VERDICT):\s*(.*)$", re.M)


def parse(text: str) -> dict | None:
    """The judge's fixed lines, or None when the answer breaks the shape."""
    fields = {key.lower(): value.strip() for key, value in FIELD.findall(text)}
    if set(fields) != {"asks", "lines", "missing", "constraints", "verdict"}:
        return None
    verdict = fields["verdict"].lower().split()[0].strip(".") if fields["verdict"] else ""
    if verdict not in {"ok", "fix", "drop"}:
        return None
    fields["verdict"] = verdict
    fix = []
    if "FIX:" in text:
        # The first item may sit on the FIX line itself.
        tail = text.split("FIX:", 1)[1]
        fix = [line.strip()[2:].strip() for line in tail.splitlines() if line.strip().startswith("- ")]
    if verdict == "fix" and not fix:
        return None
    fields["fix"] = fix
    return fields


def queue(sample: int, audit: Path) -> list[dict]:
    rows = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    def rank(row: dict) -> int:
        """v22 rows first, then rule-flagged defects, then sentinels, then multi-line rows."""
        if row["source"] in ALWAYS:
            return 0
        if set(row["flags"]) - {"multi", "no_request"}:
            return 1
        return 2 if "no_request" in row["flags"] else 4
    chosen = sorted((row for row in rows if row["flags"] or row["source"] in ALWAYS), key=rank)
    rest = [row for row in rows if not row["flags"] and row["source"] not in ALWAYS]
    random.Random(23).shuffle(rest)
    for row in rest[:sample]:
        row["sampled"] = True
    for row in rest[:sample]:
        row["rank"] = 3
    ordered = [row for row in chosen if rank(row) < 4] + rest[:sample] + [row for row in chosen if rank(row) == 4]
    return ordered


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-url", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audit", type=Path, default=AUDIT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    done = set()
    if args.out.exists():
        done = {(r["source"], r["index"]) for r in map(json.loads, args.out.read_text(encoding="utf-8").splitlines())}
    todo = [row for row in queue(args.sample, args.audit) if (row["source"], row["index"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} judged, {len(todo)} to go", flush=True)
    template = PROMPT.read_text(encoding="utf-8")
    pending: asyncio.Queue = asyncio.Queue()
    for row in todo:
        pending.put_nowait(row)
    written = 0
    lock = asyncio.Lock()

    async def work(client: httpx.AsyncClient, sink) -> None:
        nonlocal written
        while not pending.empty():
            row = pending.get_nowait()
            target = "\n".join(row["lines"]) or "NO_REQUEST"
            content = (template.replace("{language}", row["language"])
                       .replace("{message}", row["message"]).replace("{target}", target))
            judged = None
            for _ in range(2):
                try:
                    response = await client.post("/v1/chat/completions", json={
                        "model": "m", "messages": [{"role": "user", "content": content}], **SAMPLING})
                    response.raise_for_status()
                except httpx.HTTPError as error:
                    print(f"  {row['source']}:{row['index']}: {error}", flush=True)
                    continue
                judged = parse(response.json()["choices"][0]["message"]["content"] or "")
                if judged is not None:
                    break
            record = {"source": row["source"], "index": row["index"], "sampled": row.get("sampled", False),
                      "flags": row["flags"], "judge": judged}
            async with lock:
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
                written += 1
                if written % 500 == 0:
                    print(f"  {written}/{len(todo)}", flush=True)

    with args.out.open("a", encoding="utf-8") as sink:
        async with httpx.AsyncClient(base_url=args.model_url, timeout=600) as client:
            await asyncio.gather(*(work(client, sink) for _ in range(args.workers)))
    print(f"{written} judged -> {args.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
