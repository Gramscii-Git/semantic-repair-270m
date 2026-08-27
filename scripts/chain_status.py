"""Where the chain stands, in one screen — for the morning after.

    uv run python scripts/chain_status.py

Reads what the chain and the translator left on disk (state file, event
log, chain log, the translator's output file) and what launchd says: no
model is touched, nothing is started. Safe to run at any time.
"""

import json
import os
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "runs"
LOGS = PROJECT / "logs"
POOL = 45533
ORDER = ["T", "B", "C", "Cprime", "S", "F", "D0", "D1", "D2", "D3", "H1", "G"]
MEANING = {
    "T": "translation ends, 27B released", "B": "build_v17 (per-language guard)",
    "C": "25-character check on round one's strides", "Cprime": "reward correction A tested",
    "S": "SFT v17 + gates 1 and 3", "F": "fuse + gate 2 (fires) vs v15",
    "D0": "dates precondition (engine checklist)", "D1": "dates campaign 15k",
    "D2": "SFT dates + gate", "D3": "GRPO dates + gate", "H1": "GRPO round 3 prerequisites",
    "G": "GRPO round 3 + bench + fires",
}


def pgrep(pattern: str) -> list[str]:
    out = subprocess.run(["pgrep", "-fl", pattern], capture_output=True, text=True).stdout
    return [ln for ln in out.splitlines() if "chain_status" not in ln]


def main() -> None:
    print(f"== chain status, {time.strftime('%Y-%m-%d %H:%M')}\n")

    rec = RUNS.parent / "data" / "recovered_targets.jsonl"
    n = sum(1 for _ in open(rec)) if rec.exists() else 0
    alive = pgrep("python -u pipeline/translate_targets")
    print(f"translator: {'RUNNING' if alive else 'not running'} — {n}/{POOL} rows "
          f"({n * 100 / POOL:.1f}%)")
    log = LOGS / "translate_v17_night.log"
    if log.exists():
        tail = [ln for ln in log.read_text().splitlines() if ln.strip()][-1:]
        if tail:
            print(f"  last log line: {tail[0].strip()}")

    launchd = subprocess.run(["launchctl", "list"], capture_output=True, text=True).stdout
    row = next((ln for ln in launchd.splitlines() if "it.gramscii.repair-chain" in ln), "")
    pid = row.split()[0] if row else "-"
    print(f"\nchain service: {'loaded, pid ' + pid if row else 'NOT loaded'}"
          f"{' (running)' if pid not in ('-', '') else ' (not running: exited or waiting for launchd)'}")

    state_path = RUNS / "chain_state.json"
    if state_path.exists():
        phases = json.loads(state_path.read_text())["phases"]
        print("\nphases:")
        for name in ORDER:
            p = phases.get(name, {"status": "pending", "attempts": 0, "gate": ""})
            mark = {"passed": "OK  ", "held": "HOLD", "skipped": "skip", "pending": "    "}[p["status"]]
            gate = (p.get("gate") or "").replace("\n", " ")
            print(f"  {mark} {name:<7} {MEANING[name]:<44} attempts {p.get('attempts', 0)}"
                  + (f"  · {gate[:90]}" if gate else ""))
        held = [k for k, v in phases.items() if v.get("status") == "held"]
        if held:
            print(f"\nHELD at {held[0]}: after the correction run "
                  f"`uv run python scripts/chain.py --release {held[0]}`")
    else:
        print("\nno state file yet: the chain has not started a phase")

    events = RUNS / "chain_events.jsonl"
    if events.exists():
        rows = [json.loads(ln) for ln in events.read_text().splitlines() if ln.strip()]
        print(f"\nlast alerts ({len(rows)} total):")
        for r in rows[-8:]:
            print(f"  {r['time']}  {r['title']}: {r['msg'][:110]}")
    else:
        print("\nno alerts yet")

    report = RUNS / "chain_report.md"
    if report.exists():
        print(f"\nreport ({report}):")
        for ln in report.read_text().splitlines()[:12]:
            print(f"  {ln}")

    chain_log = LOGS / "chain.log"
    if chain_log.exists():
        lines = [ln for ln in chain_log.read_text().splitlines() if ln.strip()]
        print("\nchain log, last 4 lines:")
        for ln in lines[-4:]:
            print(f"  {ln}")


if __name__ == "__main__":
    main()
