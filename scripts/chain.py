"""The chain of PLAN-CHAIN.md, walked unattended.

    nohup uv run python scripts/chain.py --wait-for-translation >> logs/chain.log 2>&1 &

Each phase: precondition → command → gate read from the command's own
output → pre-registered correction. Three attempts at most per phase;
the third failure writes runs/chain_report.md and exits 2. State lives
in runs/chain_state.json and the next launch resumes at the first phase
not passed. Services are probed with real work, never /health. The
chain never switches what the engine serves.

While the translator is running the chain does nothing but wait: no
model is loaded, nothing touches the GPU. The first heavy phase starts
only after the translation has ended and the 27B has been stopped.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SDG = Path.home() / "progetti" / "semantic-deterministic-graph"
PIPELINE = Path.home() / "progetti" / "mlx-finetune-pipeline"
RUNS = PROJECT / "runs"
LOGS = PROJECT / "logs"
STATE = RUNS / "chain_state.json"
REPORT = RUNS / "chain_report.md"

MAX_ATTEMPTS = 3
POLL_SECONDS = 1800
MLX = ["uv", "run", "--with", "mlx-lm==0.31.3"]

# Pre-registered thresholds (PLAN-SFT-v17.md, PLAN-SFT-DATES.md,
# PREREGISTRAZIONE-grpo-v15.md). Numbers, never adjectives.
POOL_EMPTY = re.compile(r"^pool: 0 rows to translate")
THRESHOLD = re.compile(r"^THRESHOLD: (HOLE|CLEAR|NONE)")
VERDICT_PASS = re.compile(r"^VERDICT: PASS")
WINNER = re.compile(r"^WINNER: (\S+)")
FIRES_REP = re.compile(r"rep (\d+): labelled (\d+): exact (\d+)\s+safe (\d+)\s+"
                       r"abstain (\d+)\s+harm (\d+)\s+\| none: abstain (\d+)\s+harm (\d+)")
FIRES_DETERMINISTIC = re.compile(r"^deterministic across reps: True")
BENCH_ROW = re.compile(r"^\s+(\S.*?)\s+exact\s+(\d+)\s+safe\s+(\d+)\s+astiene\s+(\d+)\s+"
                       r"SBAGLIA\s+(\d+)\s+lingua\s+(\d+)\s+data\s+(\d+)\s+"
                       r"copia\s+\d+\s+\(di cui exact\s+\d+\)\s+multi\s+(\d+)/(\d+)")


# --- state, logging, report -------------------------------------------------

def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def say(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def notify(title: str, msg: str) -> None:
    """A macOS banner, best effort: the report file is the record, this is
    the tap on the shoulder. Never raises — a notification that cannot be
    shown must not stop a chain that can continue."""
    try:
        RUNS.mkdir(parents=True, exist_ok=True)
        with open(RUNS / "chain_events.jsonl", "a", encoding="utf-8") as events:
            events.write(json.dumps({"time": now(), "title": title, "msg": msg},
                                    ensure_ascii=False) + "\n")
    except Exception:
        pass
    try:
        safe = msg.replace('"', "'")[:200]
        subprocess.run(["osascript", "-e",
                        f'display notification "{safe}" with title "{title}" sound name "Glass"'],
                       timeout=10, capture_output=True)
    except Exception:
        pass


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"phases": {}}


def save_state(state: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    os.replace(tmp, STATE)


def phase_state(state: dict, name: str) -> dict:
    return state["phases"].setdefault(name, {"attempts": 0, "status": "pending",
                                             "gate": "", "log": ""})


class Hold(Exception):
    """The chain stops here, on purpose, with a reason a person reads."""


class Skip(Exception):
    """A branch whose precondition is not met: noted, not held."""


def write_report(phase: str, reason: str, state: dict) -> None:
    lines = [f"# chain report — {now()}", "", f"held at phase **{phase}**", "",
             reason, "", "## phases", ""]
    for name, p in state["phases"].items():
        lines.append(f"- {name}: {p['status']} after {p['attempts']} attempt(s)"
                     + (f" — gate: `{p['gate']}`" if p["gate"] else ""))
    REPORT.write_text("\n".join(lines) + "\n")
    say(f"HOLD at {phase}: {reason} — report in {REPORT}")
    notify(f"repair chain: HOLD at {phase}", reason)


def wait_for_release(state: dict, name: str) -> None:
    """Under launchd the chain must not exit on a hold — a restarted process
    would hold again at once, forever. It waits instead, re-reading the
    state file every ten minutes, until `chain.py --release <phase>` has
    set the phase back to pending."""
    say(f"waiting for `scripts/chain.py --release {name}` after the correction")
    while True:
        time.sleep(600)
        fresh = load_state()
        if fresh["phases"].get(name, {}).get("status") != "held":
            state.clear()
            state.update(fresh)
            say(f"phase {name} released — resuming")
            return


# --- running things ----------------------------------------------------------

def run(cmd: list[str], phase: str, cwd: Path = PROJECT, env: dict | None = None,
        timeout: int | None = None) -> tuple[int, str]:
    """A subprocess whose output is tee'd to logs/chain_<phase>.log and
    returned whole, so a gate is read from what the command actually said."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"chain_{phase}.log"
    say(f"[{phase}] $ {' '.join(cmd)}")
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    out_lines = []
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== {now()} $ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=full_env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                out_lines.append(line.rstrip("\n"))
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = -9
    return code, "\n".join(out_lines)


def post_json(url: str, body: dict, timeout: int = 60) -> dict | None:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def completion_answers(port: int) -> bool:
    """A real completion, not /health: an orphaned server answers 200 and
    times out on the first real call."""
    got = post_json(f"http://127.0.0.1:{port}/v1/chat/completions",
                    {"model": "m", "max_tokens": 4,
                     "messages": [{"role": "user", "content": "ok"}]}, timeout=120)
    return bool(got and got.get("choices"))


def embedder_answers() -> bool:
    got = post_json("http://127.0.0.1:9201/v1/embeddings",
                    {"input": "probe", "model": "embeddinggemma"}, timeout=60)
    return bool(got and got.get("data"))


def listening(port: int) -> list[int]:
    out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                         capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def kill_port(port: int) -> None:
    for pid in listening(port):
        os.kill(pid, signal.SIGTERM)
    for _ in range(20):
        if not listening(port):
            return
        time.sleep(1)


def translator_running() -> bool:
    out = subprocess.run(["pgrep", "-f", "python -u pipeline/translate_targets"],
                         capture_output=True, text=True).stdout
    return bool(out.strip())


def wait_for(check, what: str, seconds: int, step: int = 5) -> bool:
    for _ in range(0, seconds, step):
        if check():
            return True
        time.sleep(step)
    say(f"waited {seconds}s for {what}: not there")
    return False


def start_27b() -> bool:
    subprocess.run(["launchctl", "kickstart", f"gui/{os.getuid()}/it.gramscii.models.qwen38-27b"])
    return wait_for(lambda: completion_answers(8021), "the 27B on :8021", 600, 10)


def stop_27b() -> None:
    kill_port(8021)


def ensure_embedder() -> bool:
    if embedder_answers():
        return True
    say("embedder :9201 silent — starting the SDG server (server/run.sh)")
    subprocess.Popen(["bash", str(SDG / "server" / "run.sh")], cwd=str(SDG / "server"),
                     stdout=open(LOGS / "chain_sdg_server.log", "a"),
                     stderr=subprocess.STDOUT)
    return wait_for(embedder_answers, "the embedder on :9201", 900, 15)


def gpu_free_of_the_27b() -> None:
    if listening(8021):
        stop_27b()


# --- phases --------------------------------------------------------------------

def phase_T(state: dict) -> str:
    """The translation ends. Waits while the translator runs; when it is
    not running, relaunches it: `pool: 0 rows` is the end, anything else
    is a death to correct (start the 27B, relaunch in the background)."""
    while True:
        if translator_running():
            say("translator running — waiting (no GPU touched by the chain)")
            time.sleep(POLL_SECONDS)
            continue
        code, out = run(["uv", "run", "--with", "py3langid", "--with", "httpx", "python",
                         "pipeline/translate_targets.py", "--limit", "1"], "T",
                        timeout=900)
        pool = [ln for ln in out.splitlines() if ln.startswith("pool:")]
        if pool and POOL_EMPTY.match(pool[0]):
            stop_27b()
            return pool[0]
        # Rows remain and the translator is not running: a death. The
        # probe-run above translated at most one batch; the real relaunch
        # runs detached and the chain goes back to waiting. Deaths are
        # counted on their own key: `attempts` counts launches of this
        # phase, and under launchd a restart of the chain is not a death.
        p = phase_state(state, "T")
        p["deaths"] = p.get("deaths", 0) + 1
        save_state(state)
        if p["deaths"] >= MAX_ATTEMPTS:
            raise Hold(f"the translator died {p['deaths']} times; last output: "
                       f"{out[-400:]}")
        say(f"translator not running with rows left (death {p['deaths']}): relaunching")
        if not completion_answers(8021) and not start_27b():
            raise Hold("the 27B does not answer real work after kickstart")
        with open(LOGS / "translate_v17_night.log", "a") as log:
            subprocess.Popen(["uv", "run", "--with", "py3langid", "--with", "httpx", "python",
                              "-u", "pipeline/translate_targets.py", "--workers", "4"],
                             cwd=str(PROJECT), stdout=log, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONUNBUFFERED": "1"})
        time.sleep(120)


def phase_B(state: dict) -> str:
    code, out = run(["uv", "run", "--with", "py3langid", "python", "train/build_v17.py"], "B")
    data = PROJECT / "train" / "data_v17"
    if code == 0 and (data / "iters.txt").exists() and not (data / "PARTIAL").exists():
        return f"iters {(data / 'iters.txt').read_text().strip()}"
    raise Hold(f"build_v17 refused (exit {code}); its table:\n{out[-1200:]}")


def phase_C(state: dict) -> str:
    gpu_free_of_the_27b()
    if not ensure_embedder():
        raise Hold("no embedder on :9201 and the SDG server did not bring one up")
    dump = RUNS / "dump_grpo-epoch.jsonl"
    code, _ = run(MLX + ["--with", "python-dotenv", "--with", "py3langid", "--with", "pydantic", "--with", "pydantic-settings", "--with", "pyyaml", "--with", "httpx", "--with", "numpy", "python", "score_on_env.py",
                         "--adapters", "../runs/grpo-epoch", "--model", "model-sft-12000",
                         "--every", "2", "--tasks", "../data/dev_tasks_v13.jsonl",
                         "--sample", "300", "--seed", "0", "--dump", str(dump)],
                  "C", cwd=PROJECT / "train")
    if code != 0 or not dump.exists():
        raise RuntimeError(f"score_on_env failed (exit {code})")
    code, out = run(["uv", "run", "python", "train/check_language_threshold.py",
                     "--dump", str(dump)], "C")
    line = next((ln for ln in out.splitlines() if THRESHOLD.match(ln)), "")
    if not line:
        raise RuntimeError("no THRESHOLD line")
    return line


def phase_Cprime(state: dict) -> str:
    verdict = THRESHOLD.match(phase_state(state, "C")["gate"]).group(1)
    if verdict == "CLEAR":
        # The human decision this branch holds for was taken on 2026-08-27:
        # keep language_penalty 1.0 and KL 0.05 — the v17 SFT on the new
        # multilingual set is the language fix, and G's checkpoint rule
        # refuses any stride whose lingua worsens. Correction A stays in
        # the reward regardless, as pre-registered.
        raise Skip("branch CLEAR: decided to keep the reward's weight and KL as configured")
    if verdict != "HOLE":
        raise Hold(f"threshold check said {verdict}: no correction is pre-registered "
                   f"for this branch; a person decides the reward's weight or KL")
    tests = (PIPELINE / "tests" / "test_rewards.py").read_text()
    if "test_language_penalty_fires_per_line" not in tests:
        raise Hold("branch HOLE: correction A (the reward reads language per line, "
                   "as the bench does, no length guard) is not written yet — "
                   "write it in rewards.routing with test "
                   "test_language_penalty_fires_per_line, then relaunch")
    code, out = run(["uv", "run", "--with", "pytest", "--with", "mlx-lm==0.31.3",
                     "--with", "py3langid", "--with", "pyyaml", "python", "-m",
                     "pytest", "-q", "tests"], "Cprime", cwd=PIPELINE)
    if code != 0:
        raise Hold("correction A does not pass the pipeline's own tests")
    return out.splitlines()[-1]


def phase_S(state: dict) -> str:
    gpu_free_of_the_27b()
    iters = (PROJECT / "train" / "data_v17" / "iters.txt").read_text().strip()
    cfg = PROJECT / "train" / "config_v17.yaml"
    cfg.write_text(re.sub(r"^iters: .*$", f"iters: {iters}", cfg.read_text(), flags=re.M))
    run_dir = RUNS / "gemma3-270m-v17"
    # A run that already reached its last iteration is not trained again:
    # a gate failing below must not cost the hours the weights took.
    trained = run_dir / "trained.txt"
    if trained.exists() and trained.read_text().strip() == iters:
        say(f"S: {run_dir.name} already holds {iters} iterations — straight to the gates")
    else:
        if run_dir.exists():
            run_dir.rename(RUNS / f"gemma3-270m-v17.old-{int(time.time())}")
        code, _ = run(MLX + ["python", "-m", "mlx_lm", "lora", "-c", "train/config_v17.yaml"], "S")
        if code != 0:
            raise RuntimeError(f"mlx_lm lora exited {code}")
        trained.write_text(iters)
    # Saving every 200 iterations leaves ~96 candidates: judging each on
    # the whole split is a day of greedy generation for a precision the
    # split cannot carry. A coarse sweep finds the plateau, the whole
    # split decides among its best.
    picked = run_dir / "winner.txt"
    if picked.exists():
        winner = f"winner: {picked.read_text().strip()}"
        say(f"S: {winner} — already chosen and staged")
    else:
        code, out = run(MLX + ["python", "pick_checkpoint.py", "--adapters", "../runs/gemma3-270m-v17",
                               "--test", "data_v17/test.jsonl",
                               "--limit", "250", "--stride", "8", "--finalists", "3",
                               "--gate", " ".join(MLX + ["--with", "py3langid", "python",
                                                         "bench_pairs_probe.py", "--adapters",
                                                         "../runs/gemma3-270m-v17"])],
                        "S", cwd=PROJECT / "train")
        if code != 0:
            raise RuntimeError(f"pick_checkpoint exited {code}")
        winner = next((ln for ln in out.splitlines() if ln.startswith("winner:")), "winner: ?")
        picked.write_text(winner[len("winner:"):].strip())
    code, out = run(MLX + ["--with", "py3langid", "python", "bench_pairs_probe.py",
                           "--adapters", "../runs/gemma3-270m-v17"], "S", cwd=PROJECT / "train")
    gates = [ln for ln in out.splitlines() if ln.startswith(("GATE1:", "GATE3:", "VERDICT:"))]
    if not any(VERDICT_PASS.match(ln) for ln in gates):
        raise Hold(f"SFT v17 fails gates 1/3 — no retraining is pre-registered; "
                   f"v15 stays. {winner}; " + " | ".join(gates))
    return f"{winner}; " + " | ".join(gates)


def fires(gguf: Path, label: str) -> dict:
    """The fires bench against a served GGUF, from server/. Returns the
    first rep's counts and whether the reps agreed."""
    if listening(9200):
        raise Hold(":9200 is taken — the engine's own repair server or a stale one; "
                   "the bench must own that port")
    server = subprocess.Popen(["llama-server", "-m", str(gguf), "--host", "127.0.0.1",
                               "--port", "9200", "-a", "semantic-repair-270m",
                               "-ngl", "99", "-c", "2048", "--jinja",
                               "--chat-template-kwargs", '{"enable_thinking":false}'],
                              stdout=open(LOGS / f"chain_fires_{label}_server.log", "a"),
                              stderr=subprocess.STDOUT)
    try:
        if not wait_for(lambda: completion_answers(9200), f"{label} on :9200", 300, 5):
            raise RuntimeError(f"{label} never answered on :9200")
        code, out = run(["uv", "run", "python", "../bench/repair_fires.py", "--reps", "2",
                         "--dump", str(RUNS / f"fires_{label}.jsonl")], "F",
                        cwd=SDG / "server")
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
    reps = [FIRES_REP.search(ln) for ln in out.splitlines()]
    reps = [m for m in reps if m]
    if not reps:
        raise RuntimeError(f"fires bench printed no rep line for {label}")
    m = reps[0]
    return {"labelled": int(m.group(2)), "exact": int(m.group(3)), "safe": int(m.group(4)),
            "abstain": int(m.group(5)), "harm": int(m.group(6)),
            "none_abstain": int(m.group(7)), "none_harm": int(m.group(8)),
            "deterministic": any(FIRES_DETERMINISTIC.match(ln) for ln in out.splitlines())}


def phase_F(state: dict) -> str:
    gpu_free_of_the_27b()
    if not ensure_embedder():
        raise Hold("no embedder on :9201 for the fires bench")
    staged = RUNS / "gemma3-270m-v17"
    if not (staged / "adapters.safetensors").exists():
        raise RuntimeError("no staged winner in runs/gemma3-270m-v17")
    if not (PROJECT / "train" / "model-v17").exists():
        code, _ = run(MLX + ["python", "-m", "mlx_lm", "fuse", "--model", "train/model",
                             "--adapter-path", str(staged), "--save-path", "train/model-v17"], "F")
        if code != 0:
            raise RuntimeError(f"mlx_lm fuse exited {code}")
    gguf = SDG / "runtime" / "models" / "sft-v17-q8_0.gguf"
    if not gguf.exists():
        code, _ = run([str(SDG / "scripts" / "fuse-repair-model"), str(staged),
                       "--name", "sft-v17"], "F", cwd=SDG)
        if code != 0 or not gguf.exists():
            raise RuntimeError(f"fuse-repair-model exited {code}")
    cand = fires(gguf, "v17")
    base = fires(SDG / "runtime" / "models" / "sft-v15-q8_0.gguf", "v15_same_session")
    covered = lambda r: r["exact"] + r["safe"]
    checks = {
        "harm 0 (labelled)": cand["harm"] == 0,
        "harm 0 (none)": cand["none_harm"] == 0,
        "covered >= v15": covered(cand) >= covered(base),
        "abstain <= v15": cand["abstain"] <= base["abstain"],
        "deterministic": cand["deterministic"],
    }
    summary = (f"v17 exact {cand['exact']} safe {cand['safe']} abstain {cand['abstain']} "
               f"harm {cand['harm']}/{cand['none_harm']} | v15 exact {base['exact']} "
               f"safe {base['safe']} abstain {base['abstain']} harm {base['harm']}/{base['none_harm']}")
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise Hold(f"SFT v17 fails gate 2 ({', '.join(failed)}): {summary}")
    return summary


def served_bars_from_workspaces() -> dict:
    """The bars as the workspaces declare them, read without the engine:
    the two numbers per language the config must match."""
    out = {}
    for language, code in (("English", "en"), ("Italian", "it")):
        text = (SDG / "workspace" / code / "workspace.md").read_text()
        got = {}
        for key in ("confident_margin", "confident_floor"):
            m = re.search(rf"^{key}:\s*([0-9.]+)", text, flags=re.M)
            got[key] = float(m.group(1)) if m else 0.0
        out[language] = got
    return out


def phase_H1(state: dict) -> str:
    rewards = (PIPELINE / "rewards.py").read_text()
    config = (PIPELINE / "configs" / "config_grpo_v17.yaml").read_text()
    missing = []
    if "def date_verdict" not in rewards:
        missing.append("the `data` verdict in rewards.routing")
    if "confident_floor" not in rewards:
        missing.append("the served bars (confident_floor + margins) in rewards.routing")
    if "date_penalty: 1.0" not in config:
        missing.append("date_penalty in config_grpo_v17.yaml")
    # The config's bars must be the workspaces' bars, number for number:
    # a reward judging by yesterday's calibration is not the served rule.
    served = served_bars_from_workspaces()
    for language, want in served.items():
        m = re.search(rf"^\s+{language}:\s*\{{confident_margin:\s*([0-9.]+),\s*confident_floor:\s*([0-9.]+)\}}",
                      config, flags=re.M)
        if not m or (float(m.group(1)), float(m.group(2))) != (want["confident_margin"], want["confident_floor"]):
            missing.append(f"config bars for {language} differ from the workspace "
                           f"({want['confident_margin']}/{want['confident_floor']})")
    data_path = re.search(r"^data_path:\s*(\S+)", config, flags=re.M).group(1)
    rows = [json.loads(l) for l in Path(data_path).read_text().splitlines() if l.strip()]
    stamped = sum(1 for r in rows if '"said"' in r["messages"][2]["content"])
    if not stamped:
        missing.append(f"no reference in {Path(data_path).name} carries `said`: "
                       f"run train/relabel_grpo_dates.py")
    train = {json.loads(l)["prompt"] for l in
             (PROJECT / "train" / "data_v17" / "train.jsonl").read_text().splitlines() if l.strip()}
    dev = [json.loads(l) for l in
           (PROJECT / "data" / "dev_tasks_v13.jsonl").read_text().splitlines() if l.strip()]
    overlap = sum(1 for t in dev if f"{t['language']}: {t['message']}\n=>\n" in train)
    if overlap:
        missing.append(f"{overlap} dev tasks sit in the v17 train split")
    if missing:
        raise Hold("GRPO round three prerequisites missing: " + "; ".join(missing))
    return (f"prerequisites present: date verdict, served bars "
            f"{served['English']['confident_floor']}/{served['Italian']['confident_floor']}, "
            f"{stamped} references with a day, dev/train disjoint")


def phase_D0(state: dict) -> str:
    callers = subprocess.run(["grep", "-rln", "resolve(", str(SDG / "server" / "sdg")],
                             capture_output=True, text=True).stdout.split()
    callers = [c for c in callers if not c.endswith("dates.py")]
    code, out = run(["uv", "run", "python", "-c",
                     "from datetime import date; from sdg.dates import read; "
                     "from sdg.registry import _parse_dates_yaml; from pathlib import Path; "
                     "w=_parse_dates_yaml(Path('../workspace/en/dates.yaml')); "
                     "f=read('the notes from 26/11/2024', date(2026,8,26), w); "
                     "print('numeric', f.start if f else None, f.end if f else None)"],
                    "D0", cwd=SDG / "server")
    numeric_ok = "numeric 2024-11-26 2024-11-26" in out
    code_t, _ = run(["uv", "run", "python", "-m", "pytest", "-q", "tests/test_dates.py"],
                    "D0", cwd=SDG / "server")
    problems = []
    if not callers:
        problems.append("resolve() has no caller outside dates.py")
    if not numeric_ok:
        problems.append("read('26/11/2024') does not return that day")
    if code_t != 0:
        problems.append("tests/test_dates.py not green")
    if problems:
        raise Skip("dates precondition not met: " + "; ".join(problems))
    return "engine checklist present"


def phase_D1(state: dict) -> str:
    if not completion_answers(8021) and not start_27b():
        raise RuntimeError("the 27B does not answer")
    code, _ = run(["uv", "run", "--with", "httpx", "python", "pipeline/gap_dates.py",
                   "--target", "15000", "--workers", "3"], "D1")
    code, _ = run(["uv", "run", "--with", "httpx", "python", "pipeline/judge_dates.py",
                   "--workers", "3"], "D1")
    code, out = run(["uv", "run", "python", "train/build_dates.py"], "D1")
    data = PROJECT / "train" / "data_dates"
    if code == 0 and (data / "iters.txt").exists():
        stop_27b()
        return f"iters {(data / 'iters.txt').read_text().strip()}"
    raise RuntimeError(f"build_dates refused:\n{out[-800:]}")


def phase_D2(state: dict) -> str:
    gpu_free_of_the_27b()
    iters = (PROJECT / "train" / "data_dates" / "iters.txt").read_text().strip()
    cfg = PROJECT / "train" / "config_dates.yaml"
    cfg.write_text(re.sub(r"^iters: .*$", f"iters: {iters}", cfg.read_text(), flags=re.M))
    run_dir = RUNS / "gemma3-270m-dates-v1"
    if run_dir.exists():
        run_dir.rename(RUNS / f"gemma3-270m-dates-v1.old-{int(time.time())}")
    code, _ = run(MLX + ["python", "-m", "mlx_lm", "lora", "-c", "train/config_dates.yaml"], "D2")
    if code != 0:
        raise RuntimeError(f"mlx_lm lora exited {code}")
    code, out = run(MLX + ["python", "gate_dates_forms.py", "--run-dir", str(run_dir)],
                    "D2", cwd=PROJECT / "train")
    line = next((ln for ln in out.splitlines() if ln.startswith("WINNER:")), "")
    m = WINNER.match(line)
    if not m or m.group(1) == "none":
        raise Hold(f"SFT dates: {line or 'no WINNER line'} — no retraining pre-registered")
    state["dates_sft_winner"] = m.group(1)
    return line


def grpo_with_resume(config: Path, adapter_dir: Path, phase: str) -> None:
    """grpo_train, resumed from the last stride on a death, three tries."""
    for attempt in range(MAX_ATTEMPTS):
        strides = sorted(p for p in adapter_dir.glob("step*") if (p / "state.json").exists())
        text = config.read_text()
        text = re.sub(r'^resume_from: .*$', f'resume_from: "{strides[-1] if strides else ""}"',
                      text, flags=re.M)
        if "resume_from:" not in text:
            text += f'\nresume_from: "{strides[-1] if strides else ""}"\n'
        config.write_text(text)
        code, _ = run(["uv", "run", "--with", "mlx-lm==0.31.3", "--with", "py3langid",
                       "--with", "pyyaml", "--with", "numpy", "python", "grpo_train.py",
                       "--config", str(config)], phase, cwd=PIPELINE)
        if code == 0 and (adapter_dir / "final").exists():
            return
        say(f"grpo_train died (attempt {attempt + 1}); resuming from the last stride")
    raise Hold(f"grpo_train died {MAX_ATTEMPTS} times (config {config.name})")


def phase_D3(state: dict) -> str:
    gpu_free_of_the_27b()
    winner = state.get("dates_sft_winner")
    if not winner:
        raise RuntimeError("no dates SFT winner recorded")
    adapters = RUNS / "gemma3-270m-dates-v1" / winner
    if adapters.is_file():   # flat SFT layout: stage the file as a directory
        staged = RUNS / "gemma3-270m-dates-v1" / "winner"
        staged.mkdir(exist_ok=True)
        shutil.copy(adapters, staged / "adapters.safetensors")
        shutil.copy(RUNS / "gemma3-270m-dates-v1" / "adapter_config.json", staged)
        adapters = staged
    if not (PROJECT / "train" / "model-dates-v1").exists():
        code, _ = run(MLX + ["python", "-m", "mlx_lm", "fuse", "--model", "train/model",
                             "--adapter-path", str(adapters), "--save-path",
                             "train/model-dates-v1"], "D3")
        if code != 0:
            raise RuntimeError(f"mlx_lm fuse exited {code}")
    rows = sum(1 for l in (PROJECT / "train" / "data_dates" / "grpo_train.jsonl")
               .read_text().splitlines() if l.strip())
    cfg = PIPELINE / "configs" / "config_grpo_dates.yaml"
    cfg.write_text(re.sub(r"^n_iters: .*$", f"n_iters: {rows // 6}", cfg.read_text(), flags=re.M))
    grpo_with_resume(cfg, RUNS / "grpo-dates-v1", "D3")
    code, out = run(MLX + ["python", "gate_dates_forms.py", "--run-dir", str(RUNS / "grpo-dates-v1"),
                           "--model", "model-dates-v1"], "D3", cwd=PROJECT / "train")
    line = next((ln for ln in out.splitlines() if ln.startswith("WINNER:")), "no WINNER line")
    return line   # `none` is a result (the SFT stays), not a failure


def phase_G(state: dict) -> str:
    gpu_free_of_the_27b()
    if not ensure_embedder():
        raise Hold("no embedder on :9201 for the GRPO reward")
    cfg = PIPELINE / "configs" / "config_grpo_v17.yaml"
    grpo_with_resume(cfg, RUNS / "grpo-v17", "G")
    code, out = run(MLX + ["--with", "python-dotenv", "--with", "py3langid", "--with", "pydantic", "--with", "pydantic-settings", "--with", "pyyaml", "--with", "httpx", "--with", "numpy", "python", "score_on_env.py",
                           "--adapters", "../runs/grpo-v17", "--model", "model-v17",
                           "--every", "1", "--tasks", "../data/dev_tasks_v13.jsonl",
                           "--sample", "300", "--seed", "0",
                           "--dump", str(RUNS / "dump_grpo-v17.jsonl")],
                    "G", cwd=PROJECT / "train")
    rows = {}
    for ln in out.splitlines():
        m = BENCH_ROW.match(ln)
        if m:
            rows[m.group(1).strip()] = {"exact": int(m.group(2)), "safe": int(m.group(3)),
                                        "abstain": int(m.group(4)), "harm": int(m.group(5)),
                                        "lingua": int(m.group(6)), "data": int(m.group(7)),
                                        "multi": int(m.group(8)), "multi_total": int(m.group(9))}
    base = rows.get("senza adapter")
    if not base:
        raise RuntimeError("bench printed no 'senza adapter' row")
    # The rule of PREREGISTRAZIONE-grpo-v18.md, which amends the v15 one:
    # highest exact among the checkpoints whose lingua and harm are no
    # higher than the base, whose exact is strictly higher, and which do
    # not lose ground on the compound questions; tie on more of those
    # answered whole, then on fewer abstentions.
    eligible = {k: v for k, v in rows.items() if k != "senza adapter"
                and v["lingua"] <= base["lingua"] and v["harm"] <= base["harm"]
                and v["exact"] > base["exact"] and v["multi"] >= base["multi"]}
    if not eligible:
        return (f"no GRPO stride passes the rule (base exact {base['exact']} lingua "
                f"{base['lingua']} harm {base['harm']} multi {base['multi']}/"
                f"{base['multi_total']}); SFT v17 stays")
    name, best = max(eligible.items(),
                     key=lambda kv: (kv[1]["exact"], kv[1]["multi"], -kv[1]["abstain"]))
    return (f"candidate {name}: exact {best['exact']} multi {best['multi']}/"
            f"{best['multi_total']} lingua {best['lingua']} harm {best['harm']}")


PHASES = [("T", phase_T), ("B", phase_B), ("C", phase_C), ("Cprime", phase_Cprime),
          ("S", phase_S), ("F", phase_F), ("D0", phase_D0), ("D1", phase_D1),
          ("D2", phase_D2), ("D3", phase_D3), ("H1", phase_H1), ("G", phase_G)]
DATES = {"D1", "D2", "D3"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-for-translation", action="store_true",
                    help="start now, before the translator has ended: phase T polls")
    ap.add_argument("--reset", action="store_true", help="forget the state file")
    ap.add_argument("--release", metavar="PHASE",
                    help="set a held phase back to pending (after the correction) and exit")
    ap.add_argument("--once", action="store_true",
                    help="exit 2 on a hold instead of waiting for --release (by hand, not launchd)")
    args = ap.parse_args()
    if args.reset and STATE.exists():
        STATE.unlink()
    state = load_state()
    if args.release:
        p = phase_state(state, args.release)
        p["status"], p["attempts"], p["gate"] = "pending", 0, ""
        save_state(state)
        say(f"phase {args.release} released: the running chain resumes within ten minutes")
        return
    if not args.wait_for_translation and translator_running():
        sys.exit("the translator is still running: launch with --wait-for-translation")

    def held(name: str, reason: str) -> None:
        p = phase_state(state, name)
        p["status"], p["gate"] = "held", reason
        save_state(state)
        write_report(name, reason, state)
        if args.once:
            sys.exit(2)
        wait_for_release(state, name)

    for name, fn in PHASES:
        p = phase_state(state, name)
        if p["status"] in ("passed", "skipped"):
            continue
        if name in DATES and phase_state(state, "D0")["status"] == "skipped":
            p["status"] = "skipped"
            save_state(state)
            continue
        while True:
            p = phase_state(state, name)
            if p["status"] in ("passed", "skipped"):
                break
            p["attempts"] += 1
            save_state(state)
            say(f"phase {name}, attempt {p['attempts']}")
            try:
                gate = fn(state)
            except Skip as e:
                p["status"], p["gate"] = "skipped", str(e)
                save_state(state)
                say(f"phase {name} skipped: {e}")
                break
            except Hold as e:
                held(name, str(e))
                continue
            except Exception as e:  # a failed attempt, not a verdict
                p["gate"] = f"{type(e).__name__}: {e}"
                save_state(state)
                say(f"phase {name} attempt {p['attempts']} failed: {e}")
                if p["attempts"] >= MAX_ATTEMPTS:
                    held(name, f"{MAX_ATTEMPTS} failed attempts; last: {e}")
                    continue
                time.sleep(60)
                continue
            p["status"], p["gate"] = "passed", gate
            save_state(state)
            say(f"phase {name} passed: {gate}")
            notify(f"repair chain: {name} passed", gate)
            break
    say("chain complete — nothing served was switched; read runs/chain_state.json")
    notify("repair chain: complete", "every phase passed or was skipped; read runs/chain_state.json")


if __name__ == "__main__":
    main()
