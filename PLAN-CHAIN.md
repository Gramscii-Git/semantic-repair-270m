# The chain — from the end of the translation to two served seats, in one file

Written 2026-08-26, while `translate_targets.py` is at ~13% of its pool.
It routes what the other plans already decided (`PLAN-SFT-v17.md`,
`PLAN-SFT-DATES.md`, `RESULTS-grpo-v15.md`, `PREREGISTRAZIONE-grpo-v15.md`)
into one ordered sequence a script can walk unattended: each phase has a
precondition, one command, an exit gate read from the command's own
output, and a pre-registered correction when the gate fails. A phase may
be attempted **at most three times**; the third failure holds the chain
and writes a report. Nothing here re-opens a decision another plan made.

## What exists and what this plan adds

Exists, verified by execution on 2026-08-26:

- the translator, resumable and idempotent (`pipeline/translate_targets.py`);
- the v17 mix builder with its per-language guard (`train/build_v17.py`);
- the SFT recipe, identical for both seats (`train/config_v17.yaml`,
  `train/config_dates.yaml`, `train/prepare_model.py`);
- the GRPO pipeline at the paper's settings, resumable, with the guards
  (`mlx-finetune-pipeline/grpo_train.py`; configs `config_grpo_v17.yaml`,
  `config_grpo_dates.yaml`); its resume proved exact by
  `tests/e2e_resume_check.py`;
- the repair bench with per-task dump (`train/score_on_env.py --dump`) and
  the threshold check that reads it (`train/check_language_threshold.py`);
- the dates gate over a whole run (`train/gate_dates_forms.py --run-dir`);
- the fires bench (`semantic-deterministic-graph/bench/repair_fires.py`).

Built on 2026-08-26 after this plan was agreed, parsers and graders
proved on constructed strings, launched the same night in
`--wait-for-translation` mode (it only polls until the translator ends):

1. **`scripts/chain.py`** — the orchestrator itself (design below).
2. **`train/bench_pairs_probe.py`** — the script for acceptance gates 1
   and 3 of `PLAN-SFT-v17.md`: the sixty EN–IT pairs (abstention gap) and
   the three-question multi-intent probe. Both benches were named there
   with their thresholds and neither had a runnable measurement;
   `build_v17.py` only excludes them from the mix.

Does not exist, and the chain HOLDS at the phase that needs it:

3. The `data` verdict and the served bars inside the GRPO reward
   (`rewards.routing`): prerequisites of GRPO round three, unchanged from
   `RESULTS-grpo-v15.md`. The chain HOLDS before that phase until they
   exist; it does not run round three against a reward that cannot see
   dates.

## The order, on one GPU

The machine has one GPU and the 27B, the 270M and the embedder contend
for it. The order below is the order in which the heavy piece of each
phase is free for the next one.

| # | phase | needs | seat |
|---|---|---|---|
| T | translation ends, 27B released | 27B | repair |
| B | `build_v17` passes the per-language guard | nothing | repair |
| C | the 25-character check on round one's strides | 270M + embedder | repair |
| C' | the pre-registered reward correction, unit-tested | nothing | repair |
| S | SFT v17, pick_checkpoint, gates 1 and 3 (pairs, probe) | 270M | repair |
| F | fuse the SFT winner (MLX for GRPO, GGUF for serving), then gate 2 (fires) against the served GGUF, v15 in the same session | 270M served + embedder | repair |
| H1 | HOLD: GRPO round three waits for the reward prerequisites | — | repair |
| D0 | dates precondition: the engine checklist has landed | nothing | dates |
| D1 | dates campaign: generate 15k, judge, build (guards) | 27B | dates |
| D2 | SFT dates, gate over the run | 270M | dates |
| D3 | fuse, GRPO dates, gate over the run with the checkpoint rule | 270M + embedder-free | dates |
| G | GRPO round three, once H1 lifts: run, bench every stride, fires | 270M + embedder | repair |

Repair goes first through S because it costs an hour and its gates say
whether v17 replaces v15 at all. Dates D1 is the next 27B job (~9 h) and
runs while nothing else needs the 27B. G is last because its
prerequisites are code, not GPU, and can be written while D1 runs.

## The phases

Each phase: **precondition → command → gate → on failure**. "HOLD" means
the chain stops, writes `runs/chain_report.md` with the phase, the
attempt count and the gate's own output, and exits non-zero; the next
launch resumes at that phase.

### T — the translation ends

- precondition: none.
- detect: `translate_targets.py` is not running AND a re-launch prints
  `pool: 0 rows to translate`. The re-launch is the detector on purpose:
  it is safe to re-run and it is the only reader that knows what is left,
  including refused rows retried last. Since 2026-08-26 it prints that
  line and returns BEFORE probing the 27B, so the detector works with
  the model off (before, the probe ran first and a finished night with
  the 27B stopped would have read as a death).
- gate: that line, verbatim.
- on failure (rows left): the process died. Correction: `launchctl
  kickstart gui/$UID/it.gramscii.models.qwen38-27b`, wait for a real
  completion on :8021, relaunch the translator, poll every 30 min. Three
  deaths → HOLD.
- after: stop the 27B (`lsof -nP -iTCP:8021 -sTCP:LISTEN -t | xargs kill`).
  The next phases need the GPU for the 270M.

### B — the mix

- command: `uv run --with py3langid python train/build_v17.py`
  (never `--allow-partial` from the chain).
- gate: exit 0 and `train/data_v17/iters.txt` present, no `PARTIAL`.
- on failure: the per-language table says which language is short. The
  only correction the chain may apply is the translator again (phase T)
  for the refused rows, once; a second refusal → HOLD, because a language
  the translator cannot recover is a data question, not a retry.

### C — the 25-character check

The question, from `RESULTS-grpo-v15.md`: both GRPO rounds raised
`lingua` with the language penalty active. The reward
(`rewards.routing`) skips the penalty under 25 characters and judges the
joined lines; the bench (`routing_reward.verdict_of`) judges every line
with `sdg.language.language_of` and no floor. If the drift lives in
rewrites under 25 characters, training paid for what the bench punishes.

- precondition: :9201 answers a real embedding (`curl` on
  `/v1/embeddings` returns a vector); if not, `semantic-deterministic-graph/
  server/run.sh` in the background and wait for it. No 27B running.
- command:
  ```
  cd train && uv run --with mlx-lm==0.31.3 --with python-dotenv python score_on_env.py \
      --adapters ../runs/grpo-epoch --model model-sft-12000 --every 2 \
      --tasks ../data/dev_tasks_v13.jsonl --sample 300 --seed 0 \
      --dump ../runs/dump_grpo-epoch.jsonl
  uv run python train/check_language_threshold.py --dump runs/dump_grpo-epoch.jsonl
  ```
  Round one's strides (`runs/grpo-epoch`, from `model-sft-12000`, T=1.0)
  are the material because round two's strides were not kept; the drift
  was measured on both rounds and the question is about the reward, not
  the round.
- gate: the `THRESHOLD:` line.
- pre-registered branches, decided before the number exists:
  - `HOLE` (≥ 50% of lingua failures under 25 chars) → **correction A**:
    the reward reads language exactly as the bench does — per line, the
    same detector, no length guard — so reward and bench cannot disagree
    by construction. The 1.7% of correct short English rewrites the guard
    was protecting are then fined in training as they are already fined
    on the bench; the plan accepts that cost knowingly, because a reward
    that disagrees with its bench is the larger defect. Implemented in
    `rewards.routing` with a unit test that fixes the per-line rule, and
    `language_penalty` stays 1.0.
  - `CLEAR` → the guard is not where the drift lives. No automatic
    correction is pre-registered for this branch: HOLD with the table,
    and the reward's weight or the KL is a human decision.
  - `NONE` (under 10 lingua failures on trained strides) → HOLD: the
    check has nothing to say and a guess is not a correction.
- attempts: the bench is greedy and deterministic; a second attempt only
  makes sense if the embedder or the model failed to load. Three failed
  launches → HOLD.

### C' — the correction, verified

- precondition: branch `HOLE` from C.
- command: `pytest tests/` in `mlx-finetune-pipeline`; the test
  `test_language_penalty_fires_per_line` constructs a two-line rewrite,
  one line in the wrong language, and asserts the penalty fires
  regardless of length.
- gate: the suite green.
- on failure: HOLD — a correction that does not pass its own test is not
  applied.
- **Written ahead of the check, 2026-08-26 00:40** (`rewards.wrong_language`,
  called by `routing` before any embedding): per line, the bench's
  detector and fallback, no guard. Parity with `sdg.language.language_of`
  verified on eight lines including the short ones. Written early on
  purpose, so a HOLE does not hold the night: bench parity is a property
  the reward should have whatever C answers; what C decides is only
  whether the drift is explained by it. On CLEAR the chain still holds
  as pre-registered, and the correction stays because it is not what
  CLEAR argues against.

### S — SFT v17 and its gates

- precondition: B passed; no 27B running; `runs/gemma3-270m-v17` absent
  (an old one is moved aside with a timestamp, as `PLAN-SFT-v17.md` says).
- commands, in order:
  ```
  sed -i '' "s/^iters: .*/iters: $(cat train/data_v17/iters.txt)/" train/config_v17.yaml
  uv run --with mlx-lm==0.31.3 python -m mlx_lm lora -c train/config_v17.yaml
  cd train && uv run --with mlx-lm==0.31.3 python pick_checkpoint.py --adapters ../runs/gemma3-270m-v17 --test data_v17/test.jsonl   # its default is an older split
  uv run --with mlx-lm==0.31.3 python train/bench_pairs_probe.py --adapters runs/gemma3-270m-v17   # gates 1 and 3 — TO BUILD
  ```
  Gate 2, the fires, comes AFTER phase F: `bench/repair_fires.py` runs
  the production flow against a SERVED model (`REPAIR_MODEL_URL`, :9200
  by default, sampling and surface from `models/repair/model.yaml`), so
  the candidate must be a GGUF behind a llama-server first. Then, from
  `semantic-deterministic-graph/server` (it needs the engine's store,
  embedder and workspace):
  ```
  llama-server -m ../runtime/models/sft-v17-q8_0.gguf --host 127.0.0.1 --port 9200 -ngl 99 &   # the candidate
  uv run python ../bench/repair_fires.py --reps 2 --dump ../../semantic-repair-270m/runs/fires_v17.jsonl
  # then the same two lines with sft-v15-q8_0.gguf → fires_v15_same_session.jsonl
  ```
  With greedy decoding the two reps must be identical; the script says
  whether they were, and a disagreement is a failed gate, not noise.
- gate: the four acceptance conditions of `PLAN-SFT-v17.md`, read from
  the two benches' own verdict lines: EN–IT abstention gap ≤ 10 points
  with IT ≤ 14/60; harm 0 and out-of-scope 0 on both fire populations,
  covered ≥ v15's same-session number, abstain ≤ v15's; probe 3/3 in
  Italian. Any one failed → the candidate is out.
- on failure: **no automatic correction.** The mix is the variable this
  round tests; retraining it with another seed is the one thing the plan
  forbids (it would turn a pre-registered gate into a lottery). HOLD,
  v15 stays served, report says which gate.

### F — fuse the winner

- `uv run --with mlx-lm==0.31.3 python -m mlx_lm fuse --model train/model
  --adapter-path runs/gemma3-270m-v17/<winner> --save-path train/model-v17`
  (the MLX reference for GRPO) and
  `semantic-deterministic-graph/scripts/fuse-repair-model
  runs/gemma3-270m-v17/<winner> --name sft-v17` (the GGUF for serving).
- gate: both artifacts exist; the GGUF sha256 printed.
- serving is NOT switched by the chain: pointing the engine at a model is
  a decision, as `fuse-repair-model` says in its own header.

### H1 — HOLD before GRPO round three

The chain checks, and stops if any is missing:

- correction A (or a human decision on branch CLEAR) is in `rewards.py`
  — **written 2026-08-26**;
- the `data` verdict is in `rewards.routing` — **written 2026-08-26**:
  `date_verdict` reads `said` from the reference (stamped by
  `train/relabel_grpo_dates.py` with the engine's own date reader: 1,407
  of 14,283 rows name a day), fined after language and before routing,
  parity with `routing_reward.verdict_of` proved on constructed cases;
- the served bars are mirrored — **written 2026-08-26**: `executes()`
  applies the floor first and the confident margin second, per language,
  in the reward AND in the bench (`routing_reward.Router` now takes
  `served_bars()`, read from the workspaces exactly as the engine reads
  them; `score_on_env` and `reject_sample` default to `--bars served`);
  parity proved on 2,000 random (top, lead, margin, floor) cases. The
  chain checks the config's numbers against the workspaces' at H1, so a
  recalibrated workspace holds the round until the config follows.
  `contract_variants` is NOT mirrored, on purpose: it is an orthographic
  pre-pass on the original request that competes with the rewrites as
  one more draft and can only add coverage; it changes which draft is
  used, never what a rewrite is worth, and the reward scores the rewrite;
- `data/dev_tasks_v13.jsonl` shares zero messages with
  `train/data_v17/train.jsonl` (the v17 reshuffle moved rows) — checked
  by the chain, not by hand.

Phase C's bench runs with the served bars too; the 25-character check
reads the `lingua` column, which is judged before routing, so the bars
do not touch it.

### D0 — the dates precondition

`PLAN-SFT-DATES.md` lists what the engine must have before a seat that
NAMES dates is worth training: a `resolve()` caller wired to the named
spans, a numeric-date reader ordered before `_YEAR`, a holidays door.
The chain tests, not reads:

- `grep -rn "resolve(" semantic-deterministic-graph/server/sdg/*.py`
  shows a caller outside `dates.py`;
- `read("the notes from 26/11/2024")` returns that day, not the year
  (one Python line against `sdg.dates.read`);
- `server/tests/test_dates.py` green.

Any one missing → the dates branch is SKIPPED with a line in the report,
not held: the repair branch does not wait for it.

### D1 — the dates campaign

- precondition: D0 passed; 27B up (kickstart) and answering.
- commands, from `PLAN-SFT-DATES.md`: `gap_dates.py --target 15000
  --workers 3` (~9 h, resumable by cell), the trap-family pilot judge with
  its pre-registered 60% fallback, `judge_dates.py --workers 3`,
  `build_dates.py`.
- gate: `build_dates.py` exit 0, `train/data_dates/iters.txt` present.
- on failure: the builder's table names the short cells; correction is
  the generator again for those cells (it is resumable by cell), up to
  three times; then HOLD.
- after: stop the 27B.

### D2 — SFT dates

- `iters` from `train/data_dates/iters.txt` into `train/config_dates.yaml`,
  `mlx_lm lora -c train/config_dates.yaml`, then
  `gate_dates_forms.py --run-dir ../runs/gemma3-270m-dates-v1`.
- gate: the `WINNER:` line; `none` → HOLD (no retraining with another
  seed, same rule as S).

### D3 — GRPO dates

- fuse the winner with `mlx_lm fuse` into `train/model-dates-v1`; set
  `n_iters` = train rows // 6 in `config_grpo_dates.yaml`; run
  `grpo_train.py --config configs/config_grpo_dates.yaml` (resumable: on
  a death, `resume_from` the last `stepNNNNNN`, up to three times);
  `gate_dates_forms.py --run-dir ../runs/grpo-dates-v1 --model model-dates-v1`.
- gate: `WINNER:` names a stride that passes all four gates AND beats the
  no-adapter row; `none` → the SFT stays, reported.

### G — GRPO round three

- precondition: H1 lifted; `train/model-v17` exists; 27B off; :9201 up.
- run `grpo_train.py --config configs/config_grpo_v17.yaml` (1,000 steps,
  T 0.7; on a death, `resume_from` the last stride, up to three times);
  then `score_on_env.py --adapters runs/grpo-v17 --model model-v17
  --every 1 --tasks data/dev_tasks_v13.jsonl --sample 300 --seed 0` with
  the rule of `PREREGISTRAZIONE-grpo-v15.md` (highest exact; lingua and
  harm no higher than the no-adapter row; exact strictly higher); the
  chosen stride fused and measured once on `repair_fires.py` against v15
  in the same session.
- gate: a stride that passes the rule and does not lose a fire
  population's harm 0 → reported as the candidate; none → the SFT v17
  stays, reported. The chain never switches serving.

## The orchestrator, `scripts/chain.py`

To be built after this plan is agreed. What it is:

- one Python file, no framework; phases as functions in the order above;
  a state file `runs/chain_state.json` with, per phase, `attempts`,
  `status` (pending / passed / held / skipped), the gate line captured,
  and timestamps; the chain resumes at the first phase not `passed`;
- each phase runs its command as a subprocess with its output tee'd to
  `logs/chain_<phase>.log`, and reads the gate from that output with a
  fixed pattern (`pool: 0 rows`, `THRESHOLD:`, `VERDICT:`, `WINNER:`,
  `vincitore:`), never from an exit code alone — a command that exits 0
  after printing FAIL has not passed;
- corrections are the ones written here and nothing else; the third
  failed attempt of any phase writes `runs/chain_report.md` and exits 2;
- services are probed with real work (an embedding, a completion), never
  `/health`, and started only where this plan says so;
- it speaks only at phase boundaries and on holds, to
  `logs/chain.log`, so a night's run is a screenful, not a scroll;
- it runs as the launchd agent `it.gramscii.repair-chain`
  (`~/Library/LaunchAgents/it.gramscii.repair-chain.plist`, working
  directory this project, `--wait-for-translation` always on): launchd
  restarts it after a crash or a reboot and it resumes from the state
  file; a clean exit (every phase passed) is not restarted. On a HOLD it
  does not exit — a restarted process would hold again at once — it
  writes the report, shows a macOS notification and waits for
  `scripts/chain.py --release <phase>`, which a person runs after the
  correction. Every passed phase and the end notify too. `--once` keeps
  the exit-2 behaviour for a run by hand.

## What this plan does NOT decide

- whether v17 replaces v15 in serving: the gates say, a person switches;
- the reward's weight or KL on branch CLEAR of phase C;
- the dates seat's engine checklist: it is SDG work and D0 only tests it;
- anything about `lora_layers` 16 of 18 — declared, not in the paper,
  unchanged in both configs.
