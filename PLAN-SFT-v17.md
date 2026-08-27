# SFT v17 — the relaunch plan, hardened by an adversarial pass

The next repair model, ready to start with two commands. First proved
with five trials (2026-08-25), then reviewed adversarially by four
independent reviewers plus a fix pass: 14 defects corrected, each
verified by execution. What follows describes the tools as they are now.

## The diagnosis this plan answers

- v15's mix applied the abstention share over one pool. Result, measured
  on sixty held-out requests translated so only the language moves: the
  served model abstains 2/60 in English and 14/60 in Italian. It learned
  how often a LANGUAGE carries a request, not how to recognise one.
- v16 evened the ratio by downsampling and paid the wrong coin: two
  covered fires lost, and one out-of-scope action where v15 has zero.
  Cause proven, cure rejected (`RESULTS-v16.md`).
- The right cure ADDS: ~45,500 harvested rows carry a real non-English
  question and an English target. Translating the targets recovers them,
  and recovering ALL of them equalises every language in the keep-all
  mix: EN 6.8, IT 5.9, ES 6.5, FR 5.7, DE 6.2 real requests per
  abstention, with every abstention kept. (v15's writeup quotes 13.2 for
  English — that is the CAPPED mix's figure; equalisation is what
  matters, not the absolute level.)

## The tools

**`pipeline/translate_targets.py`** — the overnight run.

- Probes the 27B and the embedder with REAL work before starting, and
  aborts after 5 whole-batch failures in a row: a dead service fails the
  run at minute one, never burns the night keeping nothing.
- Resumable: append-only output keyed on (message, English target) — so
  a regenerated source whose message now carries a different target is
  re-translated, never claimed by stale work. A kill mid-append leaves a
  truncated last line; both readers tolerate exactly that line.
- The batch parser trusts nothing: the model's `===N===` numbering must
  be exactly {1..N} with no duplicates or the WHOLE batch is refused and
  retried — a 0-based reply once shifted every translation one row up
  and passed all gates (constructed and verified).
- Four gates per row, refused rows logged to `data/refused_targets.jsonl`
  and retried LAST (sampling gives them another draw, never at the
  expense of unattempted rows): line count preserved; no abstention
  introduced; language checked above 25 chars (below, the detector
  answers noise); semantic fidelity to the English target ≥ cosine 0.60
  on the embedder — the gate that catches a fluent hallucination (true
  translations measure median 0.880, an unrelated sentence 0.36).
- Batches interleave across languages, so an interrupted night leaves
  every language equally advanced — the shape the builder accepts —
  instead of two finished and two untouched.
- Poisoned targets (below) are not worth a translation and are skipped.
- Measured: ~1.7 s/row at 4 workers → **~21 h for the whole pool**.

**`train/build_v17.py`** — the mix.

- Recovered rows REPLACE their dropped originals, matched on (message,
  English target); every abstention is kept, no cap.
- **Poison gate**: targets over 6 lines or 400 characters, or carrying a
  generator meta-marker ("(Note:", "the prompt says", "check
  constraint"), leave the mix. Measured basis: the 99.9th percentile of
  legitimate targets is 4 lines / 291 chars; the 39 rows caught are all
  degenerate (a 98-line leaked chain-of-thought v15 trained on,
  request+NONE×9 padding, multi-request concatenations) and every
  "Let's ..." request survives — checked by eye, every one.
- **Bench exclusion**: both sides of `data/pairs_en_it_60.json` leave
  the mix — measured, 57/60 of its English questions would land in
  train otherwise, turning acceptance gate 1 into a memory test. The
  fires bench needs no exclusion: 0/90 of its questions appear in the
  corpus. Since 2026-08-26 the GRPO round's held-out bench
  (`data/dev_tasks_v13.jsonl`) leaves the mix too: the chain's H1 check
  found 276 of its questions in the v17 train, which would have graded
  round three's starting point on questions it had memorised.
- **Per-language guard**: refuses unless ≥95% of EACH language's
  dropped rows are recovered AND the global abstention share is ≤20%.
  A global-only bar can be fooled: two languages recovered in full push
  the share under 20% while the other two still sit at v15's imbalance.
  `--allow-partial` overrides, and then a `PARTIAL` marker file saying
  "NOT for training" is written next to the data.
- iters = 2 × (train_rows // batch) — floor per epoch, because mlx-lm
  drops the remainder batch, and it always drops the LONGEST rows (the
  batch index is length-sorted).
- Verified: refusal fires with the per-language table (exit 1); builds
  are byte-identical across runs; the 1,609 temporal L1 rows survive;
  zero duplicate prompts; usable count checks by subtraction.

**`train/config_v17.yaml`** — already written. Before the run, replace
`iters` with the number in `train/data_v17/iters.txt` (the stored value
is the ~19.3k full-recovery projection, not the built count).

## The runbook

    # night 1 (~21 h, resumable at any point, safe to re-run; it probes
    # the 27B and the embedder itself and refuses to start blind):
    uv run --with py3langid --with httpx \
        python pipeline/translate_targets.py --workers 4

    # then (the per-language guard confirms recovery is complete):
    uv run --with py3langid python train/build_v17.py

    # the target run directory must not exist — a rerun into an old one
    # leaves stale higher-numbered checkpoints the picker would grade:
    test ! -e runs/gemma3-270m-v17 || mv runs/gemma3-270m-v17 \
        runs/gemma3-270m-v17.old-$(date +%s)

    # set iters from train/data_v17/iters.txt, then (the pin is exact on
    # purpose — a loose bound resolves to whatever PyPI shipped since):
    uv run --with mlx-lm==0.31.3 python -m mlx_lm lora -c train/config_v17.yaml

Training time at v16's measured pace (~5 it/s): **about 65 minutes**.
Checkpoints every 200 steps; grade them with `train/pick_checkpoint.py`
(same mlx-lm pin), then fuse the winner with
`semantic-deterministic-graph/scripts/fuse-repair-model`.

## Acceptance, pre-registered before any training

Measured on BOTH benches, because v16 proved one column lies alone:

1. **The parallel pairs** (`data/pairs_en_it_60.json`, greedy, tuned
   surface — held out by construction now): the EN–IT abstention gap
   must be **at most 10 points** WITHOUT the Italian side rising above
   v15's 14/60. Calibrate against v15 ONLY: v16's celebrated 7-point
   gap is contaminated — it trained on 29/60 of the bench's English
   questions — and is not a target, only a footnote.
2. **The fires bench**
   (`semantic-deterministic-graph/bench/repair_fires.py`, same session
   as a fresh v15 measurement, never against stale tables): `harm` 0 on
   both populations — non-negotiable; out-of-scope acts 0 —
   non-negotiable (the property v16 broke); covered ≥ v15's
   same-session number; abstain no higher than v15's.
3. **The multi-intent probe** (`data/probe_multi_intent.json`, greedy,
   excluded from training by the builder): three Italian questions
   asking weather + client list + news, the last two adding a temporal
   clause and a trailing non-request comment. The candidate must emit
   one line per request (3/3), keep the temporal phrase on the news
   line only, emit NOTHING for the comment, and answer in Italian.
   Measured 2026-08-25: the served grpo-best drops the client list on
   all three and answers in English; sft-v15 passes all three.
4. A candidate that fails any of these is out however good the others
   look, and the result file says so next to the numbers.

Checkpoint choice: on these gates, never on val loss — the gatekeeper
lesson, twice learned. And never compare v15 and v17 checkpoints on
either version's valid/test: the reshuffle put 938/1000 of v15's test
into v17's train, so the two benches above are the only cross-version
yardstick there is.

## What the adversarial pass fixed elsewhere

GRPO scripts (`mlx-finetune-pipeline`), so round three inherits none of
round one's traps — each verified by a constructed test:

- The reward now reads abstention exactly as the served seat does
  (`NO_REQUEST` prefix abstains whatever follows); it used to grade the
  same string opposite to the bench.
- The language penalty no longer fires under 25 characters: 1.7% of
  correct English rewrites ("order groceries") classified as another
  language and were fined −1.0 for being right.
- The English-graph fallback is counted per (language, graph), announced
  once, and written into the results file.
- References are validated at load (the real 14,283 v15 rows pass
  whole); a malformed row fails at iteration zero, not hour six.
- Generation stops at `\n=>` so the advantage never reinforces tokens
  the reward trims away; results are written incrementally and stamped
  with the run's start time; checkpoint saves are atomic
  (tmp + rename); the embed cache keys on endpoint and projections.
- Skipped dataset rows are reported, never silently eaten.

## What this plan does NOT touch

- **GRPO round three.** Its prerequisites stay in `RESULTS-grpo-v15.md`:
  the 6,337 graph translations (~13 h) and a stop clause on the held-out
  bench. **The resume path exists since 2026-08-26**: every stride
  checkpoint carries optimizer state and cursor, iterations reseed from
  (seed, iteration), and `tests/e2e_resume_check.py` proved a run resumed
  from a stride lands at distance 0 from the uninterrupted one (the v15
  run died at iter 1089/2380 and lost ~7 hours; that cannot repeat). Its
  config exists, `mlx-finetune-pipeline/configs/config_grpo_v17.yaml`,
  written against the paper (arXiv:2509.13081): K=6, ε=0.2, β=0.05,
  r=32/α=64, **temperature 0.7** (round two ran 1.0, a value that entered
  its config on 2026-08-21 with no measurement behind it) and **1,000
  steps** (the paper's budget; round two's gains were all in by iteration
  200). A config is not a green light: the remaining prerequisites still
  gate the run.
- **The dates seat.** Its dataset is 71/15,000 with its own generator
  and its own plan (`PLAN-SFT-DATES.md`, which now carries the same
  SFT+GRPO pipeline with its own reward); nothing here feeds it.
