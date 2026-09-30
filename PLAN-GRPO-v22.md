# GRPO on v22: pay what the router executes, never an echo

Written 30 September 2026, before any reward code, data or run exists. Every phase runs on Opus 5.5:
run `/model` and pick Opus at the start of each phase. Nothing here starts by itself; every run is
launched and watched explicitly.

## Why, and what it may and may not fix

v22 is served (HF `acc30fd4`, SDG #320). What it still gets wrong, measured on 30 Sep:

- on the 80 request probes, 15 lines route to another capability, 10 answers are a wrong
  `NO_REQUEST`, 3 lose a name;
- on the 900-task reward environment it loses the day in 125 tasks (v19: 112);
- its first-token probability of `NO_REQUEST` is informative (median 0.43 when wrong, 0.87 when
  right, `runs/calibrate_v22`), so a calibration term has a signal to work on.

A GRPO pays the rewrite for what the router does with it, which is what the SFT cannot see. It does
NOT fix the 66 real questions whose right capability comes first but below the bars: that is the
router's.

What the earlier rounds taught, and this plan answers:

| earlier round | what went wrong | answer here |
|---|---|---|
| one | wrong language rose against its own SFT (154 → 188) | a language term in the reward, KL leash kept |
| two | coverage bought by echoing the question (copies up 66), reward up while true exacts stayed flat | an echo penalty, and selection on the bench, never on the training reward |
| two | only `best` and `final` saved | `save_every: 100`, checked before launch |
| three | never run; two checkpoint rules never reconciled | one rule, written below, before the run |

## Phase 1 — reward and trainer (Opus 5.5, about 3 h)

Clone `Gramscii/mlx-finetune-pipeline` beside this repo. Add to this repo, not to the public pipeline:

`train/reward_v22.py`: one function `score(text, task, first_token_logprobs) -> dict[str, float]`
returning the terms separately, plus their weighted sum:

| term | value | weight |
|---|---|---|
| `route` | gold empty: +1 when nothing executes, −1 otherwise. Gold present: `|executed ∩ gold| / |gold|`, and −1 if anything outside gold executes | 1.0 |
| `echo` | −1 when `routing_reward.is_echo(lines, message)` and the verdict is not `exact` | 0.3 |
| `language` | −1 when any line is not in the task's language (`verdict_of` → `lingua`) | 1.0 |
| `day` | −1 when the task names a day and no line keeps it (`verdict_of` → `data`) | 0.5 |
| `calibration` | −(p(`NO`) − y)², p read from the policy's own first-token distribution, y = 1 for empty gold | 0.5 |

Execution is `routing_reward.Router.executed` with the served bars (`served_bars()`), the same code
`score_on_env.py` grades with, so the reward and the bench cannot disagree.

Trainer changes, in a local copy of `grpo_train.py` (declared in the run's config):

- `reward: repair_v22` wired to `train/reward_v22.py`; the trainer logs the mean of every term per
  iteration, not only the sum;
- clip-higher (DAPO): ε_low 0.2, ε_high 0.28;
- token-level loss normalisation (DAPO): the surrogate is averaged over all response tokens of the
  batch, not per sequence;
- dynamic sampling (DAPO): a group whose K rewards are all equal carries no advantage and is redrawn,
  at most twice;
- KL against the frozen v22 kept at β 0.02 (DAPO drops it; the language regression of round one is
  why it stays).

Unit tests in this repo, `train/test_reward_v22.py`, run with
`uv run --with pytest --with numpy pytest train/test_reward_v22.py -q`: each term on hand-written
cases (an echo, a wrong-language line, a lost day, an abstention on empty gold, a harm), the weighted
sum, and the clip bounds on a fixed ratio.

## Phase 2 — data (Opus 5.5, about 1 h)

`train/build_grpo_v22.py` writes `train/data_grpo_v22/{train,holdout}.jsonl`:

- 70% from `data/grpo_train_v2.jsonl` (graphs from another corpus, five languages, gold per row);
- 30% SDG-roster tasks from `data/rows_v22.jsonl`: the message, its language, the capabilities its
  lines were written for as gold (empty for `acknowledgement`), the live Italian or English roster
  as the graph;
- never a row whose trigrams are near a probe or one of the 481 real questions (the check in
  `pipeline/route_v22.py`);
- `holdout`: 600 rows from `data/grpo_holdout.jsonl` plus 150 SDG-roster rows kept out of train.

## Phase 3 — smoke run (Opus 5.5, about 30 min)

20 iterations, `save_every: 10`, to measure the seconds per iteration and check that every reward
term moves and is logged. Stop if any term is constant across the 20 iterations, or the step exceeds
20 s.

## Phase 4 — the run (unattended, 3–4 h, best at night)

From the v22 BF16 weights (`train/model-v22`), LoRA r 32, scale 2, all 18 blocks, dropout 0,
K 6, temperature 0.7, learning rate 1e-6, batch 2, 1,000 iterations, `save_every: 100`. At the
measured 12.5 s per iteration of round two, 1,000 iterations take about 3.5 h.

## Phase 5 — checkpoint choice (Opus 5.5, about 1.5 h)

On the holdout only, never the benches below, `score_on_env.py`-style verdicts. Among the checkpoints
whose `harm`, `lingua` and `data` are each no higher than v22's on the same holdout, the highest
`exact + exact_multi + safe − harm − lingua`; ties by fewer `echo`, then fewer `abstain`.

## Phase 6 — acceptance against v22 (Opus 5.5, about 1 h)

`train/accept_v22.py` with `--model v22=… --model grpo=…`, v22 first. The GRPO replaces v22 only if
all hold:

1. Chat, 481 real questions: exact + safe strictly above v22 (169), harm not above 12, paired wins
   above losses.
2. Reward environment, 900 tasks: score not below 71, harm not above 4, `lingua` not above 2,
   `data` not above 125.
3. Test split: exact not below 263.
4. Probes: request probes not below 52, negatives 20 of 20.
5. Calibration, `train/calibrate_v22.py` on the dev set: the Brier score of p(`NO`) strictly lower
   than v22's.

A failed part keeps v22 and says which one. Promotion is the same path as v22: GGUF Q8_0, HF card
with the measured numbers, SDG PR pinning the new revision and sha256, pull and restart.

## Time

About a working day of attended work (phases 1–3, 5, 6) plus the 3–4 h run, best overnight.
