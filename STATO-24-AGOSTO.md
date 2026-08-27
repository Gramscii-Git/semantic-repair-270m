# Where round two stands, 2026-08-24 at 00:20

## Running right now, unattended

`pipeline/gap_temporal.py --target 1800 --workers 1` (PID 10832), writing to
`data/raw_temporal.jsonl`, log in `logs/temporal_0824-0015.log`.

Measured rate: **10 rows/min on one lane**, so it lands around **03:15**. It
appends and skips nothing on restart, so a killed run is resumed by launching
the same command again.

This is L1's missing half. The mix `train/data_v14/train.jsonl` holds 475 rows
where a time expression survives into the target, and only 204 of those are
outside English (it 72, es 51, de 43, fr 41) — measured, not estimated. Removing
the 862 rows that taught destruction was the first half; this is what to do
instead.

Every generated row is checked mechanically and dropped, never repaired: the
phrase must appear in the message, must survive into a request line, and the
message must not be one of the 490 gate questions. The gate stays held out by
domain too — it asks about business records, these rows draw from the everyday
domains.

## Done today

- **Date gate: 490 questions**, five languages, eight date families, in
  `data/date_gate_500.jsonl`. Built by the 27B, 14 rows dropped where the
  "wrong" substitution was the same date abbreviated (`14 March` vs `14 Mar`),
  which the gate would have scored as the worst failure it can find.
- `train/gate_dates.py` no longer hardcodes the forty-question file: `--gate`
  chooses, and the 490 are the default.
- `pipeline/gap_temporal.py` and `prompts/temporal_request.md` written. The
  first draft split one request across two lines, putting the date on a line of
  its own — the exact defect the run exists to cure — and the prompt now
  forbids it.

## Not written yet, and the chain cannot run without them

1. **The `data` verdict in the reward.** `train/score_on_env.py` grades
   `exact / safe / harm / abstain / lingua`. Nothing in it sees a destroyed
   time expression. GRPO listens only to the reward: eight hours of it against
   a reward blind to dates would undo what the SFT taught, because destroying a
   phrase costs nothing. `gate_dates.py` already holds the comparison to reuse.
2. **The rejection sampler (L4).** Does not exist. It also needs the verdict
   above, or it would keep as "successes" rewrites that lost the date.
3. **The orchestrator.** One script chaining the phases, each with a
   precondition, a measurable exit gate, bounded retries with a varied seed,
   and a state file so a restart resumes at the failed phase. A failed QUALITY
   gate stops the chain rather than passing itself.

## Measured timings, for planning the long run

| step | time | measured how |
|---|---|---|
| L1 rows | 3h | 10 rows/min, tonight |
| L4 rejection sampling | ~1h25 | 145 ms per 270M generation, 24k generations |
| SFT v2 from base | ~15 min | v14 took 11 min on 18,318 rows |
| GRPO v2 | **8h20** | round one: 2,380 iterations at 12.5 s |
| gate, once | ~15 min | 490 questions plus the repair set |

L4 cannot start before L1 finishes: the 270M and the 27B contend for the same
GPU.

## Decisions already taken, so they are not re-opened

- **No more graph translation for now.** 6,101 pairs remain at 23.2 s each on
  one lane and half of them refused for partial coverage, so ~46 s per accepted
  graph: 78 hours. The reward EXCLUDES untranslated tasks and prints how many,
  so the 33% coverage of non-English tasks costs signal, not correctness.
- **One seat, not two, for this round.** Dates live inside the repair seat as
  L1. The second seat in `pipeline/gap_dates.py` — the one that NAMES the date
  form for `sdg/dates.py` — is a different contract and its dataset is at 71
  rows of 15,000. It is a separate campaign.
- **Checkpoint rule, pre-registered:** the best repair score among the
  checkpoints that do not worsen the dates against the base. Written before the
  run so the choice is not made by looking at both numbers afterwards.
- **The gate's SUBSTITUTED column is nearly blind** and this is not yet fixed:
  it only catches the one substitution the generator guessed in advance, so a
  rewrite that swaps in some other date is counted as "dropped". Tonight's
  0/40 was never evidence that substitution does not happen.
