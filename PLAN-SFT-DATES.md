# SFT dates — the campaign plan, hardened by an adversarial pass

The dates seat: a 270M that NAMES which time-form a question carries
(`last_month`, `date`, `ambiguous`, `none`) while `sdg/dates.py` owns
every computation. Built to the repair standard: tools trialled before
the plan, then four adversarial reviewers with constructed triggers,
then a fix pass — 20 findings, every fix verified by execution.

## The one honest sentence about the engine contract

**In the committed engine, the seat has no consumer yet.** Verified by
execution against `git show HEAD:server/sdg/dates.py`: `read()` (words
in, filter out) is the only wired door — `resolve()` has zero callers,
`holidays()` is only reached from inside `read()`, and worse than
unconsumed, numeric dates are MISCONSUMED today: `read("the notes from
26/11/2024")` returns the whole YEAR 2024 (the `_YEAR` pattern eats the
tail). The integration that makes this seat live is a named part of the
graph rework's landing, with this checklist to re-verify then:

- a `resolve()` caller wired to the seat's named spans (the 14 forms it
  already computes);
- a numeric-date reader ordered BEFORE `_YEAR`, claiming the whole
  separator-digit token, taking each language's day-first convention
  from its `dates.yaml` (new key), and honouring this plan's
  decidability rule; `ambiguous` must short-circuit to the ask-which
  behaviour, never fall through to `_YEAR`;
- a label→`holidays()` door with key normalisation (`new_year` vs the
  yaml's "new year") and a year rule (nearest past occurrence unless
  the question says otherwise);
- shape readers for `weeks_ago`/`months_ago`/`range` and month-first /
  abbreviated month names, today absent (`read("2 nov 2026")` currently
  answers year-2026).

**Amended 2026-08-27 (SDG opendata plan, change 10).** Four of those
shape readers have landed in `sdg/dates.py`, ordered BEFORE `_YEAR` as
this plan requires: `range` (a span of years, `dal {from} al {to}`),
`months_ago`, `years_ago`, and a new form this vocabulary did not have —
**`last_n_periods`**, written in `dates.yaml` as `last_n_years` and
`last_n_months` because a language does not inflect the two units the
same way. "The last 5 years" resolves counting the current year in
(2022–2026 asked in 2026), which is what a reader means and what every
statistical office publishes; a campaign generating this form has to
label it that way or the seat learns an off-by-one.

**Amended 2026-08-27 (evening), measured on 1,640 temporal phrases
readers actually wrote** (`data/raw_temporal.jsonl`, each row carrying
the phrase that made it temporal): the words door read **71%** of them
and missed 29%, and the misses were not exotic — "domani", "mañana",
"morgen", "questa settimana", "este mes", "l'anno scorso". Every one is
arithmetic `resolve()` already did; what was missing was a KEY to name
it, so the phrase passed and the question was answered as if it carried
no date. Landed, with tests and vocabularies in all five languages:

- `tomorrow`, `this_week`, `this_month`, `this_year`, `last_year`;
- `weeks_ago` — the blocker this plan named — with `days_ago`,
  `last_n_days` and `last_n_weeks` beside it;
- `numbers`, each language's own words for a count, so "due mesi fa"
  counts as surely as "2 mesi fa" (this alone was why "un anno fa" fell
  through);
- `recently`, a word that names a stretch without measuring one mapped
  to the days THIS workspace decides it reaches back. Read LAST, after
  every form that states an edge: a question naming both "il mese
  scorso" and "ultimamente" means the month, because what is measured
  wins over what is felt.

Coverage went **71% → 83%**. The residue was classified: **93% are open
forms** — "avant la rentrée des classes", "last quarter", "quello
precedente alla festa di fine anno" — and **7% are counted** shapes the
vocabulary can still absorb. That 93% is this seat's whole remaining
job, and it is a smaller and sharper job than when this plan was
written.

**Two consequences for the campaign, both binding.**

1. `date_gates.py` counted `domani`, `quest'anno`, `l'altro ieri` as
   READER GAPS — "read by no vocabulary" — and kept those rows
   ungated. That sentence is now false for the first two. Every form
   the vocabulary declares by name must be gated EXACTLY (`read` ==
   `resolve(form)`) before the campaign runs, or the seat learns a
   label the engine reads as a different day, which is the one failure
   this seat exists to prevent. Re-measure the gap count first: it is
   the vocabulary work's number, and it moved.
2. The vague stretches are **out of this seat's vocabulary**. Naming
   "ultimamente" is not naming a form: it is deciding a span, and that
   decision belongs to the workspace file where a reader can see and
   change it. A seat that learned to answer `recently` would be
   answering a policy question with a model.

Still absent, and still blocking an end-to-end loop: the numeric-date
reader with its decidability rule, month-first and abbreviated month
names, and the label→`holidays()` door. The phrases
for every landed form live in each workspace's own `dates.yaml`, and
`python -m sdg.workspace_migrate` now merges new keys into a reader's
copy without touching their values, so a workspace seeded earlier
learns them.

("Le ultime notizie" is not a date form: the web search names such
phrases in its own tool.yaml and the freshness they ask for, so the
seat never sees them as a date.)

Until that lands, the campaign builds the DATASET, and nothing here
signs off an end-to-end loop.

## The vocabulary: 25 forms, each one consumable in principle

The adversarial pass removed five labels that could never resolve:
`this_morning`/`this_evening`/`tonight` collapse into `today` (the
engine stores days, not clocks — `resolve()` returns the identical
filter for all four, and in it/fr/es one word covers two of them, so
distinct labels were a coin flip), and `national_holiday`/
`public_holiday` are gone (they name no day even in principle; a civic
day people call by name goes through the words door).

Counted weekdays ("due venerdì fa") are BANNED from generation and
both judges treat them as unclassifiable: no form carries them, and the
nearest form (`last_weekday` = most recent) would be silently a week
wrong — the exact failure mode this seat exists to prevent. If they
matter, they become a new form with their own future reader, never a
squeeze into an existing one.

## The decidability rule and the convention policy

Ambiguity is a property of ENGLISH. The other four languages write
numeric dates one fixed way (day first), so `03.08.2026` in a German
question is the 3rd of August, settled — teaching the seat to ask
"which order?" there is false uncertainty, the mirror image of false
confidence. Therefore:

- **unclear family: English only**, full budget (75 cells);
- decidable = month as a word, or ISO four-digit-year-first, or day
  over twelve, or day and month EQUAL (`7/7/26` reads the same either
  way), or any numeric date in a fixed-convention language;
- ambiguous = an ENGLISH numeric date, day and month both ≤12 and
  different;
- the digits maker enforces "different" in every branch, including the
  year-first one where a year-LAST reader sees (year, day) as its
  day/month pair — verified over all 1,500 campaign seeds: zero equal
  effective pairs.

## The tools, current state

**`pipeline/gap_dates.py`** — generator. `cell_plan()` is the one
arithmetic (1,250 batches of 12), shared with the builder's guards.
Resumable by cell (sidecar named after the target), dedup against its
own file, probes the 27B with real work, aborts after 5 straight
failures. Post-review hardening: rows are flushed BEFORE the cell is
marked (a kill between the two regenerates and dedups, never loses);
zero-parse cells stay unmarked and retry; a torn tail is physically cut
back before any append; `parse()` refuses glued lines (`=>` exactly
once), strips numbering, and rejects label tokens inside the question.

**`pipeline/date_gates.py`** (2026-08-26) — the deterministic gates a
parsed row passes before it is written, the same self-correcting shape
the translator has (a gate that refuses, a resume that regenerates the
short cell, a file that says why): the question must be in the cell's
language; a `none` question must carry NO date for the engine's own
reader (`sdg.dates.read`, the same vocabularies the reward uses); a
form the language's `dates.yaml` declares by name (yesterday, today,
last_week, last_month) must be read by that reader EXACTLY as
labelled (`read` == `resolve(form)`), so the seat never learns a
phrase the engine reads as a different day. Refused rows go to
`data/refused_dates.jsonl` with the reason. Every other form is a
**reader gap** — counted, kept, never refused: measured before wiring,
"domani", "quest'anno", "l'altro ieri" are read by no vocabulary and
"avant-hier" reads as "hier"; the seat exists to name what the reader
cannot spell yet, and a gate there would empty its own cells. The gap
count printed at the end is the vocabulary work's number. One gap it
found was fixed on the spot: German `last_week` lacked "letzten woche".

**`pipeline/judge_dates.py`** — label stability, two blind wordings
must both agree with the generator. Post-review: the pool is shuffled
(seeded) before batching, so no judge prompt ever sees twelve
same-family questions to herd on; torn tails are cut, not glued onto.
Judge prompts carry the full corrected rule set, including worked
identifier examples ("la riunione del 12.4.22" is a date, "il decreto
12.4.22" is a code).

And the house rule, applied where it bit: **where the rule is
computable, the code decides, never the model.** Measured on the
corrected smoke, one wording read `date` on 7 of 12 genuinely ambiguous
strings — the model applies the decidability rule by habit, not by the
letter. So for the unclear family the wordings answer only what needs
judgment (date-or-identifier: a `none` verdict drops the row) and
`gap_dates.undecidable()` — the rule as code — decides
ambiguous-vs-date. The mirror check refuses any English `date` row
whose string the rule calls undecidable. Unclear keep went 25% → 83%,
with the two surviving drops being real identifiers.

**`train/build_dates.py`** — the mix. Guards against `cell_plan`
itself: every (language, family) cell ≥30% of its planned rows
(measured yields leave room: parse ~0.91 × judge ~0.80), every FORM
≥20 kept rows (family shares can look perfect while one colloquial form
went extinct), vocabulary closed. **Split membership is a stable hash
of the message** — appending more judged rows can never move
yesterday's test into today's train (constructed before the fix: one
appended row moved 362/500 test rows into train). Partial builds stamp
PARTIAL and withhold iters.txt, so the training step has nothing to
read. Test rows keep lang/family/form for the gate script.

**`train/gate_dates_forms.py`** — the acceptance gates, executable,
exit code 1 on any failure. **`train/config_dates.yaml`** — iters: 0 on
purpose; only iters.txt from a complete build fills it.

## The campaign

    # ~9 h measured (28 rows/min at 3 workers), resumable by cell:
    uv run --with httpx python pipeline/gap_dates.py --target 15000 --workers 3

    # BEFORE the full judge pass: judge a few hundred rows and read the
    # per-family keep rates. Pre-registered fallback: if the TRAP family
    # keeps under 60% even with the strengthened identifier rules, traps
    # switch to a one-wording rule (their `none` label is structural)
    # and the plan records the switch. Then the full pass:
    uv run --with httpx python pipeline/judge_dates.py --workers 3

    # guards confirm completeness against the cell plan (or refuse):
    uv run python train/build_dates.py

    test ! -e train/data_dates/PARTIAL
    test ! -e runs/gemma3-270m-dates-v1 || mv runs/gemma3-270m-dates-v1 \
        runs/gemma3-270m-dates-v1.old-$(date +%s)
    # set iters from train/data_dates/iters.txt (config holds 0 so a
    # skipped step fails loudly), then:
    uv run --with mlx-lm==0.31.3 python -m mlx_lm lora -c train/config_dates.yaml

    # the gates, every checkpoint of the run in one table:
    cd train && uv run --with "mlx-lm==0.31.3" python gate_dates_forms.py \
        --run-dir ../runs/gemma3-270m-dates-v1

## GRPO — the same pipeline as the repair seat, a different reward

Both seats run `mlx-finetune-pipeline/grpo_train.py` on the same prompt
surface (identity template: BOS + `{Language}: {message}\n=>\n`), the
same K=6 / ε=0.2 / β=0.05 (k3 against the frozen SFT) / lr 1e-6 / LoRA
r=32, α=64 recipe — the paper's (arXiv:2509.13081) — the same stride of
checkpoints, and choose the checkpoint on their own held-out gate, never
on the run's reward. Sampling temperature is the paper's 0.7 here; the
repair's round two ran 1.0 with no measurement behind the change, and
its round three inherits 0.7 unless one is made. What differs is only what the reward reads:
the repair seat is paid for what the router would EXECUTE (`routing`);
this seat is paid for naming the right form (`exact_match_line`: the
first line of the answer against the form, read exactly as the gate reads
it, so the two cannot disagree).

    # the SFT winner, fused into MLX weights — the GRPO's reference and
    # starting point (this is how train/model-v15 was made: mlx_lm fuse
    # keeps the identity chat template, so the surface stays byte-identical;
    # fuse-repair-model is the OTHER fusion, to GGUF, for serving only):
    uv run --with mlx-lm==0.31.3 python -m mlx_lm fuse --model train/model \
        --adapter-path runs/gemma3-270m-dates-v1/<winner> \
        --save-path train/model-dates-v1

    # build_dates.py already wrote train/data_dates/grpo_train.jsonl from
    # the SAME train split (no test row ever reaches the GRPO); set
    # n_iters = train_rows // 6 in the config (it holds 0 so a skipped
    # step fails loudly), then:
    cd ~/progetti/mlx-finetune-pipeline && uv run --with mlx-lm==0.31.3 \
        --with py3langid python grpo_train.py --config configs/config_grpo_dates.yaml

    # the gates on every stride, with the no-adapter row as the bar:
    cd train && uv run --with "mlx-lm==0.31.3" python gate_dates_forms.py \
        --run-dir ../runs/grpo-dates-v1 --model model-dates-v1

**Checkpoint rule, pre-registered before any run:** among the checkpoints
that pass all four gates below, the highest exact form accuracy wins, and
none wins unless it beats the no-adapter row (the fused SFT). A GRPO that
did not improve on its SFT is not served for having run. The one risk the
reward cannot see on its own: with a single-token reward, `none` is the
answer that is right most often, and a policy can drift toward it — gate 1
(invention) does not catch that, gates 2 and 3 (ambiguity discipline,
per-language accuracy) do, which is why the rule reads all four and not
the accuracy alone.

## Acceptance, pre-registered

On the hash-held-out test split, greedy, via `gate_dates_forms.py`:

1. invention on none-gold rows ≤ 2% (the measured failure this seat
   exists to fix was a 4B inventing `month` for "il prezzo del rame");
2. `ambiguous` answered on ambiguous-gold ≥ 90%, AND `ambiguous` on
   date-gold ≤ 5% (hedging is guessing's mirror);
3. exact form accuracy ≥ 90% overall and ≥ 85% in EVERY language;
4. one failed gate = the candidate is out, whatever the others say.

Checkpoint choice on these gates, never on val loss. The temporal L1
rows in the REPAIR mix are a different contract (rewriting, not naming)
and no number here compares to them.

## Trials record (corrected pipeline, end to end)

- 360-target smoke under the corrected rules: 309 unique rows (86%
  parse yield), all five languages, unclear English-only as planned,
  zero banned forms, zero decidability violations in the English
  absolutes.
- Judge on the smoke: keep 259/309 (83.8%) — per family: nothing 92%,
  relative 90%, absolute 89%, unclear 83% (after the deterministic
  gate; 25% before it), holiday 78%, trap 70%. Trap sits above the
  pre-registered 60% fallback threshold, so the two-wording rule
  stands for traps. Both planted identifiers were killed by both
  wordings.
- Builder on the judged smoke: the campaign guards refuse (exit 1) with
  the per-cell and per-form tables; `--allow-partial` builds with
  PARTIAL stamped and iters.txt withheld.
- Split permanence proved: rebuild after appending a row keeps test A ⊆
  test B with zero rows leaked into train or valid (thresholds are
  target-anchored, so membership never moves as the judged file grows).
- Unit-verified with the reviewers' constructed attacks: glued-line
  parse, label leakage, numbering, equal effective pairs over 1,500
  seeds, torn-tail healing, cell-plan shape (unclear en-only, 1,250
  cells), `undecidable()` on both sides of every rule clause.
- The earlier flawed-guidance artifacts stay quarantined
  (`data/*.flawed-guidance.jsonl`); the 28 rows/min pace (~9 h at 3
  workers) is unchanged by the fixes.
