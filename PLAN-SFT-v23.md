# SFT v23: a revised corpus before any GRPO

Written 30 September 2026, before any v23 row is audited, generated or trained on. Every phase runs
on Opus 5.5. The GRPO of `PLAN-GRPO-v22.md` waits for this round's verdict and starts from its winner.

## Why

The review of 30 Sep found wrong targets in the data v22 was trained on, in both the inherited
corpus and the v22 rows, and a selection that never read the v22 rows:

- `NO_REQUEST` for explicit requests: "Non ho capito, ripeti?" (`data/rows_v22.jsonl:476`, twice in
  train), "quando chiude la biblioteca comunale?" (inherited);
- invented actions: a laundry and glass-recycling message whose target adds booking a weight room and
  cancelling Netflix;
- dropped constraints: three addresses lost from three real-estate requests, "yesterday" lost from an
  iPhone question;
- `train/build_v21.py` keeps every `NO_REQUEST` unchecked and drops a number only when one is lost
  AND one added; `pipeline/route_v22.py` checks no dropped name and no negative;
- `train/pick_checkpoint.py` swept the first 250 validation rows, all from the base corpus: the 111
  v22 rows sat at the end, unseen by the sweep;
- v22 rewrote "incidenti stradali per regione" as "statistiche sui veicoli stradali per regione" and
  the bench counted it exact, and on a long unsupported message (an optimisation exercise) it
  repeated an invented "statistiche sulla domanda di capitale" seven times.

A capability reached is not a request understood. This round fixes the supervision first.

The v22 plan's "Dates stay out" was wrong: the dates seat computes a day, the repair must keep every
date phrase of the message in the request it belongs to.

## Phase 1 — deterministic audit of every row (about 1 h)

`train/audit_v23.py` reads the v19 corpus (`train/data_v19`, from the HF dataset) and
`data/rows_v22.jsonl` and writes `data/audit_v23.jsonl`, one record per row with its source and
every flag:

- `number_lost`, `number_added` (each on its own, outside a numbered list's markers);
- `date_lost`: a date phrase of the message found with `data/date_words` absent from every line;
- `name_lost`, `name_added`: a capitalised word past the first of the message missing from every
  line, or one in a line the message does not contain (case-folded);
- `repeated_line`, `wrong_language`, `template_leak`;
- `no_request`, `multi` (more than one line).

## Phase 2 — the judge (35B, one night)

Qwen3.6-35B-A3B served by hand, greedy, thinking off, several parallel slots. The prompt is
`prompts/judge_v23.md`. For one message and its target it answers in fixed lines:

    ASKS: yes | no
    LINES: one of keep | invented | altered per target line, in order
    MISSING: none | the requests the target leaves out
    CONSTRAINTS: kept | lost
    VERDICT: ok | fix | drop
    FIX: the corrected target lines, or NO_REQUEST (only when VERDICT is fix)

`pipeline/judge_v23.py` judges every `NO_REQUEST` row, every multi-line row, every row with a
phase-1 flag, every v22 row, and 2,000 other rows drawn at random, whose verdicts estimate the error
rate of the rows not judged. It resumes by itself and writes `data/judged_v23.jsonl`.

A `fix` is applied only when the corrected target passes phase 1 with no flag; otherwise the row is
dropped. A `drop` is dropped. Every change is kept with its reason in `data/revised_v23.jsonl`,
nothing is edited in silence.

## Phase 3 — the gaps (35B, about 2 h)

New families in `pipeline/generate_roster.py`, Italian and English, over the SDG roster:

| family | teaches |
|---|---|
| `same` | two or three requests to the SAME capability, each with its own object, place or year |
| `correction` | the reader corrects themselves; only the corrected request becomes a line |
| `reference` | "ripeti", "confrontalo", "ricordalo", "rispondi meglio": requests about the conversation, kept as requests |
| `dates` | one date shared by two requests (repeated in both lines) or two distinct dates (each in its own line) |
| `pair` | minimal pairs: "ok grazie" (NO_REQUEST) beside "ok grazie, ora riassumi" (a request) |
| `unsupported` | a long request no capability serves (a calculation, a translation, an opinion): restated faithfully, never turned into a capability's vocabulary |

`pipeline/route_v23.py`: the fidelity check drops a row that loses or adds a number, a date phrase or
a name; the routing check applies to supported families only; `unsupported` rows are kept only when
no line is confident on the roster. Every kept row then passes the phase-2 judge.

## Phase 4 — build (about 30 min)

`train/build_v23.py`: the revised base plus the revised v22 rows and the v23 rows, new rows repeated
twice. Validation: one row in twenty of EVERY source, chosen by hash, the whole file shuffled with a
fixed seed. Test: the revised v21 test split. `iters.txt` holds two epochs.

## Phase 5 — train and select (about 3 h)

The v22 recipe from the base model (`train/model`), `train/config_v23.yaml`. Selection:
`train/pick_checkpoint.py` on the shuffled validation, sweep of 400 rows, finalists on the whole
file, ranked by exact match minus the completions carrying a phase-1 flag (a completion that drops or
adds a number, a date or a name costs one), so a checkpoint cannot win on wording while losing
constraints.

## Phase 6 — acceptance against v22

Measured the same day, same llama-server build and greedy call, v22 first. New probes
`train/probes_v23.jsonl`, written with this plan and never shown to any generator or judge, cover
the phase-3 families. v23 replaces v22 only if every line holds:

| set | condition |
|---|---|
| routing Chat, 481 real | exact not below v22 (159); harm not above 12 |
| routing Chat, 481 real | faithful exact (exact AND no phase-1 flag on the lines) above v22's, paired sign test p < 0.05 |
| reward environment, 900 | `data` (day lost) below v22's 125; harm, `lingua` not above v22; exact not below v22 |
| test split, revised | exact not below v22 |
| probes v22 and v23 | requests passing above v22 on v23 probes, not below v22 on v22 probes; no family below v22; negatives not below v22 |
| the unsupported message | no repeated line and no invented capability vocabulary on the optimisation exercise of 30 Sep |

A failed line keeps v22 and names it. Passing, v23 follows the v22 release path.

## Also in this round

`server/sdg/repair_flow.py` drops repeated lines of a draft before routing them (SDG PR, unit test).

## Result, 1 October 2026: v23 rejected, v22 stays

Data as built (`train/build_v23.py`): train 88,140 (v19 rows 79,042 after 5,537 judge fixes and 3,777
drops; v22 rows 2,450 after 994 fixes; 1,977 gap rows; 311 curated train rows; new rows twice),
valid 1,163 shuffled, test 956 revised, final 15 curated. The judge was stopped at 21,152 of 32,860
rows: it was reliable on sentinels, rule-flagged rows and v22 rows, noisy on clean rows (fixes often
identical or stylistic), so its fixes were applied only there. Checkpoint 17800 chosen on the whole
validation (328/1163 exact, 24 unfaithful, unfaithful now counted against the target).

| | v22 | v23 |
|---|---|---|
| routing Chat, 481 real: exact / faithful exact / harm | 159 / 159 / 12 | 140 / 139 / 14 |
| routing Chat, paired | | 1 won, 21 lost (p 0.00001) |
| probes v23, requests | 79 | 83 |
| probes v22, requests | 52 | 52 |
| families below v22 | | news, topic, correction (one probe each) |
| the optimisation exercise | fails | passes |

The rule fails on its first line; the remaining phases were stopped. Of the 20 real questions lost,
17 are Open Data statistics: v22 restated them as "Cerca le statistiche su …", which crosses the
bars, while v23 echoes the question, faithful but below them. The judge's "add nothing" rule turned
those restatements into echoes. Faithful and routable pull apart: the target to teach keeps every
constraint AND the form the router recognises. That trade is what the GRPO's route and fidelity
terms are for, starting from v22. v23's weights went to the Trash.
