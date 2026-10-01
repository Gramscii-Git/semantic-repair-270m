# GRPO on v22: pay the requests the Chat admits, whole and faithful

Written 30 September 2026, before any reward code, data split or run exists. Every phase runs on
Opus 5.5: run `/model` and pick Opus at the start of each phase. Nothing here starts by itself; every
run is launched and watched explicitly.

## What it is for, and what it cannot certify

v22 is served (HF `acc30fd4`, SDG #320). What it still gets wrong, measured on 30 Sep:

- 80 request probes: 15 lines route to another capability, 10 wrong `NO_REQUEST`, 3 names changed
  (`nuoro` → `nuvole`, `oristano` → `Orvieto`, `iglesias` → `iglie`);
- the 48 multi-capability real questions: 0 exact, 10 safe, 34 abstentions, 4 harm;
- 900-task reward environment: the day lost in 125 tasks (v19: 112), exact 56 (v19: 59).

The SFT imitates target rewrites; the router, not the reader, decides whether a rewrite is usable.
A GRPO pays the rewrite for what the Chat would admit, so it can reduce wrong `NO_REQUEST`, wrong
capabilities, partial compound answers, and, if they are paid for, lost names, numbers and days.
It may also lift some of the 66 real questions whose right capability comes first but below the
bars: a better rewrite can cross them. It cannot touch questions the router places without calling
the repair.

The "routing Chat" bench below is the Chat's routing and admission with an empty document scope. It
does not run tools, memory, follow-ups or artifacts, and a promotion certifies nothing beyond it.

## Phase 1 — reward (Opus 5.5, about 4 h)

`train/reward_v22.py`, in this repo: `score(text, task) -> dict[str, float]`, every term computed on
its own (never through `routing_reward.verdict_of`, which returns `lingua` before `data` and hides a
lost day behind a wrong language), plus the weighted sum.

**Admission is the Chat's.** A completion's lines are routed with `routing_reward.Router` and the
served bars. It executes only when every line is confident and allowed, as
`server/sdg/chat/admission.py` requires; otherwise nothing executes. Gold is a multiset of
capabilities, one entry per request, where the task carries one per request (SDG-roster rows); a
task from `grpo_train_v2` carries a set, and its reward counts a set (a stated limit of that pool).

| term | value | weight |
|---|---|---|
| `route` | gold empty: +1 if nothing executes, −1 otherwise. Gold present and admitted: −1 if any line executes outside gold (this replaces coverage), else the multiset coverage `|executed ∩ gold| / |gold|`. Gold present, not admitted: 0 | 1.0 |
| `fidelity` | −1 if a line adds a number or a capitalised word the message does not contain (case-folded), or the completion drops a number of the message; for SDG-roster rows also if it drops a name the target lines carry (the case of `nuoro`, which the message writes lowercase) | 0.5 |
| `language` | −1 if any line is not in the task's language | 1.0 |
| `day` | −1 if the message names a day (`time_said`) and no line keeps it; for SDG-roster rows with one target line per request, each request's own day must stay in its own line | 0.5 |
| `echo` | −1 if `is_echo(lines, message)` and the completion is not admitted with the whole gold: an echo that routes whole is a right answer, one that does not is paid nothing for copying | 0.3 |

What `fidelity` does not check: that "Roma 2023 and Milano 2024" keeps each year with its city.
Pairing is not measured by any term and the plan does not claim it.

Unit tests, `train/test_reward_v22.py`, run with
`uv run --with pytest --with numpy pytest train/test_reward_v22.py -q`: one hand-written case per
term and per branch (an abstention on empty gold, a harm replacing coverage, a line not admitted
beside a confident one, two requests of one capability with one kept, a lowercase name changed, a
wrong language with a lost day scoring both penalties, an echo admitted whole and one not).

## Phase 2 — calibration, as a loss and as a measure (Opus 5.5, about 1.5 h)

A reward that depends only on the prompt is the same for every candidate of a group and cancels in
the group-normalised advantage. Calibration is therefore an auxiliary loss, outside the reward:

    L_cal = λ · mean over the batch's prompts of (p_θ(NO | prompt) − y)²,   λ = 0.1

`p_θ(NO | prompt)` is the policy's probability of the token `NO` (id 7018) as the first completion
token, read from the full softmax at that position; y = 1 when the gold is empty. The calibrated
quantity is that first token, not the whole sentinel: after `NO` the rest of `NO_REQUEST` had
probability 0.99994 on the question inspected on 30 Sep, and phase 2 measures that continuation on
every dev question before relying on it. No gold target of the corpora may start with the token
`NO`: the builder refuses a row that does.

The measure is rebuilt the same way: `train/calibrate_v22.py` reads `p(NO)` for every question from
the MLX weights' full first-token distribution (not from llama-server's top five, and not only where
the answer was the sentinel) and reports the Brier score and a ten-bin expected calibration error
over all questions of a set.

## Phase 3 — trainer (Opus 5.5, about 1.5 h)

A local copy of `mlx-finetune-pipeline/grpo_train.py`, declared in the run's config:

- `reward: repair_v22`; every term's mean is logged per iteration, beside `L_cal` and the fraction
  of tokens clipped;
- **two optimisation steps per generated batch** (μ = 2). With one update per generation, as the
  pipeline does today, π_old is π_θ, the ratio is 1 and no clip ever binds; the second step is what
  makes a clip real. Clip ε_low 0.2, ε_high 0.28 (DAPO's clip-higher), and the logged clip fraction
  shows whether it acts;
- the surrogate stays averaged per sequence: completions are one to three short lines, and DAPO's
  token-level averaging was measured on long reasoning, not here;
- **dynamic sampling**: prompts are drawn until the batch holds B groups whose K rewards are not all
  equal, at most 4·B draws; if the cap is reached the step runs on the informative groups it has and
  logs how many; a step with none is skipped and logged;
- KL against the frozen v22, β 0.02. Whether it holds the language is read from the `language` term
  during the run, not assumed.

Unit tests in `train/test_grpo_v22.py`: the clip bounds on fixed ratios, that the second step's ratio
differs from 1 on a toy model, the dynamic-sampling cap and skip, and `L_cal` on a fixed distribution.

## Phase 4 — three disjoint sets (Opus 5.5, about 1.5 h)

`train/build_grpo_v22.py` writes `train/data_grpo_v22/{train,select,accept_env}.jsonl` and a
`split_report.json`:

- **by graph**, not by row: the graphs of `reward_tasks.jsonl` / `grpo_train_v2.jsonl` /
  `grpo_holdout.jsonl` are split 75 / 10 / 15 into train, selection and acceptance, so a paraphrase
  of a training task cannot sit in another set;
- `train` also takes the 2,515 `rows_v22` as SDG-roster tasks (gold per line, empty for
  acknowledgements). v22 saw 2,404 of them in its SFT: they are adaptation material, never used to
  select or accept;
- `select` also takes half of the Italian and English dev questions (`bench/dev/it-live`, split by
  `cell`), for the routing-Chat measure during selection;
- acceptance is `accept_env` (a new 900-task draw from the acceptance graphs only, drawn as
  `score_on_env.py` draws), the other half of the dev questions, the 481 real questions, the 100
  probes and the SFT test split;
- overlap is checked and written in the report: trigram overlap ≥ 0.6 and embedding cosine ≥ 0.92
  between every train row and every selection and acceptance item, the 481 real questions, the probes
  and the SFT test split; the builder refuses to write if any pair crosses either bar.

## Phase 5 — smoke run (Opus 5.5, about 30 min)

20 iterations, `save_every: 10`. It reports seconds per step, each term's mean and variance, the
share of groups with non-zero reward variance, the clip fraction and `L_cal`. Stop and diagnose,
without launching phase 6, when a step takes over 20 s (the night run would pass 5 h), when `route`
or `fidelity` has zero variance across all groups, or when the clip fraction is zero on the second
steps. A term that stays at zero because nothing violates it (`language`, say) is not a stop.

## Phase 6 — the run (unattended, about 4–5 h, best at night)

From the v22 BF16 weights (`train/model-v22`), LoRA r 32, scale 2, all 18 blocks, dropout 0, K 6,
temperature 0.7, learning rate 1e-6, batch 2, 1,000 iterations, `save_every: 100`. Before launch,
the frozen state is written to `runs/grpo-v22/frozen.json`: the SDG commit, the workspace and plugin
hashes, the bars of each language, the model revisions. If any of them changes before phase 8, v22
is measured again on the new state before any comparison.

## Phase 7 — checkpoint choice (Opus 5.5, about 1.5 h)

On `select` only. Among the checkpoints whose `harm`, `lingua` and `data` are each no higher than
v22's on `select`, the highest `exact + exact_multi` on the selection graphs plus exact on the
selection dev questions through routing-Chat admission; ties by fewer `echo`, then fewer `abstain`.
`safe` is reported, never summed in.

## Phase 8 — acceptance against v22 (Opus 5.5, about 1.5 h)

`train/accept_v22.py` extended to the new sets, v22 first, same llama-server build and greedy call.
The GRPO replaces v22 only if every line holds; each is read on its own, no composite score decides:

| set | condition |
|---|---|
| routing Chat, 481 real | exact above v22 (159) with paired exact wins over losses at p < 0.05 (exact two-sided sign test); harm not above 12 |
| routing Chat, 48 multi-capability | exact not below v22 (0) and safe not below v22 (10) |
| routing Chat, dev acceptance half | exact not below v22 |
| `accept_env`, 900 | exact, `exact_multi` not below v22; harm, `lingua`, `data` not above v22 |
| probes | each family's passes not below v22's; negatives 20 of 20; request probes also passing with a confident route not below v22's |
| probes, names | names kept not below v22's |
| SFT test split | exact not below 263 |
| calibration, dev acceptance half | Brier strictly below v22's; the ECE reported |

A failed line keeps v22 and names the line. Promotion is the v22 path: GGUF Q8_0, the HF card with
the measured numbers and these limits, an SDG PR pinning the new revision and sha256, pull, restart.

## Time

About a day and a half of attended work (phases 1–5, 7, 8) and the 4–5 h run, best overnight.

## Inputs from SFT v23 (1 October 2026)

The GRPO starts from v22: v23 was rejected (`PLAN-SFT-v23.md`, Result).

- `fidelity` checks numbers, names and date phrases against the message and the target, the way
  `train/pick_checkpoint.py:unfaithful` does since 1 Oct (a value is lost only when the target keeps
  it, so a retracted value or a list marker is not a loss). It never penalises the words of the
  request's kind: "Cerca le statistiche su …" is what makes a statistics question routable, and
  v23 lost 17 real questions by echoing them instead.
- SDG-roster tasks for training also come from the v23 gap rows (`data/gap_v23_audit.jsonl`, gold
  per line) and the curated pairs reserved for train; the curated selection and final rows keep
  their reserved splits.
- Acceptance uses `train/accept_v23.py`: probes v22 and v23, the optimisation exercise, the curated
  final rows, and faithful exact on the routing Chat.

## First run, 1 October 2026: collapse to NO_REQUEST, reward corrected

The first 1000-step run was stopped at step 223. Its checkpoint 100 answered NO_REQUEST on 73 of 80
selection tasks against v22's 19, and exact fell from 7 to 1; 47 of 223 steps found no informative
group. The cause was the reward: with a request present, a rewrite below the bars and a NO_REQUEST
both earned route 0, but only the rewrite could lose fidelity, language or day points, so abstaining
was never worse and often better. Corrected before any new run:

- a request present and the answer NO_REQUEST: route -1;
- a request present, lines not admitted: 0.25 x the multiset coverage of the lines' top winners, a
  gradient toward routable wording that is far below an admitted answer;
- a skipped step still writes its scheduled checkpoint;
- the smoke run is 100 steps, and its checkpoint 100 must not answer NO_REQUEST on more of 80
  selection tasks than v22 does, nor score fewer exact, before the night run starts.

## Result, 1 October 2026: no checkpoint admitted, v22 stays

Run 2 (corrected reward, 1000 steps, no skipped step) chosen on the selection sets (538 reward
environment tasks from held-out domains, 266 SDG dev questions), each checkpoint against v22:

| | exact | exact_multi | harm | day lost | language | abstain | echo |
|---|---|---|---|---|---|---|---|
| v22 | 83 | 1 | 5 | 35 | 1 | 671 | 184 |
| 100 | 94 | 1 | 13 | 49 | 3 | 635 | 152 |
| 200 | 89 | 1 | 8 | 48 | 0 | 650 | 148 |
| 300 | 82 | 2 | 11 | 46 | 0 | 654 | 140 |
| 400 | 86 | 1 | 13 | 44 | 1 | 650 | 135 |
| 500 | 82 | 1 | 12 | 43 | 1 | 657 | 132 |
| 600 | 84 | 1 | 12 | 45 | 1 | 653 | 131 |
| 700 | 84 | 2 | 11 | 46 | 1 | 652 | 128 |
| 800 | 88 | 3 | 11 | 41 | 1 | 653 | 126 |
| 900 | 91 | 3 | 14 | 45 | 1 | 643 | 117 |
| 1000 | 85 | 1 | 11 | 40 | 1 | 657 | 115 |

Every checkpoint echoes less and abstains less than v22 and some score a few more exact answers, but
all of them execute wrongly more often and lose more days: none passes the rule (harm, language and
day lost no higher than v22), so phase 8 did not run. The reward bought boldness without the brakes
to hold it: `day` weighed half of `route`, and a wrong execution cost no more than an abstention
that routed nothing. A further round would need those terms reweighted and a route term that
charges a wrong execution beyond the -1 it replaces; the measured headroom (a few exact answers on
804 tasks) does not justify it before the router's own levers.
