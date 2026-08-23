# Round two: what the numbers say to change

Round one is measured. On 250 held-out tasks the model went from the bare
SFT to the GRPO winner like this:

| | exact | safe | silent | wrong | splits |
|---|---|---|---|---|---|
| SFT, no adapter | 103 | 13 | 129 | 5 | 10/35 |
| GRPO, best checkpoint | 123 | 14 | 110 | 3 | 18/35 |

Everything below follows from that table and from four measurements taken
on **2026-08-22**: three on the live engine, one a full inventory of every
dataset in this repository. Where a lever changed because of them, the old
reasoning is kept beside the new number, because a plan that quietly drops
what it used to believe teaches nothing.

---

## What was found on 2026-08-22, and what it cost

### The seat writes English, whatever it is told

On the Italian workspace, with `language: Italian` declared and handed to
the prompt at every mention:

    quali fatture sono ancora da pagare?  ->  what debts are still due
    che tempo fa domani a Milano?         ->  what time tomorrow morning
    fotografie del cuoio capelluto        ->  photos of the knee cap
    dammi le note di martedì scorso       ->  give me the notes of yesterday
    l'ultimo incontro prima di Pasqua     ->  the last meeting before Christmas

Three of the first four also change the question. The last two destroy the
temporal phrase outright: a weekday becomes "yesterday", Easter becomes
Christmas.

**What it costs the engine.** The router then compares an English line
against Italian capability descriptions. Measured on the same question,
`document-search` scores **0.2527** as typed and **0.1020** as rewritten:
a repair can halve the evidence of the capability that was already
winning.

**It is not the prompt.** The prompt's cross-language examples all point
at English, which is a plausible cause and this system had already
measured that the seat learns from examples rather than instructions. So
the examples were rewritten to point at Italian, same shape, and the seat
produced the same lines **word for word**. It is in the weights.

### The data cannot teach otherwise. One usable row in 75,906.

De-duplicated across every repair-shaped file:

| | rows |
|---|---|
| non-English source | 60,059 (79.1%) |
| of those, with a target at all | 51,189 |
| → English target | **45,476 (88.8%)** |
| → non-English target | 3,541 (6.9%) |

The 3,541 evaporates on inspection: 2,478 are verbatim copies of the
source, 428 near-copies, leaving **635 genuine same-language rewrites**,
of which the judge ACCEPTed **2**, of which one is a language-detector
false positive. **The genuine count is 1.**

In the file round one actually trained on (`train/data/train.jsonl`):
3,626 non-English-source rows, 1,987 with a target, **1,923 English, 1
non-English**.

Even the 37 hand-written `seed/golden.jsonl` rows are English-target only.
English is in the specification, not in the noise.

### The reward is English too, so fixing the data alone gets punished

`reward_graphs.json` holds 51,631 capability descriptions: **48,133
English (93.2%)**, 150 Italian, 40 Spanish, 22 German, 11 French.

`reward_tasks.jsonl`: **8,917 of 13,737 tasks (64.9%)** are a non-English
question routed against a graph whose descriptions are English. Per
language: French 99.9%, German 99.7%, Spanish 98.1%, Italian 97.0%.

So a model retrained to answer Italian in Italian would score **worse** on
the reward environment as it stands. L0 is two fixes, not one.

### The judge was deleting the behaviour round two wants

`judged_presto` 2,853 of 4,770 REJECT. `judged_oasst` 3,465 of 4,622.
`judged_massive` 3,787 of 5,990. The reasons are "Form", "Coverage",
"Fidelity", and the rejected rows are largely ones where the generator
left the request in the source language.

**L0 is not adding a missing behaviour. It is reversing a filter.**

### Curation cost seven exact matches

| arm | trained on | exact on the gate |
|---|---|---|
| v1, judged and curated | `dataset_v1.jsonl` (6,033) | 5 |
| raw | `tranche1_raw.jsonl`, **unjudged** | 10 |
| all | `raw_night.jsonl`, **unjudged** | 11 |
| all, checkpoint 12000 | same | **12** |

The two best arms were trained on unjudged generator output. This does not
prove judging is worthless; it proves **this judge, with this prompt, on
this data** removed more signal than noise. Round two must not re-run it
unchanged, and must not assume a bigger curated set is a better one.

---

## What must be known before anything is trained

Unchanged from round one and restated because it is the discipline that
made the table above readable: the gate is measured ONCE per candidate,
never during iteration, and the held-out set is never looked at while
choosing what to train.

---

## The levers, in order of expected value

### L0 — One language on the target side, five in the workspaces

The largest defect, and the only one that is a wrong ANSWER rather than a
missing one. Three parts, and all three are needed: fixing any one alone
leaves the others pulling against it.

**L0a, the data.** The 635 genuine same-language rewrites are the seed,
not the set. The volume has to come from the three harvested corpora whose
same-language rows the judge threw away: re-admit them by re-judging with
a prompt that treats same-language output as CORRECT, since that is what
the seat now needs. Expected recovery, from the reject counts: several
thousand rows, and they are already collected and already paid for.

**L0b, the reward environment.** `reward_graphs.json` has to carry graphs
whose descriptions are in the question's language. Cheapest honest route:
translate a stratified subset of the existing graphs rather than generate
new ones, so the capability semantics stay identical and only the surface
language moves — otherwise a language effect and a content effect arrive
together and nothing separates them.

**L0c, the reward function.** A rewrite in the wrong language must score
as a failure, not as a partial success. It cannot route: the router
compares it against descriptions it no longer shares a language with, and
the measured cost is half the evidence. The reward has to see language.

**Gate for L0:** on the held-out set, every non-English question produces
a non-English rewrite, and the routing score of the winning capability
does not fall relative to the question as typed. That second half is the
one that matters — a rewrite in the right language that routes worse is
still a bad rewrite.

### L1 — Temporal phrases survive the rewrite

New, and cheap to add to L0's data because it is the same rows.

The engine resolves dates **without a model**, exactly, in `dates.py`:
weekdays are arithmetic, months are ranges, Easter is the anonymous
Gregorian algorithm and is right in 2099. The seat must never compute a
date. What it must do is **not destroy the phrase that carries one**.

Measured today: "martedì scorso" became "yesterday", "prima di Pasqua"
became "before Christmas". Today that is survivable only because the
engine executes on the ORIGINAL text and never on the rewrite
(`repair_flow.py`: `requests = [original.query for _ in routes]`); the
rewrite is used for routing alone. That is a structural defence and it
holds — but it means every date question is currently routed on a mangled
phrase.

**What round two does:** training rows whose source carries a temporal
phrase and whose target carries the SAME phrase, in the same language,
untouched. The reward penalises a rewrite that drops, translates away or
substitutes a temporal expression.

**Gate:** a fixed set of date questions in five languages, each checked
for the phrase surviving verbatim. Easter must not become Christmas.

### L2 — Call the seat only where it can help

Not a training lever: an engine change the training must be measured
under. Included here because it changes what the training set should
contain.

Measured on 65 held-out questions the router does not resolve alone
(`semantic-deterministic-graph/bench/when_repair_helps.py`):

| gate | helps kept | wasted calls avoided |
|---|---|---|
| none | 23/23 | 0/40 |
| **winner's score >= 0.25** | **23/23** | **20/40** |
| winner's score >= 0.30 | 20/23 | 24/40 |

Below 0.25 the seat produced nothing in 20 tries out of 20. The training
set should therefore be weighted toward the questions the seat will
actually see: ones where something already scores above that floor and the
words are what is in the way, not ones where nothing covers the question.

Two hypotheses were refused getting here, and both are recorded so they
are not proposed again:

- **`improved` as a gate** is a tautology. It is `max(rewritten margin) >
  original margin`; the bench keeps only questions below
  `confident_margin`; a route is confident exactly when it clears that
  same threshold. A confident rewrite implies improved, always. As a gate
  it would keep 100% of the harm.
- **Kinship between the top two capabilities** does not separate: median
  0.647 where repair helps and 0.647 where it harms, at every threshold
  from 0.55 to 0.70.

### L3 — Abstention, resized by measurement

Round one's reading was that the model abstains far too often: 19 of 45
labelled fires, against a training set that is 37% NO_REQUEST where the
brief prescribed 15%.

**The NO_REQUEST half stands.** `dataset_v1.jsonl` is 37.1% NO_REQUEST.

**The multi-request half does not.** The old plan said to check whether
`grpo_train_v2.jsonl` asks for more than one capability near the 14% the
dev set shows, and to raise it if so. Measured: **20.6% in training
against 18.6% in dev**. Training already over-represents multi. Exposure
is not what is missing, so raising it further is not the lever it looked
like — the failure is elsewhere, and finding where is part of this round's
work rather than something to assume.

### L4 — SFT on the model's own successes over its current failures

Rejection sampling, with the reward as the filter and no judge model and
no human labels anywhere:

1. take every training task the current model fails;
2. sample K=8 continuations per task at temperature 0.8;
3. score each with the routing reward in `rewards.py`;
4. keep candidates that execute the gold exactly, or a strict subset with
   nothing outside;
5. cap kept candidates per task so an easy task cannot flood the mix.

Those pairs are supervised data whose targets are good *by the measure
that will later grade them*. The new SFT trains **from the base model**,
on the original mix plus this; GRPO runs on top of that. Training SFT on
top of the GRPO'd model would pull it back toward the policy round one
already left.

**With one change from the round-one version:** step 3 scores against the
reward AFTER L0c, so a rewrite in the wrong language cannot be kept as a
success.

### L5 — The seat now serves a subset, not a workspace

New, from the engine change of 2026-08-22. A chat can be anchored to some
graphs rather than all, and the repair re-routes inside that subset
(`route_graph(..., allowed)`).

Nothing about the rewrite itself depends on which capabilities are
available, and **it should stay that way**: a rewrite that changed
depending on what is reachable would be a second router, and the whole
design keeps rewriting and routing apart. What changes is the DISTRIBUTION
the seat sees — smaller candidate sets, so the questions it is called on
are more often genuinely ambiguous between two close capabilities and less
often unplaceable.

**What round two does about it:** nothing to the model, one thing to the
measurement. The gate should include tasks whose graph holds 2 to 4
capabilities, not only the wide ones, because that is now a shape the seat
meets in production.

---

## Data that exists and has never been used

Found by the inventory, listed because "we have no data" is not the
problem this round has:

| file | rows | why it was never used |
|---|---|---|
| `preference_pairs.jsonl` | 6,145 | no DPO stage ever ran; rows carry `first`/`second` with no preference direction recorded |
| `tranche2_judged.jsonl` | 7,380 | 9 to 13 rows overlap any curated set; effectively untouched |
| `wave1_multi_source.jsonl` | 3,443 | multi-intent rows, already identified |
| `dataset_pilot.jsonl` | 201 | pilot |
| the harvested rejects | ~10,000 | rejected by a judge whose criterion round two reverses |

The preference pairs cannot be used as they stand: without a direction
they are two candidates and no label. Recording that direction is cheap if
the reward can score both, and that is exactly what `rewards.py` does —
so those 6,145 rows are one reward pass away from being a DPO set.

---

## What not to do

- **Do not re-run the round-one judge unchanged.** It cost seven exact
  matches and it deleted the same-language behaviour this round is for.
- **Do not train the seat to compute dates.** The engine resolves them
  exactly and a model would sometimes be wrong in a way nothing
  downstream could catch.
- **Do not let the seat pick capabilities.** Rewriting and routing stay
  apart; a rewrite that knows what is reachable is a router.
- **Do not measure on the gate while iterating.** Once per candidate.

---

## Where the work has got to, 2026-08-23

**L0a is done and measured.** `pipeline/readmit.py` re-admits 3,957 rows
whose rewrite was in the question's language and corrects 1,433 wrong
language labels. Accepted rows: 15,106 (49.7%) to **19,063 (62.7%)**, with
no model calls.

**L0c is done.** `train/score_on_env.py` reads a task's language, scores
non-English tasks against contracts in that language, and counts a rewrite
that changed language as its own verdict, subtracted from the score rather
than filed under a routing miss. Tasks whose graph has no translation yet
are left out and counted out loud instead of being scored across
languages. The detector agreed with the tasks' own labels on 399 of 400
sampled messages.

**L0b is running.** `pipeline/translate_graphs.py` translates the reward
graphs into the question's language, in the order of how many tasks are
waiting on each, so a run stopped early leaves the most useful ones done.
7,043 graph-language pairs are wanted: 3,716 Italian, 1,687 Spanish, 825
German, 815 French.

**The gap the live system actually failed on is being generated.**
`pipeline/gap_multi.py` writes messages carrying exactly two, three or
four independent requests, in five languages, with the request lines in
the message's own language. It exists because a real Italian question
naming three capabilities at once, the weather, the client list and a
document's images, collided at a margin of 0.013, and the seat handed
back one English line instead of three Italian ones. Of 14,283 training
rows, 86 carry three requests or more.

## Order of work

1. **L0c** first, because it is the smallest and everything else is graded
   through it: the reward must see language before any data is judged
   against it.
2. **L0b**, the translated graph subset, so the reward environment can
   pay for what L0a will teach.
3. **L0a**, re-judging the harvested rejects with the reversed criterion,
   plus L1's temporal rows written alongside them.
4. **L4**, rejection sampling, scored through the fixed reward.
5. SFT from base on the new mix; GRPO on top.
6. The gate, once, with L1's date battery and L5's narrow graphs added.

Steps 1 to 3 are data and reward work with no GPU time. Nothing is trained
until they are done, because every hour of training before them is graded
by a reward that pays for the defect being fixed.
