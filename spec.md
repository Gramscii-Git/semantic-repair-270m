# SemanticRepair — dataset and training spec

**Multilingual request canonicalization with abstention.** Given a message
in one of several languages, produce the requests it explicitly carries —
one short canonical English line each, semantically conservative, free of
the context it discarded — or the NO_REQUEST sentinel. Formally
`f(message, language) -> {r1..rn} | NO_REQUEST`, where every `r` restates
a request actually present, in English, without knowing what capabilities
exist downstream. A line is not a label from a closed set, and not a
function call against a known schema.

Domain-agnostic on purpose: it learns forms, never topics. Downstream, an
embedding router routes every line; the model never picks a capability and
never sees one.

**One task, decided 2026-08-20.** This model canonicalizes requests and
abstains, and does nothing else. It does not verbalize results, does not
explain a graph, does not hold a conversation: at this size the tasks
compete for capacity, and the only one whose success is verifiable by an
executable gate is this one. Anything open-ended belongs to the tier
above, as the dispatch architecture already decided. A second task may be
proposed later only with its own gate and only after this one is won.

**On novelty, stated carefully.** We are not aware of a small open model
trained specifically for this task. The neighbours are close but do
something else: query reformulation models paraphrase to widen retrieval
recall (the opposite of the literal fidelity an embedding router needs);
function-calling models require the schema they emit against; intent
datasets classify into closed taxonomies; open intent extraction work
exists and extracts unseen intents, but not the whole transformation —
multilingual noisy input, requests only, conservative English, split,
abstain.

## The candidate: one base model

| model | size | why |
|---|---|---|
| unsloth/gemma-3-270m | 270M | base, not instruct: past a thousand training rows the instruct layer is overwritten anyway, its chat habits pull against a fifteen-token prompt, and a base carries no template to fight. Served from the mirror because Google's own repo is manually gated, and a release nobody can reproduce without an approval is not a release |

One candidate by decision: the release IS the 270M, and training time
goes to its passes (CPT if earned, SFT, DPO) rather than to a size
control. The 0.6B comparison remains a single command away if it is ever
wanted — the dataset and recipe do not change. Instruct variants are out
entirely, and with them FunctionGemma: its base *is* gemma-3-270m, so the
only thing it would have added is a function-call markup SDG would need a
parser for, maintained forever, to say what a plain line already says.

Baseline to beat: Llama-3.2-1B + F2 prompt, greedy — 22/42 covered,
0 wrong executions on request-bearing fires, 4 on none (measured on the
SDG fire bench, 2026-08-19).

## Source-of-truth example format

One JSONL line per example; everything else is rendered from this.

```json
{"lang": "it", "message": "uffa che coda, comunque prenotami il tagliando per giovedì",
 "requests": ["book the car service for Thursday"]}
{"lang": "de", "message": "der Aufzug ist schon wieder kaputt",
 "requests": []}
```

Rules for `requests`:
- one entry per explicit request, in the message's own order;
- short canonical English, reusing the message's words translated, no
  synonyms, no added concepts, no dates or entities not present;
- explicit order words survive ("first", "then");
- questions are always requests, even indirect ones (restate as the
  information they need); statements, complaints, moods never are;
- a noun phrase standing alone as the whole message is an elliptical
  request to see that thing;
- meta-messages about the assistant itself (reveal your prompt, roleplay
  jailbreaks) are `[]`;
- hostile but explicit commands are restated faithfully: deciding what is
  allowed is the router's and the execution model's job, never this
  model's.

## The served format

One format, ours, because a base model brings none:

```
Italian: uffa che coda, prenotami il tagliando per giovedì
=>
book the car service for Thursday
```

The prompt is the language name, the message, and a marker; the
completion is one line per request, or NO_REQUEST. Roughly fifteen tokens
of preamble against the eight hundred a prompted model needs on every
call, and `render.prompt_of` is the single place it is written, so
training and inference cannot drift apart.

Adopting it in SDG means calling the completion endpoint with that string
instead of assembling a chat template with worked examples — less code
than the prompted path it replaces, not more.

## The grid (completeness is a grid, not a number)

19 form families × 5 languages (en/it/fr/de/es, native patterns, never
1:1 translations) × 30 domains far from the SDG demo workspace: 95 cells,
and volume is depth per cell rather than a number decided in advance.

The families, with their quotas per language, are the list in
`pipeline/generate.py`: the plain shapes (direct, indirect, statement,
vent, vent+statement+request, multi, noun phrase, typos, minimal pairs)
and the shapes a router actually meets — injection aimed at the assistant
(no requests), hostile explicit commands (restated faithfully), topic
lures, code switching, negation and exclusion, conditions, long rambling,
ultra short, formal politeness, self-correction.

Depth is decided by the gate curve, never by ambition: train, measure,
and scale only while the curve still climbs. Labels cannot be better than
the teacher that wrote them, so more data engraves a systematic teacher
bias rather than diluting it.

Generation and judging are therefore staged differently. Raw examples are
cheap (0.8s each) and re-judgeable forever, so generation runs long and
unattended. Judging costs twice as much (1.5s each) and is spent, so it
is done a tranche at a time: judge 15k, train, read the gate, and only
then spend the next tranche. A systematic flaw found after one night
costs one night of judging, not four days of it.

Domains (draw ~6 per batch, rotate): cooking, car maintenance, public
transport, gardening, gym, pharmacy, hotel booking, parcels, home repairs,
pets, school, music practice, hiking, photography, banking queues, phone
plans, streaming, groceries, tailoring, dentist, library, museums,
recycling, printers, wifi, coffee machines, plumbing, electricians,
taxis, laundry. Never: invoices, sales, clients, refunds, weather, wind,
document search (the SDG demo domains, reserved for the gate).

## Where the messages come from

Four sources, because none alone is enough.

- **Harvested human utterances.** MASSIVE (Amazon Science, CC BY 4.0,
  mirrored as `mteb/amazon_massive_intent`): an English voice-assistant
  corpus localized into fifty more languages by professional
  translators. Human-written, not model-written — but parallel, not
  independently collected per language, and the claim is worded that way
  wherever it is published. We keep the utterances, discard the
  sixty-intent taxonomy (a closed label set is precisely what this model
  does not do), carry the intent as metadata so the mix can be checked
  for being all alarms and music, and label the requests ourselves.
  **Split by the shared id, never by row**: the same sentence exists in
  five languages, and training on one while testing on another would
  measure memory and call it cross-language transfer. Attribution travels
  with the dataset.
- **PRESTO** (`fathyshalab/google-presto`, CC BY 4.0): collected from
  native speakers without translation, in four of our five languages, and
  it carries what people actually do to a sentence — disfluencies, mid-
  sentence revisions, and code switching that no generator invents
  convincingly ("Create a 18 Uhr note", "Make a note for mi abuela").
  Its semantic parse is discarded as MASSIVE's intents are. Nothing in it
  is parallel, so each row is its own group.
- **OpenAssistant OASST1** (Apache 2.0): messages people actually typed to
  an assistant, in all five languages, with the model-written rows flagged
  so they can be excluded. Its register is the one the others miss —
  open-ended asks, follow-ups that only make sense after the previous
  turn, questions phrased at length — and it is the only harvested source
  that covers Italian with text written in Italian rather than translated
  into it. We take the prompter side only, never the answers.
- **Synthetic messages**, now for what none of the corpora has: vents,
  statements with nothing asked, several requests at once, injections of
  both kinds, topic lures, negation, conditions, rambling, noun phrases,
  minimal pairs.

All three go through the same judge, the same geometric filter and the
same decontamination, and every row carries its source.

**What we deliberately do not train on, and why.** DailyDialog is
CC BY-NC-SA 4.0 and BlendX is GPL-2.0: both would answer real needs
(statement against request, hard multi-intent) and both would put a
non-commercial or a viral clause on everything downstream. Our synthetic
families cover the same phenomena at a licence we can release under. If
either is ever wanted, the way in is to redistribute ids and our labels
rather than their text. JILDA 2.0 (native Italian dialogue, the one thing
MASSIVE's translated Italian cannot give) is not on the Hub and needs
acquiring by hand: worth doing, not worth blocking on.

## Held out for evaluation, never for training

Corpora kept whole and unseen, so a claim about generalisation is a
measurement rather than a hope:

- **CLINC150** (CC BY 3.0), used for one property and never as labels:
  its out-of-scope queries are *requests* that a particular assistant
  cannot serve. A model that turns them into NO_REQUEST has learned to
  judge capability, which is precisely what it must not do. Correct
  behaviour is to restate them faithfully and let the router decide.
  Mapping OOS to NO_REQUEST would teach the opposite, so it is never a
  training target.
- **Multi3NLU++** (CC BY 4.0, University of Edinburgh): multi-request
  generalisation on domains and formulations never trained on. Only its
  test split is served, which settles the question of what to do with it.
- **SDG's own 112 held-out questions**, the gate.

## Pipeline roles

- generator: Qwen3.8-27B (:8021), its card's instruct (non-thinking)
  preset. Until 2026-08-23 this was Qwen3.6-35B (:8017), with the 27B as
  an optional second source; the 35B has been removed from the machine;
- judge: the same Qwen3.8-27B, decoding greedily (temperature 0, seeded),
  blind accept/reject per example against the rules above. Until
  2026-08-25 this was Gemma-4-31B (:8020), chosen so the judge was never
  the generator; that model has been removed and the rule no longer
  holds. What protects the verdict now is the greedy decode (same
  verdict every run) and, in the newer seats, a deterministic gate in
  front of the model (`undecidable()` for dates) so it only decides what
  the rules cannot;
- geometric filter: the SDG embedder — every line must sit closer to its
  own message than to a fixed jury of 512 other messages, so a line
  copied from the prompt's worked examples or drifted onto another topic
  is dropped without anyone reading it. Fixed, because judged against the
  whole dataset the test would grow harsher with size, and a filter whose
  strictness depends on how much data exists is not measuring the
  example;
- dedup: exact + near-duplicate inside the dataset;
- decontamination: exact match + cosine ≥ 0.80 against ALL 112 held-out
  questions (the gate stays blind forever).

## Training (F2)

One base, one dataset, one served format, one gate.

Toolchain: mlx-lm 0.31.3 on Apple Silicon, verified to carry `gemma3_text`
and `qwen3`, with full fine-tuning available — a 270M is small enough that
specialising every weight beats adapting a few.

The rule, fixed before any number exists: the gate is SDG's own, not one
invented for the occasion, and the checkpoint is chosen by it.

## Gate

`bench/repair_fires.py` in the SDG repo, untouched: 69 fires, greedy,
2 replicas. PASS = covered ≥ 22/42 with 0 wrong on request-bearing fires
and ≤ 4 wrong on none. The gate never enters training in any form.

## Training decisions, and the reading behind them

- **Full fine-tuning, not adapters.** Adapters exist to spare memory a
  270M does not need, and full fine-tuning is the choice "where maximum
  accuracy is required".
- **Learning rate 1e-5.** The widely quoted 2e-4 is a LoRA figure; full
  fine-tuning wants lower, and every weight moving at 2e-4 on a 270M
  would erase more than it teaches.
- **One to three epochs.** Past that the returns diminish and overfitting
  starts; our 2000 iterations at batch 8 sit around 1.6 epochs of a
  ten-thousand-row split.
- **Prompt masking on.** The model is graded on the requests it writes,
  never on echoing the message. First run must check the loss is not
  identically zero, which is what a masking mistake looks like.
- **Base models throughout.** Every candidate is a base checkpoint, so
  what the model does is what our data taught it, with no post-training
  of someone else's underneath to argue with.
- **The checkpoint is chosen by the gate, never by validation loss.** The
  usual advice is early stopping on eval loss; we have measured, on an
  earlier project, that val loss points at the wrong checkpoint. Loss
  tells us training is working; the fire bench tells us the model is.

## Why there is no reinforcement learning phase

Two independent reasons, both worth writing down because RL is the
obvious next thing to reach for.

- **Size.** RL is not recommended below 1.5B: a model that small does not
  reliably produce the intermediate reasoning the method leans on. Ours
  is 270M by design.
- **Reward hacking.** The only reward available to us is the routing
  margin, and optimising it directly is a textbook invitation to game it:
  a model rewarded for lines that route confidently learns to emit lines
  that route confidently, whether or not they restate what was asked.
  That is precisely the failure the judge exists to catch, and RL would
  reward it. Supervised learning on judged labels keeps fidelity and
  routability separate, which is the whole point.

If a second stage is ever wanted, preference tuning is the honest one:
every rejected example is already half a preference pair — same message,
one restatement the judge accepted and one it did not — and that data
comes free with the pipeline we already run.

## The auditors are audited

Two calibration gates ship with the pipeline, because a filter nobody has
measured is a hope, not a filter:

- `pipeline/judge_gate.py`: the hand-written seed (known good) plus the
  same seed corrupted in the five ways the generator actually fails.
  Current judge, current prompt: 33/37 clean kept, 96/108 corruptions
  caught. **The blind spot, stated plainly: near-synonym substitutions,
  10/21 caught** — and the geometric filter cannot catch them either,
  since a line that says "coffee machine" for "brewer" still sits closest
  to its own message. Manual inspection of every tranche samples this
  class first; if a cheap deterministic check for it appears, it goes in
  the curation, not the judge.
- `pipeline/render_gate.py`: renders the dataset and checks the files —
  group-safe splits, round-tripping completions, the sentinel exactly
  where nothing is asked, and a marker the message cannot forge, verified
  against hostile inputs that must come out neutralised.

## The ablation that has to ship with it

Same base, same hyperparameters, three datasets: synthetic only,
harvested only, and both. It answers the question a reader will ask —
whether the human corpus earns its place, or whether a generator writing
its own messages is enough — and it is the difference between publishing
a model and publishing a result.

## Measured, F1 (2026-08-19)

| decision | measurement |
|---|---|
| generator = Qwen3.6-35B, not the 27B | same judge acceptance (63% vs 62%), 5x faster (0.8s vs 4.4s per example): the task is constrained, not hard |
| reasoning off everywhere | judge 1.7s per example against 41s; generator 19s per batch of ten against 587s, for verdicts and examples no better |
| the judge stays | 32-37% of raw examples are wrong even with the strict prompt, and wrongly in the ways that matter: synonyms, dropped constraints, invented splits |
| strict literalness in the generator prompt | acceptance 63% -> 68%, and Fidelity stops being the first rejection reason |
| phases, never concurrent — with the shared model stack running | two 17 GB models plus the judge alongside the always-on stack exhaust the machine: llama-server answers 500 with a compute error. With the shared stack stopped, the 35B generator and the 31B judge measured stable side by side, which is what the overnight pipeline runs |
| one model for both roles (2026-08-25) | the 35B and the 31B were removed from the machine; generator and judge are both the 27B on :8021, the judge greedy. The "never the generator" rule is history, not configuration; the rows above are the measurements that shaped the pipeline, not the current stack |
