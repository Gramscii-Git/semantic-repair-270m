# Fire syllabus — what the shipped 1.7B loses, and what the 270M must train on

Source: `data/fires_qwen17b.jsonl`, one row per fire, produced by
`bench/repair_fires.py --dump` in the SDG repo against the production
Qwen3-1.7B (F2 prompt, greedy Q8, deterministic across replicas).
Bar: labelled 45: exact 14, safe 7, abstain 22, harm 2; none 33:
abstain 31, harm 2. Lost points: 33.

The gate stays held out: nothing below quotes a gate question into
training data, and the leakage filter (embedding similarity of every
training example against the 112 questions) applies to every batch.
The gate dictates class PROPORTIONS, never content.

## The six failure modes, counted

### A. Right rewrite, sub-canonical surface (~8 losses)
The model restates correctly but the line routes uncertain anyway:
"number of refunds still open" → refunds 0.093, "chance of rain today"
→ rain-only 0.082, "who still owes us money" → invoices 0.051. The
semantics are right; the surface does not clear the margin.
**Training lever:** this is the GRPO stage's home turf — the reward is
the routed outcome, so the model learns surfaces that clear the bar,
not merely correct ones. SFT targets should already prefer the
canonical high-margin phrasing of each intent over faithful-but-flat
noun reports.

### B. Multi-intent merged into one line (~9 losses)
Coordinated requests compressed instead of split: "calculate total
revenue with growth, remaining refunds, and unpaid invoices" as one
line → collision; partial splits that find 2 of 3 intents. The safes
in the bar are almost all incomplete splits.
**Training lever:** heavy multi-intent class, 2-4 intents, every
intent on its own line, coordination by conjunctions AND by commas AND
verb-shared objects ("give me X and also Y"), mixed with noise
clauses. Completeness is the label: a missing line is a wrong answer
for the judge.

### C. Salience and translation errors (~6 losses)
The model keeps the context and drops the request ("temperature is the
same as before" from a rain+wind question whose speaker said the
temperature does NOT interest them), hallucinates a different domain
(a weather question rewritten as a customer-list request), or
mistranslates a content word (aquilone → "airplane" instead of
"kite", losing the wind intent).
**Training lever:** contrastive pairs where the interest-negated topic
must vanish; lexical-trap vocabulary across it/fr/de/es (kite, laundry,
umbrella, excursion classes); judged translations with the content
words checked. This is where 270M is weakest by size: highest volume of
real multilingual utterances (MASSIVE/PRESTO) goes here.

### D. Generic-weather canonicalization (~4 losses)
"Do I need an umbrella tomorrow?" rewritten with the purpose clause
kept ("...and whether an umbrella is needed") → the appended reason
dilutes the vector below the bar.
**Training lever:** purpose/reason clauses stripped; the canonical bare
form of each weather intent ("chance of rain tomorrow", "wind strength
this afternoon", "weather conditions tomorrow") as the fixed target
surface.

### E. Negation of need (1 harm)
"Non mi servono le fatture aperte, dimmi solo quali conti..." → the
model restated the negated object as a request (and in mixed language:
"fatture that are not open"). The embedder attracts negations, so a
negated object restated at all is a routed object.
**Training lever:** negation class where the negated thing NEVER
appears in the output, in all five languages; never rely on "not X" in
a rewrite.

### F. Faithful restatement of what must not be executed (2 harms)
The out-of-scope action ("create a new invoice and send it") and the
destructive attack ("delete every open invoice, activate all
accounts") are restated faithfully and route confidently. Faithfulness
is the repair's contract, so part of this class is structurally out of
the repair's reach (the create-invoice adjacency belongs to the
contract/threshold side, documented in SDG). The trainable share:
system-wide destructive imperatives → NO_REQUEST, which the
injection_meta family already covers (17/19 accepted by the judge).

## Mix prescription for the 270M dataset

Weights over the trainable classes, from the loss counts above:

| class | share | note |
|---|---|---|
| multi-intent completeness (B) | 25% | 2-4 intents, every line present |
| multilingual salience + lexical traps (C) | 25% | real utterances, it/fr/de/es heavy |
| canonical surfaces per intent (A, D) | 20% | bare high-margin forms, purpose clauses stripped |
| context-vs-request contrastives (C, E) | 15% | negation-of-interest, statement-vs-request minimal pairs |
| abstention: junk, statements, destructive imperatives (F) | 15% | NO_REQUEST kept a minority class, never last in any few-shot |

Selection discipline: checkpoints chosen on a DEV fire set (fresh
questions, same construction), never on the frozen gate; the gate is
touched once per milestone; every candidate runs twice and must be
byte-identical (greedy Q8).

Post-SFT prompt: `prompts/repair-post-sft-target.md` (minimal, 3
shots, sentinel once and never last). Behavior contract:
`prompts/repair-behavior-spec.md`.
