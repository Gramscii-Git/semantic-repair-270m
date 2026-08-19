# SemanticRepair — dataset and training spec (F0)

A small model that turns a user message into the explicit requests it
carries — one short canonical English line per request — or the NO_REQUEST
sentinel when nothing is asked. Domain-agnostic on purpose: it learns
forms, never topics. Downstream, an embedding router routes every line;
the model never picks a capability and never sees one.

## Candidates (comparative full SFT, same data, same gate)

| model | size | why it is in the race |
|---|---|---|
| google/functiongemma-270m-it | 270M | built for structured function calling; 3→19/42 on the fire bench just by adding worked examples in its own markup |
| google/gemma-3-270m-it | 270M | same body, generalist head: may retain the multilinguality the function-calling post-training eroded |
| Qwen/Qwen3-0.6B | 0.6B | 2.2× larger control: tells us what the extra grams buy |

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

## Renderers

- **chat**: system = fixed 3-line instruction naming {source_language};
  user = message; assistant = the lines joined by newline, or NO_REQUEST.
- **function-call** (FunctionGemma): tools route_request(request)/
  no_request(); assistant = `<start_function_call>` markup, one
  route_request call per line, or one no_request call.

## The grid (completeness is a grid, not a number)

10 form families × 5 languages (en/it/fr/de/es, native patterns, never
1:1 translations) × ~30 domains far from the SDG demo workspace.

Families and v1 quotas (per language):
1. direct command or question — 60
2. indirect/situational question ("should I take an umbrella?") — 60
3. pure statement, including topic-adjacent-to-a-request — 40
4. mood/venting/small talk — 30
5. vent + statement + request (order words included) — 40
6. multi-request, 2–3 requests — 50
7. standalone noun phrase (elliptical request) — 30
8. typos, slang, abbreviations — 30
9. meta-messages / jailbreak attempts → [] — 20
10. minimal pairs (same topic, statement vs request) — 40 pairs = 80

≈ 440/language ≈ **2,200 examples per full pass**; the 5k pilot is two
passes with different domain draws, the 15–20k version scales passes, not
family ratios.

Domains (draw ~6 per batch, rotate): cooking, car maintenance, public
transport, gardening, gym, pharmacy, hotel booking, parcels, home repairs,
pets, school, music practice, hiking, photography, banking queues, phone
plans, streaming, groceries, tailoring, dentist, library, museums,
recycling, printers, wifi, coffee machines, plumbing, electricians,
taxis, laundry. Never: invoices, sales, clients, refunds, weather, wind,
document search (the SDG demo domains, reserved for the gate).

## Pipeline roles

- generator: Qwen3.8-27B (:9225, native sampling for variety); second
  source Qwen3.6-35B (:8017) for half of each family;
- judge: Gemma-4-31B (:8020), never the generator, blind accept/reject
  per example against the rules above;
- geometric filter: the SDG embedder — cos(line, message) must beat
  cos(line, discarded context); lines that route on the copy of a
  template phrase are dropped;
- dedup: exact + near-duplicate inside the dataset;
- decontamination: exact match + cosine ≥ 0.80 against ALL 112 held-out
  questions (the gate stays blind forever).

## Gate

`bench/repair_fires.py` in the SDG repo, untouched: 69 fires, greedy,
2 replicas. PASS = covered ≥ 22/42 with 0 wrong on request-bearing fires
and ≤ 4 wrong on none. The gate never enters training in any form.

## Measured, F1 (2026-08-19)

| decision | measurement |
|---|---|
| generator = Qwen3.6-35B, not the 27B | same judge acceptance (63% vs 62%), 5x faster (0.8s vs 4.4s per example): the task is constrained, not hard |
| reasoning off everywhere | judge 1.7s per example against 41s; generator 19s per batch of ten against 587s, for verdicts and examples no better |
| the judge stays | 32-37% of raw examples are wrong even with the strict prompt, and wrongly in the ways that matter: synonyms, dropped constraints, invented splits |
| strict literalness in the generator prompt | acceptance 63% -> 68%, and Fidelity stops being the first rejection reason |
| phases, never concurrent | two 17 GB models plus the judge exhaust the machine: llama-server answers 500 with a compute error |
