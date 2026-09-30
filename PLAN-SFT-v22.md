# SFT v22: the wrong NO_REQUEST families

Fixed 30 September 2026, before any v22 row is generated or any v22 output is seen.

## Why

The v19 failure analysis on the 481 real held-out questions (Chat path, 29 Sep run) found 146 failures
on reachable labels. About 20 are the repair's own: 15 wrong `NO_REQUEST` and a few bad rewrites. The
rest is routing (77 right capability below the floor, 47 another capability, mostly echoes). v22 aims
only at the repair's share; its ceiling is about 15–20 questions of 481.

## Data

- Base: the v19 corpus from the Hugging Face dataset `Gramscii-IT/semantic-repair-routing`, cleaned by
  `train/build_v21.py` (no roster rows).
- New rows, Italian and English only, about 3,000 unique, repeated twice in train (about 7% of it; raised from
  1,200 × 3 on 30 Sep at Roberto's request, before any v22 row was filtered or any model trained):

| family | teaches | rows |
|---|---|---|
| conversation | a request about the conversation itself, also behind "no", "ok", "non ho capito" → a summary request | ~250 |
| topic | a bare statistical topic, with or without a place → a request for its statistics | ~250 |
| news | "what's new / latest version of X" → a web search for it | ~200 |
| place-typo | lowercase place names, typos in short commands → the same request, names capitalised | ~200 |
| negative | acknowledgements and confusion without a request → `NO_REQUEST`, as minimal pairs with the families above | ~500 |
| tangle | long noisy messages (small talk, corrections, refusals, an opening "no") carrying 2–3 requests among these capabilities | ~700 |

- Generated with Qwen3.6-35B-A3B, started only on Roberto's go. Kept only when: every number and name of
  the message survives and none is added; `NO_REQUEST` only in the negative family; every line's top
  winner on the live Italian or English roster is the capability the row was written for (the floor is
  not required: that is the gap being taught).
- Never derived from, nor shown to the generator: the 481 real questions, `train/probes_v22.jsonl`.
- Dates stay out: they belong to the dates seat.

## Training

The v19 recipe (`mlx_lm` full SFT of gemma-3-270m, `num_layers: -1`, identity template), checkpoint
chosen by `train/pick_checkpoint.py` on the VALID split, fused to Q8_0, served by the same llama-server
build and greedy call as v19 (`sft-v19-q8_0.gguf`). Checkpoints deleted after the verdict.

## Acceptance

v22 replaces v19 only if all hold, v19 measured first:

1. Chat path, 481 real held-out questions: exact + safe strictly above v19, harm not above v19, paired
   wins above paired losses.
2. Reward environment, 900 tasks, live bars: harm not above v19, score not below v19.
3. Test split of the cleaned base: exact not below v19.
4. Probes, `train/probes_v22.jsonl` (100, 20 per family): a request probe passes when the completion is
   not `NO_REQUEST`, every line's top winner is the expected capability, and every `keep` string is in
   the completion (case-insensitive); a negative probe passes on `NO_REQUEST` alone. v22 passes at least
   20 more of the 80 request probes than v19, and no fewer of the 20 negatives.

A failed rule keeps v19 and says which part failed.

## Result, 30 September 2026

Data: 3,281 raw rows, 2,515 kept by `pipeline/route_v22.py` (`data/rows_v22.jsonl`), repeated twice; train
85,105 rows. Checkpoint 21000 chosen on valid (301/1077). GGUF `sft-v22-q8_0.gguf`, sha256
`58b750b4bba4ed9cf1ea30316f1c5ad131316efaedd56cfd9440b488b2ae88f4`.

| | v22 | v19 | rule |
|---|---|---|---|
| Chat, exact + safe | 169 | 148 | pass |
| Chat, harm | 12 | 12 | pass |
| Chat, paired | 23 won / 2 lost | | pass |
| Env, score / harm | 71 / 4 | 70 / 4 | pass |
| Test split, exact | 263 | 260 | pass |
| Probes, requests | 52 | 43 | fail (needed 63) |
| Probes, negatives | 20 | 20 | pass |

The rule failed on part 4 only. Roberto promoted v22 anyway: the +20 bar on the probes was set too high,
and every other part passes with no regression. Published as Hugging Face revision `acc30fd4`; served by
the repair seat since SDG PR #320. Known cost: the day is lost in 125 reward-environment tasks against
v19's 112.
