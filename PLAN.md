# SemanticRepair-270M — the plan, with clocks

Rates are measured (1.18 examples/s generation, ~1.2-1.5 s/example
judging in batches of twenty, ~1 s/example labelling); clock times carry
those rates and slip with them, in the open. Every phase below is either
already running, queued to start by itself, or a single command whose
script exists and is committed.

## Tonight (runs by itself)

| when | what | how it starts |
|---|---|---|
| ~00:30 | tranche 1 frozen at 15,000 raw | judge_tranche.sh, waiting on the count |
| 00:30 → ~08:30 | tranche 1 judged (31B, in parallel with generation) | same script, self-healing guard |
| ~08:45 | curate → render → render gate on tranche 1 | same script, in sequence |
| ~09:00 | **dry run of the real trainer** (mlx, 10 iterations, gemma3 base): format, masking and architecture proven or failed with the exact error | same script, judge switched off first |
| ~16:30 | raw store reaches 60,000: generation STOPS and the harvests begin | watchdog stops the generator, queue_harvest.sh starts |
| 16:30 → ~22:00 | the three harvests label real utterances (MASSIVE stratified over intents, PRESTO over actions, OASST shuffled) | queue_harvest.sh |

**Target cut from 100,000 to 60,000 (20 Aug 08:45, on measured rates.)**
The 35B serves one request at a time (`--parallel 1`), so generation,
harvest labelling and — because the 27B cannot share the machine with it
— the consensus pass are all one queue. Past the frozen tranche, no
further generated row reaches dataset v1: it is store for the
error-driven tranches that come AFTER the first gate says where the
model fails, and 60k is four such tranches. The last 40k would have cost
~9 h on the critical path and delivered nothing to v1.

## Tomorrow, the improvement passes — all BEFORE any real SFT

In the order afternoon.sh actually runs them (the 27B is measured with
NOTHING else heavy, so the consensus pass comes strictly LAST, after
generation has ended and both other servers are down):

| # | lever | tool (committed) | when | cost |
|---|---|---|---|---|
| 1 | **CPT criterion measured, not guessed**: base model's per-token NLL on MASSIVE's parallel sentences — the SAME sentence ids in all five languages, selected once from English. Ratio to English > 1.6 → that language earns a CPT pass before SFT; 1.3–1.6 → watch flag, SFT first; < 1.3 → no CPT | `pipeline/cpt_probe.py` | right after the dry run, ~20 min | negligible |
| 2 | **Harvested rows judged**: the human utterances through the same judge, 31B alongside the still-generating 35B (measured coexistence), under the same self-healing guard as the tranche | `pipeline/judge.py` | afternoon, after judge_tranche is done with :8020 | judge hours |
| 3 | **Second teacher against the label ceiling**: the 27B re-labels every curated example independently; only agreements survive (two models rarely pick the same wrong synonym — this attacks the judge's measured blind spot, 10/21). Disagreements are saved as preference pairs, not discarded | `pipeline/relabel.py` | STRICTLY after generation ends and :8017/:8020 are down — realistically ~23:00–02:00 | one evening pass |
| 4 | **Final merge, curation, rendering, gates**: synthetic consensus + harvested judged → one dataset, language-balanced, decontaminated, both gates green (the render gate exits non-zero on FAIL and the script says so) | `curate.py`, `render.py`, `render_gate.py` | after #3, minutes | negligible |

**Dataset v1 complete: ~03:00 on 21 Aug** (the 35B frees up around 22:00
on the 20th; the second teacher's pass on the full curated set is the
honest cost, and its rate for THIS task is estimated, not measured — 1-2
s/row expected because it writes ten tokens per row, not a hundred).
Size, from
the flows actually scripted: tranche 1 (15,000) + harvests (~16,800)
= ~31,800 judged inputs × ~63% judge acceptance × ~70% curation
× consensus (unknown today) ≈ **roughly 10–14k clean, consensus-backed
examples**. Smaller and cleaner than the raw store, which is the point;
if the first gate wants more volume, the 60–100k raw store is already
there for error-driven tranches, judged where the gate says it matters.

## Then the training ladder

| step | what | when |
|---|---|---|
| Recompute iters (BLOCKING) | `iters = 2 × train_rows / batch_size` from the real train split render.py prints — the config's value assumes ~14k and a smaller split at fixed iters means silent extra epochs, the overfitting zone | before launching, 1 min |
| ~~CPT~~ **NOT EARNED — measured 20 Aug 08:15** | Per-token NLL on the same parallel MASSIVE sentences: en 1.00, fr 0.95, it 1.08, es 1.08, de 1.11. Every language is inside the "ok" band (< 1.3), the worst gap being German at 11% — nowhere near the 1.6 the criterion fixed in advance. The base carries all five languages evenly, so a CPT pass would buy nothing and cost a night. Skipped, by the rule written before the numbers existed. | — |
| SFT 270M (fine_tune_type full, num_layers -1 = all 18 blocks; the tied embedding table stays frozen, an mlx-lm limit stated in the config) | ~4–5 h on mlx | tomorrow night or the night after, depending on CPT |
| **Gate**: `bench/repair_fires.py`, untouched, per-language and per-family split | 15 min | the morning after each SFT |

## After the first gate (the levers that need errors to aim at)

- **Error-driven tranches**: the gate's per-cell failures decide what the
  next 15k of judging is spent on; the 60k raw store is already there.
- **DPO**: the preference pairs from #2 and from every judge rejection,
  free by-products, refine fidelity on top of the SFT checkpoint.
- **SDG contracts stay frozen** until SemanticRepair is adjudicated:
  touching them changes the fire set mid-measurement. That lever is real
  but belongs to the next cycle, with a full re-baseline.

## Standing rules

One heavy model per phase unless coexistence was measured (35B+31B is;
27B+31B never was, so the afternoon runs strictly sequential — and the
generation watchdog is retired before the 27B rises, so nothing can
resurrect the 35B behind it). The gate never enters training in any
form. Every number in the release traces to a committed script: the
five overnight orchestrators live in `scripts/night/` (the running
copies are in the session scratchpad; the committed ones are the
provenance).
