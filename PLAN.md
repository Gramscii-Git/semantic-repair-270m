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
| ~11:00 | generation reaches 60,000 and stops; the watchdog exits | already running |
| 11:00 → ~15:00 | the three harvests label real utterances (MASSIVE stratified over intents, PRESTO over actions, OASST shuffled) | queue_harvest.sh, waiting on the count |

## Tomorrow, the improvement passes — all BEFORE any real SFT

| # | lever | tool (committed) | when | cost |
|---|---|---|---|---|
| 1 | **CPT criterion measured, not guessed**: base model's per-token NLL on MASSIVE's parallel sentences, same content in five languages. Ratio to English > 1.6 → that language earns a CPT pass before SFT; 1.3–1.6 → watch flag, SFT first; < 1.3 → no CPT | `pipeline/cpt_probe.py` | ~09:30, 20 min, right after the dry run | negligible |
| 2 | **Second teacher against the label ceiling**: the 27B re-labels every curated example independently; only agreements survive (two models rarely pick the same wrong synonym — this attacks the judge's measured blind spot, 10/21). Disagreements are saved as preference pairs, not discarded | `pipeline/relabel.py` | ~15:00, when the 35B goes idle; ~4 h for the tranche, alongside the 31B judging the harvested rows | one afternoon pass |
| 3 | **Harvested rows judged** (tranche 2): the 16,800 human utterances through the same judge | `pipeline/judge.py` | 15:00 → ~21:00, parallel with #2 | judge hours |
| 4 | **Final merge, curation, rendering, gates**: synthetic consensus + harvested judged → one dataset, language-balanced, decontaminated, both gates green | `curate.py`, `render.py`, `render_gate.py` | ~21:30, minutes | negligible |

**Dataset v1 complete: tomorrow night, ~03:00–04:00** (the second
teacher's pass on the full curated set is the honest cost). Expected size after judge
(~63%), consensus (measured tomorrow, unknown today), curation (~70% of
what reaches it): **roughly 20–30k clean, consensus-backed examples** —
smaller and cleaner than the raw 77k, which is the point of every pass
above.

## Then the training ladder

| step | what | when |
|---|---|---|
| CPT (only if #1 said so) | raw-text pass on the weak languages, then the probe again to confirm the gap closed | tomorrow night, 3–5 h |
| SFT 270M (full fine-tuning, 2 epochs, gate-chosen checkpoint) | ~4–5 h on mlx | tomorrow night or the night after, depending on CPT |
| SFT 0.6B control (same data, same recipe) | ~10 h | the following night |
| **Gate**: `bench/repair_fires.py`, untouched, per-language and per-family split | 15 min | the morning after each SFT |

## After the first gate (the levers that need errors to aim at)

- **Error-driven tranches**: the gate's per-cell failures decide what the
  next 15k of judging is spent on; the 60k raw store is already there.
- **DPO**: the preference pairs from #2 and from every judge rejection,
  free by-products, refine fidelity on top of the SFT checkpoint.
- **The 0.6B verdict** by the pre-registered tie-break rules.
- **SDG contracts stay frozen** until SemanticRepair is adjudicated:
  touching them changes the fire set mid-measurement. That lever is real
  but belongs to the next cycle, with a full re-baseline.

## Standing rules

One heavy model per phase unless coexistence was measured (35B+31B is;
27B+31B never was, so the afternoon runs strictly sequential). The gate never enters training
in any form. Every number in the release traces to a committed script.
