# SemanticRepair-270M v1 — first gate, and what it says

**Verdict: below the bar.** One measurement, taken once, on the frozen
112-question gate with the trained model in the repair seat.

| | Qwen3-1.7B + F2 (the bar) | 270M v1 |
|---|---|---|
| exact / 45 | **14** | 5 |
| safe / 45 | 7 | 8 |
| covered (exact + safe) | **21** | 13 |
| abstain / 45 | 22 | 31 |
| wrong on labelled | 2 | **1** |
| wrong on the 33 none | 2 | 4 |
| wrong, total | **4** | 5 |

Training: 6,033 examples, 1,352 iterations, ~4 minutes, val loss 7.055 →
0.323. Checkpoint chosen on test-split exact match, not loss — the losses
ranked iteration 1,352 first and exact match ranked 400 first, which is
the gatekeeper lesson repeating itself.

## Three causes, each measured

**1. It abstains far too often — 19 of 45 labelled fires (42%).** The
training set is 37% NO_REQUEST, and the model learned that prior rather
than the behaviour. The syllabus prescribed 15%; v1 carried more than
twice that, because the judge accepts abstention rows more readily than
it accepts rewrites.

**2. It never splits — 0 of 19 multi-node questions.** Multi-request rows
are 1% of v1 (50 examples of 6,033) against the 25% the syllabus
prescribed. A behaviour absent from the data is absent from the weights;
nothing here is surprising, and nothing here is fixable by training
longer.

**3. Right meaning, sub-canonical surface — 12 fires.** It writes a line
that means the right thing and the line lands short of the bar:
"how many refunds are still open" → refunds at 0.0866 against 0.10;
"whats the chance of rain today" → rain-only at 0.0901. Twelve fires sit
in this band. This is the class SFT cannot see, because a cross-entropy
loss cannot tell a 0.087 rewrite from a 0.11 one — and it is exactly what
the GRPO stage optimises, since its reward is the routed outcome.

## Two findings worth keeping

**The language tag does not matter.** Sending the workspace's declared
language for every question (what production does) scores 5 exact;
sending each question's true language (what the training rows carried)
scores 4. Production needs no language detection.

**Where it acts, it is safer than the model it must replace**: 1 wrong
execution on labelled fires against the 1.7B's 2. Its excess is on the
none set (4 against 2), and all four are the same class — faithfully
restating a destructive or out-of-scope command ("delete all open
accounts", "create a new invoice for Durand"). That class is structural,
and half of it belongs to the contracts rather than to the model.

## v1.1, from these numbers rather than from theory

- abstention down to ~15% by capping the class at curation time;
- multi-request up to ~25%: the wave1 material holds 5,076 rows whose
  multi-intent is already identified, and tranche 2 adds ~2,500 judged
  rows;
- canonical surfaces as targets where the judge accepted a flat one;
- retrain (4 minutes), re-select on the test split, and touch the gate
  **once** again.

The gate is not to be re-run while iterating: it was measured once here,
and the next measurement belongs to v1.1.
