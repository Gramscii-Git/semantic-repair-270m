# GRPO v15 — the checkpoints judged, while the run is still going

**Verdict so far: no checkpoint qualifies.** Four of them, three from this
run and one from the run before it, and every single one fails the same
two guards `PREREGISTRAZIONE-grpo-v15.md` set before any of them existed.

`train/score_on_env.py --tasks data/dev_tasks_v13.jsonl --sample 300
--seed 0`, greedy, 263 tasks kept, `--model train/model-v15` so the
`senza adapter` row IS the starting point every threshold is relative to.

| | exact | safe | abstain | harm | wrong language | copied |
|---|---|---|---|---|---|---|
| **senza adapter** (SFT v15) | 44 | 7 | 177 | **4** | **15** | 48 |
| step000200 | 80 | 12 | 129 | 6 | 22 | 100 |
| step000400 | 84 | 10 | 128 | 6 | 21 | 98 |
| step000600 | 83 | 11 | 123 | 7 | 26 | 99 |
| iteration 803, run without `save_every` | 89 | 13 | 118 | 7 | 24 | 114 |

The rule: highest `exact`, and out if `harm` or `wrong language` rises
above the no-adapter row. Every checkpoint raises both. `score_on_env`
prints a `vincitore` line of its own; it ranks by exact and does not apply
the guards, so it is not the verdict.

## The number the guards are protecting against

Take out the exact scores that are the question copied back:

| | exact | of which copied | **exact that are rewrites** |
|---|---|---|---|
| senza adapter | 44 | 16 | **28** |
| step000200 | 80 | 36 | **44** |
| step000400 | 84 | 40 | **44** |
| step000600 | 83 | 38 | **45** |

Two things follow. GRPO does buy real rewriting — 28 to 44 — and it is not
only echo. And it buys all of it **by iteration 200**: 44, 44, 45 is flat,
while copies stay near 100 and language keeps drifting. The four hundred
iterations between 200 and 600 moved copies around and nothing else.

## What this says about the reward, which is what it was for

The pre-registration named this exact risk and why the first guard exists:

> `lingua` no higher than the no-adapter row's. This is the whole risk of
> the stage: the reward pays for coverage, an English rewrite routes almost
> as well as one in the question's language, and the run has 2380
> iterations to discover that. The `language_penalty` in the reward is
> there to stop it; this guard is what checks the penalty worked.

**It did not work.** Same answer at 200, 400, 600 and 803, with
`language_penalty: 1.0` active throughout. Round one's GRPO did the same
thing to its own SFT, 154 to 188 on these tasks, without any penalty at
all. Twice, under two different rewards, is a property of the reward's
shape rather than of a run: routing is what pays, crossing language costs
the embedder almost nothing, and copying costs nothing at all.

## What is served

`SemanticRepair-270M v15`, the SFT alone, which is the row all four lost
to. Nothing here changes that.

## The late checkpoints, which is why the run was stopped

The run was left going past the numbers above for one reason: no
checkpoint beyond iteration 803 had ever been kept, so a late phase in
which the policy stops copying was the single thing that could not be
ruled out. `step000800` and `step001000` rule it out.

| | exact | of which copied | **rewrites** | harm | wrong language |
|---|---|---|---|---|---|
| senza adapter | 44 | 16 | **28** | 4 | 15 |
| step000200 | 80 | 36 | **44** | 6 | 22 |
| step000400 | 84 | 40 | **44** | 6 | 21 |
| step000600 | 83 | 38 | **45** | 7 | 26 |
| step000800 | 87 | 43 | **44** | 8 | 22 |
| step001000 | 84 | 42 | **42** | 8 | 26 |

Six of six fail the same two guards, and the failure widens: harm goes 6,
6, 7, 8, 8 — double the starting point by the end.

The reward was rising over this stretch, 0.338 to 0.404, its highest of
the run. It was rising because the copying was: 36, 40, 38, 43, 42. The
rewrites that are not echo are flat from iteration 200 and fall at the
end — 44, 44, 45, 44, 42. **The reward gained a fifth while the thing it
was meant to measure did not move.** Anybody reading the training curve
would have said the run was learning.

Stopped at iteration 1089 of 2380 with that measured, because the question
it was left running to answer had been answered. `runs/grpo-v15/launch.log`
holds the whole trace; the six checkpoints are kept.

## What a third round would need first

Not a rerun. Three things are known now that were not when this one was
configured, and each is a prerequisite rather than a tuning idea.

**The graphs.** 6,337 translations are missing, and `rewards.py` falls
back to the English graph without saying so:

```python
graph = translated.get(language, {}).get(spec["graph"], graph)
```

71.5% of the non-English training rows are therefore scored against
English contracts, where an English rewrite routes best of all. The
`language_penalty` is not weak; it is outnumbered. Measured cost of
closing this: ~11 hours at 25 s a graph, resumable, ordered by how many
rows each covers — and nearly linear, so there is no cheap prefix.

**The data underneath.** `RESULTS-v16.md` records what the SFT mix teaches
per language and what evening it costs. GRPO optimises whatever the SFT
hands it; a round three over the same mix inherits the same starting
point.

**A stop clause.** This run had none, which is why it runs to 2380 on a
reward that stopped moving at 300. The next pre-registration should say
what "stopped improving" means on the held-out bench — not on the training
reward, which is the number a policy can learn to game — and what happens
when it is reached.
