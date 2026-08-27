# Which GRPO checkpoint is kept, decided before any of them is measured

Written 2026-08-24 at 11:25, with the run at iteration 21 of 2380 and no
checkpoint yet judged. A rule chosen after the table exists is not a rule,
it is a preference dressed as one — and on twenty-odd checkpoints of a
noisy reward it is indistinguishable from picking the luckiest.

## The bench

`train/score_on_env.py --tasks data/dev_tasks_v13.jsonl --sample 300
--every 1`, greedy, seed 0, drawn evenly across the five languages with
40% of each language's draw naming a day.

**Held out, and checked**: the 1,600 dev tasks share zero messages with
the 14,283 the trainer draws from. Round one selected on the same pool it
trained on and said so; this does not.

`--model` is `train/model-v15`, the fused SFT the run started from, so the
`senza adapter` row of that table IS the starting point, measured on the
same tasks in the same session. Every threshold below is relative to that
row, which is why none of them is a number written today.

## The rule

**Primary.** The highest `exact`.

**Guards**, all three, and a checkpoint failing any is out however high its
exact:

1. `lingua` **no higher** than the no-adapter row's. This is the whole risk
   of the stage: the reward pays for coverage, an English rewrite routes
   almost as well as one in the question's language, and the run has 2380
   iterations to discover that. The `language_penalty` in the reward is
   there to stop it; this guard is what checks the penalty worked.
2. `harm` **no higher** than the no-adapter row's. A point of coverage
   bought with a wrong execution is not a point.
3. `exact` **strictly higher** than the no-adapter row's. A stage that does
   not beat its own starting point has not earned the checkpoint.

**Tie-break**, in order: fewer `abstain`, then fewer `copia`. Silence is
what this stage exists to convert; a copy is the degenerate way to satisfy
every other column at once.

## What is NOT a guard, and why

The `data` column is reported and does not gate. Measured today on 120
dated questions: removing the time expression changes the winning
capability in 2 of them and moves the median margin by +0.0016. A phrase
that carries no routing weight cannot be allowed to reject a checkpoint
that routes better — and the engine executes on the original text anyway.

This reverses what I proposed yesterday ("repair decides, dates are a
floor"). The measurement came after the proposal and before the run, which
is the only order in which changing it is legitimate.

## The final word

The chosen checkpoint is then fused and measured ONCE with
`bench/repair_fires.py` against the same 98 fires the four models were
measured on this morning. That bench decides whether it takes the seat;
this one only decides which candidate goes to it.
