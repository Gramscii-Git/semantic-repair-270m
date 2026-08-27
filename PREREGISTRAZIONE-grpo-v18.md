# Splitting counts: the rule amended before round three is measured

Written 2026-08-27 at 20:40, with phase G stopped and no round-three
checkpoint trained, let alone judged. This amends
`PREREGISTRAZIONE-grpo-v15.md`; everything it does not touch stands.

## Why the rule needed amending

The old rule selects on `exact` alone. On a question naming one capability
`exact` is reached without splitting anything. Two thirds of the training
corpus is exactly that: of 14,283 GRPO rows, 9,543 (66.8%) carry a single
gold capability, 2,940 (20.6%) carry more than one, and 1,800 (12.6%) carry
none and must be abstained on.

So a checkpoint could climb the criterion by getting more single-capability
questions right and never improve on the compound ones, and the table would
call it a winner. The imbalance is worst where the model is weakest:
compound questions are 26.2% of the English rows and 13.2% of the French.

The bench did print a `spezza` column, and it could not be used as a guard:
`if len(gold) > 1 and len(lines) > 1` counted splits **attempted**, not
splits that landed. A rewrite breaking a question into two lines that both
miss incremented it and took `harm` in the same pass. A number that rises
when the model fails cannot gate anything, so it is gone rather than
demoted.

## What changed, exactly

**Counted.** `exact_multi`: questions with more than one gold capability
whose verdict is `exact`, that is, every capability the question asks for
was reached and nothing else was. Printed as `multi X/Y` where Y is the
number of compound questions in the sample, replacing `spezza`.

**Selection inside the bench** (`train/score_on_env.py`). From

    exact + safe - harm - lingua        tie: -harm

to

    exact + exact_multi + safe - harm - lingua        tie: -harm

A compound question answered whole is worth two points: one as an exact,
one for the split it required. The second point cannot be bought by
splitting blindly, because a line landing outside the goal is `harm`, which
is subtracted inside the primary criterion and not in a tie-break.

**The gate of phase G** (`scripts/chain.py`). The three guards of the v15
rule stand unchanged: `lingua` no higher than the no-adapter row, `harm` no
higher, `exact` strictly higher. A fourth is added:

4. `exact_multi` **no lower** than the no-adapter row's. A checkpoint that
   buys its extra exacts by giving up compound questions has not improved,
   it has traded.

**Tie-break**, in order: more `exact_multi`, then fewer `abstain`.

## What is deliberately not changed

The training reward is untouched. It already pays for coverage,
`len(executed & gold) / len(gold)`, so reaching two capabilities out of
three already scores more than reaching one. The blindness was in
selection, not in training, and changing both at once would leave no way to
tell which one moved the numbers.

`data` stays out of the criterion. It is reported and it costs indirectly,
because a row losing its date loses the exact it would have scored. Putting
it in as a fourth subtracted term is a separate change and would need its
own pre-registration.

## What this rule cannot do

It cannot make a compound question answerable if the corpus does not teach
it. Raising `exact_multi` needs GRPO rows with more than one gold
capability, and the two generators running tonight produce none: their rows
carry `message` and `requests`, no graph and no gold, and no script in this
repository mints those for a message that does not already carry them. They
are SFT material and reach the SFT build on their own.

So this amendment makes the gate see the split. Feeding it is the next
decision, and it is not this document's.
