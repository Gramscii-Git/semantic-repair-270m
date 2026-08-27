# What v15 has to prove, written before it is trained

Written 2026-08-24, before the SFT starts and before any of its numbers
exist. A threshold chosen after seeing the result is not a threshold.

## The claim being tested

One lever, and only one: **the training mix answered in the wrong
language, so the seat learned to**. Measured on `train/data_v14`, of the
11,410 rows carrying a non-English question and a real request, 8,767
answered in English — 77%. `train/data_v15` holds none.

Nothing else changes between the two runs. The temporal rows are in the
mix, but not as a second lever: measured, removing a time expression
changes the winning capability in 2 of 120 questions and moves the median
margin by +0.0016, so they are here as 1,639 correct-language rows and are
expected to move the language number, not the date one.

## The bench

`train/score_on_env.py --sample 300`, drawn evenly across the five
languages, 40% of each language's draw naming a day. Greedy decoding, so a
score is a fact rather than a sample. The same 300 tasks for both models,
same seed: candidates compared on different tasks are not compared.

## The numbers to beat

The v14 baseline on those 300 tasks is measured FIRST and pasted here
before v15 exists.

Measured 2026-08-24 10:11, 300 tasks, `--every 999`:

    base (no adapter)   exact 50  safe 5  abstain 107  harm 0  lingua  92  data 46  splits 33/63
    v14 final           exact  9  safe 3  abstain 100  harm 2  lingua 167  data 19  splits  9/63

**The v14 fine-tune is worse than the model it started from**, on every
column that matters: a fifth of the exact matches and nearly twice the
wrong-language answers. It is the claim above, arriving from the other
side: a mix that answers 77% of its non-English questions in English does
not fail to teach the language, it teaches the opposite one.

## Thresholds

v15 is measured against **both** rows. Beating v14 is not enough — v14
loses to an untrained model.

- **Primary.** `lingua` at most **46**, half the BASE's 92. Against v14's
  167 that is a fall of 72%.
- **Guard.** `exact` at least **50**, the base's. A language fixed by
  answering less is not a fix, and v14's 9 shows how a model can lose the
  first while improving nothing.
- **Harm.** `harm` stays at **0**, the base's.

## A caveat about the `data` column

The verdicts are ordered: a rewrite in the wrong language is counted
`lingua` and never reaches the date check. So a model that fails language
MORE shows FEWER `data` failures — v14's 19 against the base's 46 is not
v14 preserving dates, it is v14 failing earlier. The `data` column only
becomes comparable between two models whose `lingua` counts are close, and
it is read that way or not at all.

## Kill criterion

If `lingua` does not halve, the language composition of the mix was not
the lever, and **the GRPO does not run on this mix**. Eight hours of GPU
on a premise the bench refused is eight hours of a number nobody can read.

## What is deliberately NOT being tested here

- **L4, rejection sampling.** Dropped from this round on purpose: it would
  add a second change to the same experiment, and it samples the model
  being replaced. It resumes against v15, which is better material. 231
  pairs are already on disk from the run that was stopped.
- **The second seat**, which names the date form for `sdg/dates.py`. A
  different contract, a different model, its own bench, and its dataset
  stands at 71 rows of 15,000.
- **More graph translation.** 939 stand. The reward EXCLUDES tasks whose
  graph has no translation and prints how many, so partial coverage costs
  signal, never correctness.
