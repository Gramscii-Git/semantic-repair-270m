# Round two: what the numbers say to change, and what to leave alone

Round one is measured. On 250 held-out tasks the model went from the bare
SFT to the GRPO winner like this:

| | exact | safe | silent | wrong | splits |
|---|---|---|---|---|---|
| SFT, no adapter | 103 | 13 | 129 | 5 | 10/35 |
| GRPO, best checkpoint | 123 | 14 | 110 | 3 | 18/35 |

Everything below follows from three readings of that table.

**Silence is the whole opportunity.** 110 of 250 produce nothing. Nothing
else on the table is close: converting half of them would take exact from
123 to about 178.

**Wrong execution is at its floor.** Three in 250. There is no room left
there, and optimising against it further optimises noise. It is a
constraint to hold, not a target to chase.

**Compute is not the constraint.** The dev bench was flat from roughly step
800 of 2380: the last twelve hours of round one bought nothing measurable.
A reward that has stopped teaching does not start again because it is given
more steps.

## What must be known before anything is trained

`train/why_abstain.py` splits the silent column into the three failures
that share it, because they have opposite cures:

- **the sentinel**, where the model answers NO_REQUEST to a message that
  does ask for something — a model that misread the request, and the only
  one of the three that is straightforwardly a training problem;
- **routed, missed the margin**, where the rewrite is right and not
  decisive — usually cured on the graph or in the reward, not by more
  training;
- **reached no capability**, where nothing the model wrote lands anywhere.

The proportions decide which levers below are worth pulling. A round
planned before that decomposition is a guess wearing a schedule.

## The levers, in order of expected value

### L1 — SFT on the model's own successes over its current failures

Rejection sampling, with the reward as the filter and no judge model and no
human labels anywhere:

1. take every training task the current model fails;
2. sample K=8 continuations per task at temperature 0.8;
3. score each with the routing reward already in `rewards.py`;
4. keep the candidates that execute the gold exactly, or a strict subset of
   it with nothing outside;
5. cap the kept candidates per task so an easy task cannot flood the mix.

Those pairs are new supervised data whose targets are known good *by the
measure that will later grade them*. The new SFT trains **from the base
model**, on the original mix plus this, and GRPO then runs on top of it.
Training SFT on top of the GRPO'd model instead would pull it back toward
the policy it started from, which is the one thing round one already
improved on.

Measure before committing: what fraction of failed tasks yields at least
one kept candidate. Tasks the model never solves in eight attempts produce
nothing here, and if they are the majority the lever is smaller than it
looks — which is itself the answer to whether 270M is the constraint.

### L2 — A reward that keeps teaching after coverage is won

Today a line that routes at margin 0.11 and one that routes at 0.45 earn
the same coverage credit. Above the threshold the reward is flat, so the
policy has no gradient toward being decisive, which is exactly the shape of
a run that plateaus while its bench still has room.

Make the credit continuous in the margin above the threshold, keeping the
wrong-execution penalty and the partial credit below it unchanged. This is
one function and one experiment: if the plateau was the reward's ceiling,
this moves it, and if it was not, nothing changes and the reward reverts.

### L3 — Compound questions get their share of the mix

Splits went from 10 to 18 of 35, so half the compound questions still
arrive as one line. Count what fraction of `grpo_train_v2.jsonl` asks for
more than one capability; if it is near the 14% the dev set shows, raise
it. The reward already pays partial credit for covering one of two, so the
signal exists and only the exposure is missing.

## What not to do

Do not train longer: the plateau is the evidence. Round two runs to roughly
a quarter of round one's steps unless the dev bench is still climbing at
that point, and the checkpoint is chosen by the bench as always.

Do not chase the wrong-execution count.

Do not change the base model until L1 reports how many failed tasks it
could not rescue. Reaching for a bigger model before the data lever is
spent is how a project stops being able to say what fixed what.

## The guard round two must not trip

The cure for too much silence is a model that answers more, and the obvious
way to fail is a model that answers when it should not. The screened
silence tasks stay in the mix, the bench keeps grading them, and wrong
execution is a **gate, not a metric**: a round that raises exact while
raising wrong above round one's three is a round that is rejected.

## Measurement, and why 250 is no longer enough

The dev bench samples 250 tasks. A difference of two or three is inside its
noise, which was tolerable for choosing between checkpoints of one run and
is not tolerable for judging whether a whole round helped. Round two is
judged on the **full 1,600 dev tasks** for its final verdict, with the
250-task sample kept only for the cheap per-checkpoint scan during
training. The frozen fire bench of 112 questions is the last word, run once,
on the winner alone.

Pre-registered, before anything is trained:

- **PASS**: exact rises beyond noise on the full dev set, wrong executions
  stay at or below round one's rate, and splits do not regress.
- **KILL**: wrong executions rise, or exact does not move. A round that
  moves nothing is reported as such and the levers are re-planned, not
  re-run with different hyperparameters.

## Order of work

| step | what | model |
|---|---|---|
| 0 | read `why_abstain.py`'s decomposition and pick the levers it justifies | Opus |
| 1 | rejection-sampling harness over the failed tasks, with the coverage report | Sonnet, under this file |
| 2 | the continuous-margin reward, behind a flag, with its unit tests | Opus |
| 3 | SFT from base on the augmented mix; KL reference updated to it | Sonnet |
| 4 | GRPO at a quarter of round one's steps, checkpoints judged as before | Sonnet |
| 5 | verdict on the full dev set, then the frozen gate on the winner | Opus |

Nothing here starts until the rest of the release is implemented.
