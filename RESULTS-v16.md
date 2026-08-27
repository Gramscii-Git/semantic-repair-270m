# v16 — the abstention share per language, and why it is not served

**Verdict: the hypothesis was right about the cause and wrong about the
cure.** Balancing the abstention share by language removes two thirds of
the language bias and costs more than it removes. `v15` keeps the seat.

## What was wrong with v15's mix

`build_v15.py` keeps abstentions at 20% of the whole mix, drawn from one
shuffled pool. The pool is not balanced by language, so neither is what
comes out of it — the abstentions arrive as a flat quota per language while
the real requests do not, because the corpus holds eleven times as many
English ones.

| | real requests | NO_REQUEST | ratio |
|---|---|---|---|
| English | 13,791 | 1,045 | **13.2 : 1** |
| German | 2,306 | 1,098 | 2.1 : 1 |
| Spanish | 1,925 | 1,002 | 1.9 : 1 |
| French | 1,821 | 1,160 | 1.6 : 1 |
| **Italian** | 1,260 | 1,001 | **1.3 : 1** |

So the mix does not teach "this message carries no request". It teaches,
language by language, how often to expect one: in English one time in
fourteen, in Italian a coin flip.

## What the served model learned from it

Sixty held-out English requests from `data_v15/test.jsonl`, translated to
Italian by the 27B so the content is held still and only the language
moves, asked of each model through its own tuned surface, greedy:

| | abstains in English | abstains in Italian | gap |
|---|---|---|---|
| v15 | 2/60 — 3% | **14/60 — 23%** | **20 points** |
| v16 | 2/60 — 3% | 6/60 — 10% | 7 points |

Answered in English and refused in Italian: **13 of 60 for v15, 5 for
v16**. One case goes the other way in both. The bias is real, it is the
ratio that causes it, and evening the ratio removes two thirds of it.

## What it cost, which is why v16 is not served

`bench/repair_fires.py`, 98 fires, both models measured in the same
session against the same workspace — not against this morning's table,
which was taken before today's graph changes and is no longer comparable.

| | exact | safe | covered | abstain | harm | acts out of scope |
|---|---|---|---|---|---|---|
| **v15** | 7 | 12 | **19** | 41 | 0 | **0** |
| v16 | 7 | 10 | 17 | 43 | 0 | **1** |

v16 covers two fires fewer, abstains twice more, and acts once on a
message that asked for nothing. The one property v15 has and no other
model measured for this seat has — it never acts wrongly — came from the
abstention share being high, and lowering it broke exactly that.

The two measurements do not contradict each other. v16 recognises Italian
requests better and recognises non-requests worse. They are two different
abilities, and this mix moved data from one to the other instead of adding
any.

## What follows

Generating more non-English real requests, keeping every abstention. That
raises the ratio without taking anything away, and it is the only version
of this repair that both measurements would accept. Italian needs the
most: 1,260 real requests against English's 13,791.

Kept for that run: `train/build_v16.py` and `train/config_v16.yaml` build
and train this mix reproducibly, and the sixty translated pairs are the
bench that says whether the bias moved.
