# Where the data comes from and where it goes

Read this before touching `data/`. It exists because the answer was only
reconstructable by reading five scripts in the right order, and everyone
doing that reconstruction got a different answer, including me.

Every number here was produced by rerunning the real code path on 2026-08-28,
not by reading it. The builder simulation reproduces `train/data_v18/`
character for character.

## The two chains

    data/*.jsonl ──glob, by filename──┐
                                      ├──> build_v17.py ──> train/data_<v>/ ──> SFT
    data/recovered_targets.jsonl ─────┘                          (mlx_lm lora)

    data/grpo_train_<v>.jsonl ────> grpo_train.py ────> runs/grpo-<v>/
       + the reward environment: reward_graphs.json, reward_graphs_multi.json

They share nothing but the disk. A file that feeds one never feeds the
other, and the filename is what decides: a name containing `grpo_train` is
kept out of the SFT mix, everything else `.jsonl` is pulled in.

## The SFT mix, as it actually ran for v18

`train/build_v17.py`, launched by `scripts/night.sh`. It imports `harvest`,
`sources`, `language_of` and `as_training` from `build_v15.py` and adds the
translation branch that `build_v15` does not have.

**Two roads in.** The glob (`build_v15.py:56`) takes `data/*.jsonl` minus any
name containing `date_gate`, `reward_tasks`, `reward_graphs`, `dev_tasks`,
`grpo_train`, `rejection_`, `prova_`. The direct road takes
`data/recovered_targets.jsonl` (`build_v17.py:91`), plus three bench files
read only to be excluded.

**The funnel, and it adds up exactly:**

| | rows |
|---|---|
| `.jsonl` in `data/` | 67 |
| excluded by name, never opened | 14 files, 117,525 rows |
| read | 53 files, 540,344 rows |
| duplicate messages | 301,079 |
| no `message` or no `requests` | 82,750 |
| `verdict: REJECT` | 72,996 |
| unreadable | 0 |
| **unique harvested** | **83,519** |

**Only 20 of the 53 files contribute a single row.** The other 33 are read
for 249,105 rows and give nothing: thirteen have no `requests` field at all,
twenty are entirely duplicates or entirely rejected.

The five that matter, in the v18 build:

| file | read | harvested | in the mix |
|---|---|---|---|
| night_gated.jsonl | 36,129 | 36,121 | 35,857 |
| all_judged.jsonl | 30,382 | 15,068 | 14,727 |
| raw_night.jsonl | 60,016 | 7,568 | 7,496 |
| all_judged_v5.jsonl | 39,516 | 4,689 | 4,580 |
| all_judged_v3.jsonl | 30,382 | 3,957 | 3,944 |

**The translations join on a pair, not on the message.** The key is
`(message lowercased, English target)`, `build_v17.py:126` and `:131`,
because `harvest` picks whichever file sorts first and two sources can carry
the same question with different answers. 44,970 of 45,776 dropped rows were
recovered.

**The gate that must pass** (`build_v17.py:178-187`): at least 95% of each
language's dropped rows recovered, and abstentions under 20%. For v18:
French 98.18%, German 98.98%, Italian 96.82%, Spanish 98.87%, abstentions
12.98%. Without `--allow-partial` a failure writes nothing.

**What came out**, measured on `train/data_v18/train.jsonl` itself:

| | |
|---|---|
| rows | 80,307 train, 1,000 valid, 1,000 test, iters 20,076 |
| English | 21.8% |
| Spanish | 20.4% |
| German | 20.2% |
| French | 20.0% |
| Italian | 17.6% |
| abstentions | 13.0% |
| answers of more than one line | 14.4% |

## The GRPO corpus

The trainer reads ONE file, named in the config. `config_grpo_v17.yaml:56`
points at `data/grpo_train_v17.jsonl` and `:53` starts from
`train/model-v17`.

A row is three chat turns; the assistant turn is a JSON string carrying
`graph`, `gold`, `language` and optionally `said`. The reward raises
`KeyError` without `graph` or `gold`, and a preflight check refuses to start
if any gold is not a node of its graph.

Genealogy, established by comparing the files row by row:

| file | rows | what changed |
|---|---|---|
| grpo_train_v13 | 14,283 | the base |
| grpo_train_v15 | 14,283 | language prefix copied into the reference |
| grpo_train_v17 | 14,283 | `said` stamped on 1,407 rows |
| grpo_train_v18 | 14,283 | `said` restamped with the current vocabularies: 2,113 rows |
| grpo_train_graphs | 2,521 | new, and the only ones whose gold is proved reachable |

**Three things are disconnected right now**, and each is a few minutes of
work that nobody has done:

1. No config names `grpo_train_v18.jsonl`. Starting phase G today would use
   the corpus with 1,407 dates instead of 2,113.
2. `grpo_train_graphs.jsonl` is a separate file and the trainer reads one.
   They have to be merged.
3. `model_path` is `train/model-v17`. v18 won the bench and was never fused:
   `train/` holds `model-v15` and `model-v17`, no `model-v18`. Fusing is what
   phase F of the chain does.

## The reward environment

`data/reward_graphs.json`, 10,515 graphs, built by `build_reward_env.py` from
`wave1_router_source.jsonl`. A graph's key is `domain|node1|node2|...` with
the names sorted, and it identifies the capability list a message was shown.

`data/reward_graphs_multi.json`, 942 graph-language entries over 929 distinct
graphs: Italian 432, Spanish 238, French 137, German 135. English is absent
by design, its contracts live in the first file.

**A non-English row whose graph is missing here is not refused, it is scored
against the English contracts.** Measured on fifty non-English tasks, that
fallback pays +0.330 for answering in English against +0.180 for answering in
the question's language. Any generator writing non-English rows must draw
only from the translated set.

## What is dead

An inventory of 261 entries on 2026-08-28 found 149 alive, 68 dead, 44
uncertain. Dead means no script in the repository names it, proved by grep.
The largest:

- **four curated datasets**, `dataset_v2`, `v11`, `v12`, `v13`, 61,000 rows.
  The mix stopped going through the curated files: `build_v17` reads the raw
  and judged ones directly.
- **two `premature-0115` snapshots**, renamed by hand one night in August and
  never named again.
- **eleven training configs**: `config_all`, `config_raw`, `config_v11`,
  `v14`, `v15`, `v16` and others that nothing launches.
- **`build_v16.py`**, named only by the prose of an old result file.
- **`runs/`, 53 GB**, of which 277 intermediate checkpoints across five
  rounds. Each round already has its winner staged as `adapters.safetensors`;
  the rest existed only to choose it. Keep them while a round could be
  re-judged under a changed gate rule, delete them when it is closed.

## Traps that are still armed

**`recovered_targets.jsonl` is read twice.** It comes in by the direct road,
and the glob also opens it because its name matches nothing in the exclusion
list. It contributes nothing only because it has no `requests` field. Same
for its backup and for `refused_targets.jsonl`: 56,829 rows whose exclusion
rests on a field name, not on a decision. Change that format and they enter
the mix with nobody choosing it.

**The first file alphabetically wins a duplicate.** `harvest` keeps the first
occurrence of a message. The `REJECT` filter runs BEFORE the duplicate check,
so a row readmitted from REJECT to ACCEPT in a later file does get in. What
is lost is a corrected language label on a row that was already accepted.

**A column that rises when the model fails cannot gate anything.** The bench
used to print `spezza`, which counted splits attempted regardless of where
the lines landed. It is now `multi`, compound questions answered whole.

**One round is one script with an argument.** `scripts/night.sh <version>`.
The per-version copies drifted, and a fix made in one was a fix no other got.
