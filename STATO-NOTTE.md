# Stato della notte 19→20 agosto (scritto 23:55 del 19)

Nota di servizio per la sessione, sopravvive a compact e riavvii.
Il piano completo con gli orari è in PLAN.md; la spec in spec.md.

## Processi in volo (tutti in background di questa sessione)

| compito | script | note |
|---|---|---|
| generazione sintetica fino a 100.000 | `pipeline/generate.py --target 100000 --seed 303` | append su `data/raw_night.jsonl`; prompt riletto a ogni lotto |
| guardiano generazione | `scratchpad/watchdog.sh` (Monitor persistente) | ripara e notifica ogni 2500 |
| tranche 1: freeze a 15k → giudizio → curate → render → gates → dry-run mlx | `scratchpad/judge_tranche.sh` | guardia auto-riparante sul 31B; resume per lotti interi |
| raccolte MASSIVE/PRESTO/OASST quando raw ≥ 60k | `scratchpad/queue_harvest.sh` | tre file `data/raw_{massive,presto,oasst}.jsonl` |
| pomeriggio: giudizio harvested → merge → curate → relabel 27B → render → gates | `scratchpad/afternoon.sh` | sequenziale; 27B solo a generazione finita |
| sonda CPT dopo il dry-run | `scratchpad/cpt_after_dryrun.sh` | criterio fisso: >1,6× vs EN → CPT prima di SFT |

Gli scratchpad stanno in
`/private/tmp/claude-501/-Users-robertomarras-progetti/0aa95d80-1aae-4666-a92a-589f0c520a6b/scratchpad/`.

## Server attesi accesi

- :8017 Qwen3.6-35B (generatore/etichettatore)
- :8020 Gemma-4-31B (giudice; spento e riacceso dagli script al bisogno)
- :9200 Llama 1B (repair di produzione SDG, serve al gate)
- :9201 embedder SDG
- :9225 Qwen3.8-27B: SOLO durante il relabel notturno, spento dopo

## Risultati attesi, in ordine

1. `data/tranche1_judged.jsonl` completo (~09:00 del 20)
2. `data/dataset_t1.jsonl` + `train/data/` + esito render_gate
3. riga "DRY-RUN TRAINING: OK/FALLITO" nell'output di judge_tranche
4. esito sonda CPT in `/tmp/cpt_probe_result.log`
5. raccolte etichettate (~16:00), giudicate (~22:30)
6. `data/dataset_v1.jsonl` + `data/preference_pairs.jsonl` (~04:00 del 21)

## Al risveglio / dopo compact / dopo crash

- Stato rapido: `wc -l data/*.jsonl` e `tail /tmp/afternoon.log /tmp/judge_tranche.log`
- Se qualcosa è morto: ogni pezzo riprende — generate va in append,
  judge.py ha --resume per lotti interi, le code sono rilanciabili.
- Il via al training (CPT se decretato, poi SFT) è di Roberto: gli si
  porta dataset v1 + dry-run + sonda e si aspetta il suo "parti".
- Il gate è `bench/repair_fires.py` nel repo SDG, intoccato, baseline
  22/42 con 0 harm (Llama 1B + F2 greedy).
