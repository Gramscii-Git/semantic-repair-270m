# Stato della notte 19→20 agosto (aggiornato 01:45 del 20, dopo l'audit)

Nota di servizio per la sessione, sopravvive a compact e riavvii.
Il piano con gli orari è in PLAN.md; la spec in spec.md. Alle 00:00 un
audit a 14 agenti ha confermato 41 difetti; tutti i rilevanti sono stati
corretti e i processi rilanciati con le versioni riparate.

## Processi in volo e cosa li uccide

| compito | script | sopravvive alla morte della sessione? |
|---|---|---|
| generazione fino a 100.000 (conteggio FILE, seme 404) | `pipeline/generate.py` | SÌ (nohup, ppid 1) |
| guardiano generazione: ripara col `-k`, ferma il generatore a 100k | `scripts/night/watchdog.sh` (Monitor) | NO — figlio della sessione, unico rimasto: serve vivo in chat per i traguardi |
| tranche 1: giudizio→curate→render→gate→dry-run | `scripts/night/judge_tranche.sh` (pid 61835) | SÌ (nohup, ppid 1) |
| raccolte a raw≥60k (MASSIVE/PRESTO/OASST, retry+token HF) | `scripts/night/queue_harvest.sh` (pid 61836) | SÌ (nohup, ppid 1) |
| pomeriggio: giudizio harvested→merge→curate→relabel→render→gate, tutte le fasi con guardia | `scripts/night/afternoon.sh` | SÌ (nohup, ppid 1) |
| sonda CPT dopo il dry-run (frasi parallele per id) | `scripts/night/cpt_after_dryrun.sh` | SÌ (nohup, ppid 1) |

Alle 01:10 i task di sessione di giudice e raccolte sono stati uccisi dal
gestore dei task (non da un guasto): rilanciati staccati dalle copie
committate, ripresa esatta («resuming: 760 already judged»). Tutto ciò
che produce dati ora gira staccato; solo il guardiano resta in sessione,
e la sua morte costa solo la riparazione automatica, non dati (il
pomeriggio si sblocca comunque: gate su watchdog-morto + generatore-morto).
Se la sessione muore: rilanciare il solo watchdog da `scripts/night/`.

## File di stato stabili (mai i file di output dei task)

- `/tmp/tranche_status.log` — pietre miliari della tranche, incluso il
  marker `DRY-RUN TRAINING` che la sonda CPT osserva
- `/tmp/afternoon_status.log` — pietre miliari del pomeriggio
- log grezzi: `/tmp/gen100k.log`, `/tmp/judge_tranche.log`,
  `/tmp/judge_harvested.log`, `/tmp/relabel.log`, `/tmp/dryrun.log`

## Server attesi accesi

- :8017 Qwen3.6-35B (generatore/etichettatore) — riparato dal guardiano con `kickstart -k`
- :8020 Gemma-4-31B (giudice) — acceso/spento dalle guardie al bisogno
- :9200 Llama 1B + :9201 embedder (SDG, servono a curate e al gate)
- :9225 Qwen3.8-27B SOLO durante il relabel, spento dopo; il guardiano
  della generazione viene ritirato PRIMA che salga

## Risultati attesi, in ordine

1. `data/tranche1_judged.jsonl` completo, OGNI riga con `index` (~08:00)
2. `data/dataset_t1.jsonl` + `train/data/` + esito render_gate (exit 1 su FAIL)
3. riga "DRY-RUN TRAINING: OK/FALLITO" in `/tmp/tranche_status.log`
4. esito sonda CPT in `/tmp/cpt_probe_result.log`
5. raccolte etichettate, poi giudicate con guardia (pomeriggio/sera)
6. `data/dataset_v1.jsonl` + `data/preference_pairs.jsonl` (~03:00 del 21):
   ogni riga curata finisce in ESATTAMENTE uno dei due file

## Al risveglio / dopo compact / dopo crash

- Stato rapido: `wc -l data/*.jsonl` e `tail /tmp/*_status.log`
- Il via al training è di Roberto: prima si ricalcolano gli iters dal
  train split vero (passo bloccante in PLAN.md), poi CPT se decretato,
  poi SFT. Il modello locale è `train/model` (template identità già
  iniettato e auto-verificato da `train/prepare_model.py`).
- Il gate è `bench/repair_fires.py` nel repo SDG, intoccato, baseline
  22/42 con 0 harm (Llama 1B + F2 greedy).
- Verdetto injection_meta validato per esecuzione alle 00:50: 17/19
  accettati col prompt attuale (era 26%): la famiglia dell'astensione
  sopravvive al giudice.
