# Stato della notte 19→20 agosto (aggiornato 01:45 del 20, dopo l'audit)

Nota di servizio per la sessione, sopravvive a compact e riavvii.
Il piano con gli orari è in PLAN.md; la spec in spec.md. Alle 00:00 un
audit a 14 agenti ha confermato 41 difetti; tutti i rilevanti sono stati
corretti e i processi rilanciati con le versioni riparate.

## Processi in volo e cosa li uccide

| compito | script | sopravvive alla morte della sessione? |
|---|---|---|
| generazione fino a **60.000** (conteggio FILE, seme 404) | `pipeline/generate.py` | SÌ (nohup, ppid 1) |
| guardiano generazione: ripara col `-k`, ferma il generatore a 60k | `scripts/night/watchdog.sh` (Monitor) | NO — figlio della sessione, unico rimasto: serve vivo in chat per i traguardi |
| ~~tranche 1~~ **FATTA alle 08:02 del 20** | `scripts/night/judge_tranche.sh` | concluso |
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

## Risultati, in ordine

1. FATTO 08:00 — `data/tranche1_judged.jsonl` 15.000/15.000, zero buchi,
   zero verdetti sintetici, 9.829 accettati (66%)
2. FATTO 08:02 — `data/dataset_t1.jsonl` 8.820 puliti, `train/data/`
   (train 7.926 / valid 471 / test 423), render_gate 7 PASS su 7
3. FATTO 08:02 — DRY-RUN TRAINING **OK**: loss 2,656, 100,3M parametri
   addestrabili (37,4% = tutti e 18 i blocchi), picco 3,3 GB
4. FATTO 08:15 — sonda CPT: **niente CPT**, peggior lingua de 1,11×
   (criterio 1,6×); en 1,00 fr 0,95 it 1,08 es 1,08
5. atteso ~16:30 → ~22:00 — generazione ferma a 60k, raccolte etichettate,
   poi giudicate con guardia
6. atteso ~03:00 del 21 — `data/dataset_v1.jsonl` +
   `data/preference_pairs.jsonl`: ogni riga curata finisce in ESATTAMENTE
   uno dei due file

## DATASET V1: FATTO, gate PASS (07:57 del 21)

- ingresso consenso 12.178 curati (tranche1 + massive 5.990 + presto
  4.770 + oasst 4.622, tutte giudicate complete) → **6.033 esempi SFT**
  (entrambi i maestri concordi) + **6.145 coppie DPO** (disaccordi,
  per un eventuale stadio di preferenza). Ogni riga in esattamente uno
  dei due file.
- renderizzato: train 5.411 / valid 346 / test 276; render_gate PASS.
- iters ricalcolati e scritti in config: 1352 (= 2 x 5411 / 8).
- incidente della notte: la tranche 2 era scattata all'INIZIO del
  consenso (trigger su esistenza-file, sbagliato) rubando GPU al 27B;
  fermata e ri-armata su "afternoon.sh uscito". Un file che esiste non
  dice "fase conclusa".
- IL VIA ALL'SFT E' DI ROBERTO. Comando: cd train && il config
  config_gemma3_270m_base.yaml; selezione checkpoint sul dev-gate, MAI
  su val loss; una sola misura finale su bench/repair_fires.py (barra:
  exact 14, harm 4 della coppia Qwen3-1.7B+F2).

## Al risveglio / dopo compact / dopo crash

- Stato rapido: `wc -l data/*.jsonl` e `tail /tmp/*_status.log`
- Il via al training è di Roberto: prima si ricalcolano gli iters dal
  train split vero (passo bloccante in PLAN.md), poi CPT se decretato,
  poi SFT. Il modello locale è `train/model` (template identità già
  iniettato e auto-verificato da `train/prepare_model.py`).
- Materiale wave1 valutato (2026-08-20): ~38k utterances buone e già
  verificate riusabili per il 270M (router 24.4k con 5.076 multi-intento
  pre-identificate e 4.683 con history; gatekeeping 8.7k; portinaio 4.8k).
  NON sono training pronti: il bersaglio è di un altro compito (etichette,
  non riscritture). Diventano training passando da pipeline/judge.py come
  le raccolte; ingresso post-primo-gate, pesato sul sillabo
  (data/syllabus_qwen17b.md). Copia locale in scratchpad/wave1, sorgente
  HF privato Gramscii/gramscii-wave1-dataset.
- Il gate è `bench/repair_fires.py` nel repo SDG. ATTENZIONE: il motore
  è gerarchico (il grafo disegnato È la rotta) e il 2026-08-20 pomeriggio
  il modello di produzione è CAMBIATO: ora è Qwen3-1.7B Q8 (F2 greedy,
  thinking off, scelto sul banco contro Llama 1B / Qwen3.5-0.8B /
  Qwen3.5-2B). Baseline certificata sul processo di produzione, identica
  su 2 repliche: 112 domande, 78 fuochi — labelled 45: exact 14, safe 7,
  abstain 22, harm 2; none 33: abstain 31, harm 2 (harm totali 4). QUESTO
  è il metro che SemanticRepair-270M deve battere; il bersaglio post-SFT
  è batterlo col prompt minimo (prompts/repair-post-sft-target.md). Le
  barre vecchie (22/42 sul piatto, exact 13 con Llama) non sono più
  confrontabili.
- Verdetto injection_meta validato per esecuzione alle 00:50: 17/19
  accettati col prompt attuale (era 26%): la famiglia dell'astensione
  sopravvive al giudice.
