# Checkpoint degli addestramenti del 270M

Registro di quello che c'era in `runs/` e in `train/` l'8 settembre 2026,
prima della pulizia del disco. Le run di addestramento pesavano 92 GiB in
490 file `safetensors`; il modello pubblicato è uno solo, `sft-v19`, e i
suoi pesi finali restano in due posti (vedi in fondo). Tutto il resto è
stato cancellato: i numeri sotto sono l'unica traccia.

## Le run SFT (fine-tuning completo di google/gemma-3-270m)

Tutte con `mlx_lm lora --fine-tune-type full`, learning rate 1e-5, batch 8,
sequenze fino a 512 token, un checkpoint ogni 200 iterazioni più
`final_adapters.safetensors`. Il modello di partenza è `train/model`
(google/gemma-3-270m, copia unsloth, scaricata il 20 agosto).

| Run | Dati | Iterazioni | Checkpoint | Peso | Date | Esito |
|---|---|---:|---:|---:|---|---|
| gemma3-270m-v14 | train/data_v14 | 4.579 | 24 | 4,5 GiB | 23-24 ago | superata |
| gemma3-270m-v15 | train/data_v15 | 6.602 | 35 | 6,5 GiB | 24 ago | fusa in `train/model-v15`, GGUF `sft-v15-q8_0` |
| gemma3-270m-v16 | train/data_v16 | 4.698 | 24 | 4,5 GiB | 24 ago | superata (RESULTS-v16.md) |
| gemma3-270m-v17 | train/data_v17 | 19.072 | 97 | 18 GiB | 27 ago | fusa in `train/model-v17`; vincitore `final_adapters`: exact 276/1000 (27,6%), GATE1 gap 10 PASS, GATE3 3/3 PASS; i checkpoint 0011400 e 0009800 fallivano GATE3 2/3 |
| gemma3-270m-v18 | train/data_v18 | 20.076 | 102 | 19 GiB | 28 ago | fusa in `train/model-v18`, GGUF `sft-v18-q8_0` |
| gemma3-270m-v19 | train/data_v19 | 20.704 | 105 | 20 GiB | 28 ago - 1 set | **pubblicata**: `train/model-v19`, GGUF `sft-v19-q8_0` |
| gemma3-270m-v20 | train/data_v20 | 20.296 | 103 | 19 GiB | 28 ago | mai fusa, nessun `train/model-v20` |

I dataset `train/data_v14` … `train/data_v20` (jsonl, pochi MB) restano.

## Le run GRPO (LoRA sul modello SFT)

Piccole, 440 MB in tutto: `grpo-epoch` (13 checkpoint ogni 200 passi fino
a 2200, 21 ago), `grpo-long` (21 ago), `grpo-repair` (21 ago), `grpo-v17`
(27 ago). Il migliore era stato fuso in `train/model-grpo-best`;
PLAN-SFT-v17.md registra che, servito, perdeva la lista dei clienti.
Nessuna run GRPO è stata pubblicata.

## I modelli fusi in `train/`

| Cartella | Peso | Contenuto |
|---|---:|---|
| model | 549 MB | google/gemma-3-270m, base degli addestramenti (resta) |
| model-v19 | 543 MB | SFT v19 fusa, `model.safetensors` sha256 `f3a2d082…af40` (cancellata: i pesi HF sono su Hugging Face) |
| model-v15, model-v17, model-v18 | 543 MB l'una | SFT precedenti (cancellate) |
| model-sft-12000 | 543 MB | un checkpoint a 12.000 iterazioni, run non annotata (cancellato) |
| model-grpo-best | 543 MB | il migliore GRPO (cancellato) |

## Dove resta sft-v19

- `~/progetti/semantic-deterministic-graph/models/repair/sft-v19-q8_0.gguf`,
  sha256 `33b6cc73c7d306c9c81aa96c5a8ddb9dbfd46a5ac5d0388a2de45b5229928c56`,
  pinnato in `models/repair/model.yaml` e servito da SDG.
- https://huggingface.co/Gramscii-IT/SemanticRepair-270M (scheda con i numeri
  di valutazione) e il dataset
  https://huggingface.co/datasets/Gramscii-IT/semantic-repair-routing.

I GGUF intermedi che il comando `scripts/fuse-repair-model` di SDG scriveva
in `runtime/models/` (sft-v15, v16, v17, v18, v19, semantic-repair-270m-v15,
gemma-3-270m-base) sono stati cancellati anch'essi: il motore legge solo
`models/<seat>/`.
