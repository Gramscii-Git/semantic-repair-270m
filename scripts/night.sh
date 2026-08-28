#!/bin/zsh
# One round of SFT, unattended, for whatever version you name:
#
#     scripts/night.sh v19
#
# Builds the mix from whatever data/ holds now, trains, picks the
# checkpoint through the gates, and measures the winner against the base
# model and EVERY version trained before it, on the same tasks in the same
# session. Nothing before it is touched.
#
# This replaces the per-version copies. A round that differs only by a
# number is one script with an argument, not a new file: the copies drifted
# apart, and a fix made in one of them was a fix nobody else got.
#
# If a step fails the run stops there and says so, because a half-built
# model measured as if it were whole is worse than no model.
set -u
[[ $# -eq 1 ]] || { print -u2 "uso: $0 <versione>, per esempio v19"; exit 2 }
V=$1
cd "$(dirname "$0")/.."
PROJECT=$PWD
# Absolute, because half this script runs from train/ and a relative path
# would send the phase titles to train/logs/ while the commands beside them
# still wrote here: the log then reads as if the run had stalled at the
# last title it managed to print.
LOG=$PROJECT/logs/night_$V.log
# An array, not a string: zsh does not word-split an unquoted parameter, so
# a string here is looked up as one command name and nothing runs. Unquoted
# `$MLX` expands to its words; quoted `"$MLX"`, as the --gate line needs,
# joins them back with spaces.
MLX=(uv run --with mlx-lm==0.31.3)
FULL=(uv run --with mlx-lm==0.31.3 --with py3langid --with python-dotenv
      --with pydantic --with pydantic-settings --with pyyaml --with httpx
      --with numpy)
SCRATCH=/private/tmp/claude-501/-Users-robertomarras-progetti/b1eb8966-b5c0-472f-b71a-046bf0f02385/scratchpad

say() { print -r -- "[$(date +%H:%M:%S)] $*" >> $LOG }
die() { say "FERMO: $*"; exit 1 }

[[ -e runs/gemma3-270m-$V ]] && die "runs/gemma3-270m-$V esiste gia': scegli un'altra versione"

say "== attendo che i generatori finiscano =="
while pgrep -f "pipeline/gap_" > /dev/null; do sleep 60; done
say "nessun generatore in corso"

say "== ricostruisco il mix in train/data_$V =="
$MLX --with py3langid python train/build_v17.py --out $PROJECT/train/data_$V >> $LOG 2>&1 || die "build fallita"
TRAIN=$(wc -l < train/data_$V/train.jsonl)
ITERS=$(cat train/data_$V/iters.txt 2>/dev/null || echo "")
say "train $V: $TRAIN righe, iterazioni $ITERS"
[[ $TRAIN -ge 80000 ]] || die "il train $V ha solo $TRAIN righe"

say "== configurazione $V =="
sed -e "s|^data: .*|data: \"train/data_$V\"|" \
    -e "s|^adapter_path: .*|adapter_path: \"runs/gemma3-270m-$V\"|" \
    -e "s|^iters: .*|iters: ${ITERS}|" \
    train/config_v17.yaml > train/config_$V.yaml || die "config non scritta"

say "== addestramento SFT $V =="
$MLX python -m mlx_lm lora -c train/config_$V.yaml >> $LOG 2>&1 || die "addestramento fallito"
say "addestramento finito"

say "== cancello: scelta del checkpoint fra quelli che passano =="
cd train
$MLX python pick_checkpoint.py --adapters ../runs/gemma3-270m-$V \
  --test data_$V/test.jsonl --limit 250 --stride 8 --finalists 3 \
  --gate "$MLX --with py3langid python bench_pairs_probe.py --adapters ../runs/gemma3-270m-$V" \
  >> $LOG 2>&1 || die "pick_checkpoint fallito"
$MLX --with py3langid python bench_pairs_probe.py --adapters ../runs/gemma3-270m-$V >> $LOG 2>&1
say "cancelli 1 e 3 riportati sopra"

# Every version that has a staged adapter, the new one last. Enumerated
# from disk rather than listed by hand: a contestant left out of the table
# by a stale list is a comparison that flatters whatever ran most recently.
say "== banco dell'instradamento: il nudo e ogni versione, sugli stessi compiti =="
rm -rf $SCRATCH/confronto && mkdir -p $SCRATCH/confronto
for dir in ../runs/gemma3-270m-*; do
  name=${dir:t:s/gemma3-270m-//}
  [[ -f $dir/adapter_config.json ]] || continue
  weights=$dir/adapters.safetensors
  [[ -f $weights ]] || weights=$dir/final_adapters.safetensors
  [[ -f $weights ]] || { say "  $name: nessun adapter messo in scena, fuori dal banco"; continue }
  mkdir -p $SCRATCH/confronto/$name
  cp $dir/adapter_config.json $SCRATCH/confronto/$name/
  cp $weights $SCRATCH/confronto/$name/adapters.safetensors
  say "  in gara: $name"
done
$FULL python score_on_env.py --adapters $SCRATCH/confronto --sample 900 \
  --bars served --dump $SCRATCH/dump_$V.jsonl >> $LOG 2>&1 || die "banco fallito"
cd ..
say "== FINITO: tabella nel registro, e le sonde qui sotto =="
$MLX python $SCRATCH/sonda2.py "$V" train/model $SCRATCH/confronto/$V >> $LOG 2>&1
say "== fine =="
