#!/bin/zsh
# The whole round for v18, unattended: wait for the two generators, build
# the mix, train, judge, and measure against everything that came before.
#
# v17 is never touched. If a step fails the run stops there and says so,
# because a half-built model measured as if it were whole is worse than
# no model.
set -u
cd "$(dirname "$0")/.."
PROJECT=$PWD
# Absolute, because half this script runs from train/ and a relative path
# would send the phase titles to train/logs/ while the commands beside them
# still wrote here: the log then reads as if the run had stalled at the
# last title it managed to print.
LOG=$PROJECT/logs/night_v18.log
# An array, not a string: zsh does not word-split an unquoted parameter, so
# a string here is looked up as one command name and nothing runs. Unquoted
# `$MLX` expands to its words; quoted `"$MLX"`, as the --gate line needs,
# joins them back with spaces.
MLX=(uv run --with mlx-lm==0.31.3)
SCRATCH=/private/tmp/claude-501/-Users-robertomarras-progetti/b1eb8966-b5c0-472f-b71a-046bf0f02385/scratchpad

say() { print -r -- "[$(date +%H:%M:%S)] $*" >> $LOG }
die() { say "FERMO: $*"; exit 1 }

say "== attendo i due generatori =="
while pgrep -f "gap_multi.py|gap_temporal.py" > /dev/null; do sleep 60; done
MULTI=$(wc -l < data/raw_multi.jsonl)
TEMP=$(wc -l < data/raw_temporal.jsonl)
say "generazione finita: multi $MULTI righe, temporali $TEMP righe"
[[ $MULTI -ge 4000 ]] || say "ATTENZIONE: il multi si è fermato a $MULTI (atteso ~6000)"
[[ $TEMP  -ge 3000 ]] || say "ATTENZIONE: le temporali si sono fermate a $TEMP (atteso ~4600)"

say "== ricostruisco il mix in train/data_v18 =="
$MLX --with py3langid python train/build_v17.py --out $PROJECT/train/data_v18 >> $LOG 2>&1 || die "build fallita"
TRAIN=$(wc -l < train/data_v18/train.jsonl)
ITERS=$(cat train/data_v18/iters.txt 2>/dev/null || echo "")
say "train v18: $TRAIN righe, iterazioni $ITERS"
[[ $TRAIN -ge 80000 ]] || die "il train v18 ha solo $TRAIN righe"

say "== configurazione v18 =="
sed -e 's|^data: .*|data: "train/data_v18"|' \
    -e 's|^adapter_path: .*|adapter_path: "runs/gemma3-270m-v18"|' \
    -e "s|^iters: .*|iters: ${ITERS}|" \
    train/config_v17.yaml > train/config_v18.yaml || die "config non scritta"

say "== addestramento SFT v18 =="
$MLX python -m mlx_lm lora -c train/config_v18.yaml >> $LOG 2>&1 || die "addestramento fallito"
say "addestramento finito"

say "== cancello: scelta del checkpoint fra quelli che passano =="
cd train
$MLX python pick_checkpoint.py --adapters ../runs/gemma3-270m-v18 \
  --test data_v18/test.jsonl --limit 250 --stride 8 --finalists 3 \
  --gate "$MLX --with py3langid python bench_pairs_probe.py --adapters ../runs/gemma3-270m-v18" \
  >> $LOG 2>&1 || die "pick_checkpoint fallito"
$MLX --with py3langid python bench_pairs_probe.py --adapters ../runs/gemma3-270m-v18 >> $LOG 2>&1
say "cancelli 1/3 riportati sopra"

say "== banco dell'instradamento: nudo, v15, v17, v18 sugli stessi 900 compiti =="
rm -rf $SCRATCH/quattro && mkdir -p $SCRATCH/quattro/v15 $SCRATCH/quattro/v17 $SCRATCH/quattro/v18
cp ../runs/gemma3-270m-v15/adapter_config.json ../runs/gemma3-270m-v15/adapters.safetensors $SCRATCH/quattro/v15/
cp ../runs/gemma3-270m-v17/adapter_config.json $SCRATCH/quattro/v17/
cp ../runs/gemma3-270m-v17/final_adapters.safetensors $SCRATCH/quattro/v17/adapters.safetensors
cp ../runs/gemma3-270m-v18/adapter_config.json $SCRATCH/quattro/v18/
cp ../runs/gemma3-270m-v18/adapters.safetensors $SCRATCH/quattro/v18/
$MLX --with py3langid --with python-dotenv --with pydantic --with pydantic-settings \
  --with pyyaml --with httpx --with numpy python score_on_env.py \
  --adapters $SCRATCH/quattro --sample 900 --bars served \
  --dump $SCRATCH/dump_quattro.jsonl >> $LOG 2>&1 || die "banco fallito"
cd ..
say "== FINITO: tabella nel registro, e le sonde qui sotto =="
$MLX python $SCRATCH/sonda2.py "v18" train/model $SCRATCH/quattro/v18 >> $LOG 2>&1
say "== fine =="
