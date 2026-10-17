#!/bin/bash
# More round-2 streams: SEEDS on MODEL (27b or gemma), each its own raw file, families as run_generation.sh draws them.
exec </dev/null
cd /Users/robertomarras/progetti/semantic-repair-270m
PY=/Users/robertomarras/progetti/semantic-deterministic-graph/server/.venv/bin/python
P=/Users/robertomarras/progetti/semantic-deterministic-graph/runtime/training/leonardo-20261016/campaign-multitask-20261016/private
model=$1; shift
if [ $model = 27b ]; then url=http://127.0.0.1:49371; name=qwen3.8-27b-multitask; key=$P/generator-key; card=data/round2/qwen27b-generation.json
else url=http://127.0.0.1:49372; name=gemma4-31b-independent; key=$P/verifier-key; card=data/round2/gemma-generation.json; fi
pids=()
for seed in "$@"; do
  (k=0; for families in question tangle compound; do
     k=$((k + 1)); per=5; [ $families = compound ] && per=1
     $PY pipeline/generate_roster.py --roster data/roster_round2.json --model-url $url --model $name --generator $name \
       --sampling $card --key-file $key --families $families --languages it,en,fr,de,es --batches-per-cell $per \
       --seed $((seed * 10 + k)) --out data/round2/raw-seed$seed.jsonl
   done) > data/round2/generation-seed$seed.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
echo "generazione $model finita: $(date '+%H:%M:%S')"
