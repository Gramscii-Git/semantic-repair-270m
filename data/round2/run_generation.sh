#!/bin/bash
# Round 2's raw rows from the 27B on Leonardo, six seeds side by side through the tunnel at 49371.
exec </dev/null
cd /Users/robertomarras/progetti/semantic-repair-270m
PY=/Users/robertomarras/progetti/semantic-deterministic-graph/server/.venv/bin/python
KEY=/Users/robertomarras/progetti/semantic-deterministic-graph/runtime/training/leonardo-20261016/campaign-multitask-20261016/private/generator-key
pids=()
for seed in 1 2 3 4 5 6; do
  (k=0; for families in question tangle compound; do
     k=$((k + 1)); per=5; [ $families = compound ] && per=1
     $PY pipeline/generate_roster.py --roster data/roster_round2.json --model-url http://127.0.0.1:49371 \
       --model qwen3.8-27b-multitask --generator qwen3.8-27b-multitask --sampling data/round2/qwen27b-generation.json \
       --key-file $KEY --families $families --languages it,en,fr,de,es --batches-per-cell $per --seed $((seed * 10 + k)) \
       --out data/round2/raw-seed$seed.jsonl
   done) > data/round2/generation-seed$seed.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
echo "generazione finita: $(date '+%H:%M:%S')"
