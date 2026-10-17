#!/bin/bash
# The 0.8B's long briefs, drawn from the pieces of work of brief_sets.json, documents in reach: generate_roster.py's brief family, one process per seed, each its own raw file; odd seeds
# on the 27B (49371), even ones on Gemma (49372), every language.
#   run_briefs.sh BATCHES SEED...
exec </dev/null
cd /Users/robertomarras/progetti/semantic-repair-270m
PY=/Users/robertomarras/progetti/semantic-deterministic-graph/server/.venv/bin/python
P=/Users/robertomarras/progetti/semantic-deterministic-graph/runtime/training/leonardo-20261016/campaign-multitask-20261016/private
batches=$1; shift
pids=()
for seed in "$@"; do
  if [ $((seed % 2)) -eq 1 ]; then url=http://127.0.0.1:49371; name=qwen3.8-27b-multitask; key=$P/generator-key; card=data/round2/qwen27b-generation.json
  else url=http://127.0.0.1:49372; name=gemma4-31b-independent; key=$P/verifier-key; card=data/round2/gemma-generation.json; fi
  $PY pipeline/generate_roster.py --roster data/roster_round2_documents.json --brief-sets data/round2/brief_sets.json --model-url $url --model $name --generator $name \
    --sampling $card --key-file $key --families brief --languages it,en,fr,de,es --batches-per-cell $batches \
    --seed $seed --out data/round2/raw-brief2-seed$seed.jsonl > data/round2/brief2-seed$seed.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
echo "incarichi lunghi finiti: $(date '+%H:%M:%S')"
