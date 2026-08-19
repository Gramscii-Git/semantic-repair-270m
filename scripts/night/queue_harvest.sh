#!/bin/zsh
# Waits for the synthetic generation to finish, then labels the two
# harvested corpora in turn. One model at a time: they share the GPU.
set -u
PROJECT=$HOME/progetti/semantic-repair-270m
DATA=$PROJECT/data/raw_night.jsonl
TARGET=60000
IDLE_LIMIT=3

idle=0
while true; do
  count=$(wc -l < "$DATA" 2>/dev/null || echo 0)
  alive=$(pgrep -f "[g]enerate.py" | wc -l | tr -d ' ')
  [ "$count" -ge "$TARGET" ] && break
  if [ "$alive" -eq 0 ]; then
    idle=$((idle + 1)); [ "$idle" -ge "$IDLE_LIMIT" ] && break
  else
    idle=0
  fi
  sleep 300
done

echo "generazione sintetica conclusa a $(wc -l < "$DATA") esempi"
cd "$PROJECT" || exit 1
uv run --with httpx --with numpy --with python-dotenv \
  python pipeline/harvest.py --corpus massive --per-language 1200 --out data/raw_massive.jsonl
echo "MASSIVE etichettato: $(wc -l < data/raw_massive.jsonl 2>/dev/null || echo 0)"
uv run --with httpx --with numpy --with python-dotenv \
  python pipeline/harvest.py --corpus presto --per-language 1200 --out data/raw_presto.jsonl
echo "PRESTO etichettato: $(wc -l < data/raw_presto.jsonl 2>/dev/null || echo 0)"
uv run --with httpx --with pyarrow --with numpy --with python-dotenv \
  python pipeline/harvest.py --corpus oasst --per-language 1200 --out data/raw_oasst.jsonl
echo "OASST1 etichettato: $(wc -l < data/raw_oasst.jsonl 2>/dev/null || echo 0)"
