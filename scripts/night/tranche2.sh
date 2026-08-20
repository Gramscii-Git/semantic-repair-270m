#!/bin/zsh
# Judges a SECOND tranche (raw rows 15,000-30,000) with the idle judge.
#
# Why now: the 31B has nothing to do until the harvests land around 16:20,
# and the 35B is busy generating until then — so this costs nothing on the
# critical path. Whether these rows join dataset v1 is decided at merge
# time, with the consensus rate measured; judging them merely keeps the
# option open instead of throwing seven idle hours away.
#
# Same guard as judge_tranche.sh: progress is the health signal, judge.py
# resumes by row index, and an hour without movement ends it loudly.
set -u
PROJECT=$HOME/progetti/semantic-repair-270m
RAW=$PROJECT/data/tranche2_raw.jsonl
OUT=$PROJECT/data/tranche2_judged.jsonl
STATUS=/tmp/tranche_status.log
JUDGE_GGUF=$HOME/progetti/models/gemma-4-31B-qat-gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf
DEPS=(--with httpx --with numpy --with python-dotenv)

cd "$PROJECT" || exit 1
say() { echo "$1"; echo "$(date '+%H:%M:%S') $1" >> $STATUS; }

if [ ! -s "$RAW" ]; then
  until [ "$(wc -l < data/raw_night.jsonl)" -ge 30000 ]; do sleep 120; done
  sed -n '15001,30000p' data/raw_night.jsonl > "$RAW"
  say "tranche 2 congelata: $(wc -l < "$RAW") righe (grezze 15.001-30.000)"
fi

start_judge_server() {
  local pids i
  pids=$(lsof -nP -iTCP:8020 -sTCP:LISTEN -t 2>/dev/null)
  if [ -n "$pids" ]; then
    echo "$pids" | xargs kill 2>/dev/null
    for i in {1..12}; do
      [ -z "$(lsof -nP -iTCP:8020 -sTCP:LISTEN -t 2>/dev/null)" ] && break
      [ "$i" -eq 6 ] && echo "$pids" | xargs kill -9 2>/dev/null
      sleep 5
    done
  fi
  nohup llama-server -m "$JUDGE_GGUF" --host 127.0.0.1 --port 8020 \
    -c 8192 -ngl 99 --jinja \
    >> $HOME/progetti/companion-data/logs/models-gemma-31b.log 2>&1 &
  for i in {1..100}; do
    curl -s -m 5 http://127.0.0.1:8020/health 2>/dev/null | grep -q '"ok"' && return 0
    sleep 3
  done
  return 1
}

last=-1
stalls=0
while true; do
  count=$(wc -l < "$OUT" 2>/dev/null || echo 0)
  total=$(wc -l < "$RAW")
  [ "$count" -ge "$total" ] && break
  if [ "$count" -le "$last" ] && [ "$last" -ge 0 ]; then
    stalls=$((stalls + 1))
  else
    stalls=0
  fi
  last=$count
  if [ "$stalls" -ge 12 ]; then
    say "TRANCHE 2 INCOMPLETA: $count/$total dopo un'ora senza progresso"
    break
  fi
  if [ "$stalls" -ge 2 ] || ! pgrep -f "[j]udge.py --in data/tranche2_raw" >/dev/null; then
    if [ "$stalls" -ge 2 ] || ! curl -s -m 10 http://127.0.0.1:8020/health 2>/dev/null | grep -q '"ok"'; then
      say "GUASTO GIUDICE (tranche 2): riavvio il 31B ($count/$total)"
      pkill -f "[j]udge.py --in data/tranche2_raw" 2>/dev/null; sleep 3
      if ! start_judge_server; then
        say "il 31B non torna in salute; riprovo al prossimo giro"
        sleep 60
        continue
      fi
    fi
    if ! pgrep -f "[j]udge.py --in data/tranche2_raw" >/dev/null; then
      nohup uv run "${DEPS[@]}" python pipeline/judge.py \
        --in data/tranche2_raw.jsonl --out data/tranche2_judged.jsonl \
        >> /tmp/judge_tranche2.log 2>&1 &
      stalls=0
    fi
  fi
  sleep 300
done
say "TRANCHE 2 GIUDICATA: $(wc -l < "$OUT") righe su $(wc -l < "$RAW")"
