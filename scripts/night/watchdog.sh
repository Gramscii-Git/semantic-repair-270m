#!/bin/zsh
# Watches the dataset generation: checks every 5 minutes, repairs what it
# can, and speaks only when something is worth knowing — a fault, a repair,
# a milestone, or the end.
set -u
PROJECT=$HOME/progetti/semantic-repair-270m
DATA=$PROJECT/data/raw_night.jsonl
# 60k, not 100k (decided 20 Aug 08:45, measured): the 35B serves one
# request at a time, so every extra generated example delays the harvest
# labelling AND the consensus pass that cannot start until this server is
# free. Beyond the tranche already frozen, none of it reaches dataset v1
# — it is store for the error-driven tranches that come AFTER the first
# gate tells us where the model fails. 60k is four such tranches.
TARGET=60000
STEP=2500          # milestone spacing
STALL_LIMIT=2      # consecutive 5-minute checks without growth
LOG=/tmp/watchdog_gen.log

last=$(wc -l < "$DATA" 2>/dev/null || echo 0)
milestone=$(( (last / STEP) * STEP ))
stalls=0
repairs=0

while true; do
  sleep 300

  count=$(wc -l < "$DATA" 2>/dev/null || echo 0)
  alive=$(pgrep -f "[g]enerate.py" | wc -l | tr -d ' ')
  server=$(curl -s -m 10 http://127.0.0.1:8017/health 2>/dev/null | grep -c '"ok"' || true)

  # The generator counts only what IT wrote, so a run started on a
  # non-empty store would sail past the target and keep the 35B busy for
  # hours while the afternoon waits for it to die. The file count is the
  # number everyone else reads, so the file count is what stops it.
  if [ "$count" -ge "$TARGET" ]; then
    pkill -f "[g]enerate.py --target" 2>/dev/null
    echo "FATTO: generazione completa, $count esempi grezzi in magazzino (generatore fermato)"
    exit 0
  fi

  # the generator model went away or wedged: bring it back before
  # anything else. -k kills a running-but-wedged instance first; without
  # it, kickstart is a no-op on a server that still holds the port while
  # failing every health check, and the "repair" repairs nothing.
  if [ "$server" -eq 0 ]; then
    echo "GUASTO: il generatore su :8017 non risponde, lo riavvio"
    launchctl kickstart -k gui/$UID/it.gramscii.models.qwen36-35b >/dev/null 2>&1
    for i in {1..60}; do
      curl -s -m 5 http://127.0.0.1:8017/health 2>/dev/null | grep -q '"ok"' && break
      sleep 5
    done
    repairs=$((repairs + 1))
  fi

  # no growth for two checks, or the process is gone: restart generation
  if [ "$count" -le "$last" ] && [ "$count" -lt "$TARGET" ]; then
    stalls=$((stalls + 1))
  else
    stalls=0
  fi

  if [ "$alive" -eq 0 ] || [ "$stalls" -ge "$STALL_LIMIT" ]; then
    pkill -f "[g]enerate.py" 2>/dev/null
    sleep 3
    seed=$(( (RANDOM % 9000) + 1000 ))
    cd "$PROJECT" && nohup uv run --with httpx --with numpy --with python-dotenv \
      python pipeline/generate.py --target $TARGET --seed $seed \
      --out data/raw_night.jsonl >> $LOG 2>&1 &
    repairs=$((repairs + 1))
    stalls=0
    echo "RIPARATO: generazione ripartita (seme $seed) da $count esempi, riparazioni totali $repairs"
  fi

  # a milestone worth reporting
  if [ $((count / STEP * STEP)) -gt "$milestone" ]; then
    milestone=$((count / STEP * STEP))
    pct=$((100 * count / TARGET))
    echo "AVANZAMENTO: $count/$TARGET esempi grezzi ($pct%), riparazioni finora $repairs"
  fi

  last=$count
done
