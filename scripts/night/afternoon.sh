#!/bin/zsh
# Tomorrow afternoon, unattended: waits for the harvests, judges the human
# rows, merges everything judged, curates, runs the second teacher on the
# curated set, renders, gates. One heavy model at a time, strictly — and
# every multi-hour phase sits inside a self-healing guard, because a
# server that cannot crash overnight is a server nobody measured.
set -u
PROJECT=$HOME/progetti/semantic-repair-270m
STATUS=/tmp/afternoon_status.log
DEPS=(--with httpx --with numpy --with python-dotenv --with pydantic-settings --with psycopg --with pyyaml --with pyarrow)
JUDGE_GGUF=$HOME/progetti/models/gemma-4-31B-qat-gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf
ALT_GGUF=$HOME/progetti/models/qwen38-27b-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf
cd "$PROJECT" || exit 1

say() { echo "$1"; echo "$(date '+%H:%M:%S') $1" >> $STATUS; }

free_port() {  # $1 = port; SIGTERM, then SIGKILL: 17 GB unmaps slowly
  local pids i
  pids=$(lsof -nP -iTCP:$1 -sTCP:LISTEN -t 2>/dev/null)
  [ -z "$pids" ] && return 0
  echo "$pids" | xargs kill 2>/dev/null
  for i in {1..12}; do
    [ -z "$(lsof -nP -iTCP:$1 -sTCP:LISTEN -t 2>/dev/null)" ] && return 0
    [ "$i" -eq 6 ] && echo "$pids" | xargs kill -9 2>/dev/null
    sleep 5
  done
}

start_server() {  # $1 = port, $2 = gguf, $3 = log name
  free_port $1
  nohup llama-server -m "$2" --host 127.0.0.1 --port $1 -c 8192 -ngl 99 --jinja \
    >> $HOME/progetti/companion-data/logs/$3 2>&1 &
  local i
  for i in {1..100}; do
    curl -s -m 5 http://127.0.0.1:$1/health 2>/dev/null | grep -q '"ok"' && return 0
    sleep 3
  done
  return 1
}

# 1-2. Each harvest is judged as soon as IT is finished, not when all
#      three are: the labeller (35B) and the judge (31B) are different
#      servers whose coexistence is measured, so waiting for the last
#      corpus before starting the first judgement would idle the judge
#      for hours and push everything downstream by the same hours.
#
#      "Corpus C is finished" is read off the queue's own order
#      (massive -> presto -> oasst): the next file appearing means the
#      previous corpus is closed. The whole queue being gone closes
#      whatever is left, with a grace period so a crashed queue does not
#      deadlock the night.
queue_alive() {
  pgrep -f "[h]arvest.py" >/dev/null || pgrep -f "[q]ueue_harvest.sh" >/dev/null
}

wait_for_corpus() {  # $1 = this corpus, $2 = the file that follows it ("" = last)
  local grace=0
  while true; do
    if [ -n "$2" ] && [ -s "data/raw_$2.jsonl" ]; then return 0; fi
    if ! queue_alive; then
      grace=$((grace + 1))
      [ "$grace" -ge 3 ] && { say "coda raccolte non più attiva: chiudo su $1"; return 0; }
    else
      grace=0
    fi
    sleep 300
  done
}

T_RAW=$(wc -l < data/tranche1_raw.jsonl 2>/dev/null || echo 0)
T_JUD=$(wc -l < data/tranche1_judged.jsonl 2>/dev/null || echo 0)
[ "$T_JUD" -lt "$T_RAW" ] && say "ATTENZIONE: tranche1 incompleta ($T_JUD/$T_RAW), la fondo comunque"

# Judge each harvest under the same guard judge_tranche uses: progress is
# the only health signal that cannot lie. judge.py resumes by row index,
# so killing it mid-batch loses nothing and redoes nothing.
judge_guarded() {  # $1 = corpus name
  local IN=data/raw_$1.jsonl OUT=data/judged_$1.jsonl
  if [ ! -s "$IN" ]; then
    say "raccolta $1 assente: salto"
    return
  fi
  local total last stalls count
  total=$(wc -l < "$IN")
  last=-1
  stalls=0
  while true; do
    count=$(wc -l < "$OUT" 2>/dev/null || echo 0)
    [ "$count" -ge "$total" ] && break
    if [ "$count" -le "$last" ] && [ "$last" -ge 0 ]; then
      stalls=$((stalls + 1))
    else
      stalls=0
    fi
    last=$count
    if [ "$stalls" -ge 12 ]; then
      say "GIUDIZIO $1 INCOMPLETO: $count/$total dopo un'ora senza progresso"
      break
    fi
    if [ "$stalls" -ge 2 ] || ! pgrep -f "[j]udge.py --in data/raw_$1" >/dev/null; then
      if [ "$stalls" -ge 2 ] || ! curl -s -m 10 http://127.0.0.1:8020/health 2>/dev/null | grep -q '"ok"'; then
        say "GUASTO GIUDICE ($1): riavvio il 31B (giudicati $count/$total)"
        pkill -f "[j]udge.py --in data/raw_$1" 2>/dev/null; sleep 3
        if ! start_server 8020 "$JUDGE_GGUF" models-gemma-31b.log; then
          say "il 31B non torna in salute; riprovo al prossimo giro"
          sleep 60
          continue
        fi
      fi
      if ! pgrep -f "[j]udge.py --in data/raw_$1" >/dev/null; then
        nohup uv run "${DEPS[@]}" python pipeline/judge.py \
          --in "$IN" --out "$OUT" >> /tmp/judge_harvested.log 2>&1 &
        stalls=0
      fi
    fi
    sleep 300
  done
  say "giudicato $1: $(wc -l < "$OUT" 2>/dev/null || echo 0)/$total"
}

wait_for_corpus massive presto
judge_guarded massive
wait_for_corpus presto oasst
judge_guarded presto
wait_for_corpus oasst ""
judge_guarded oasst
say "raccolte: massive $(wc -l < data/raw_massive.jsonl 2>/dev/null || echo 0), presto $(wc -l < data/raw_presto.jsonl 2>/dev/null || echo 0), oasst $(wc -l < data/raw_oasst.jsonl 2>/dev/null || echo 0)"

# 3. merge every judged file that exists and curate once. tranche2 is
#    judged with the judge's otherwise idle morning; it joins only if it
#    is COMPLETE, so a half-judged file can never quietly shrink the mix.
MERGE=(data/tranche1_judged.jsonl)
if [ -s data/tranche2_judged.jsonl ] && [ -s data/tranche2_raw.jsonl ] && \
   [ "$(wc -l < data/tranche2_judged.jsonl)" -ge "$(wc -l < data/tranche2_raw.jsonl)" ]; then
  MERGE+=(data/tranche2_judged.jsonl)
  say "tranche 2 completa: entra nella fusione ($(wc -l < data/tranche2_judged.jsonl) righe)"
else
  say "tranche 2 non completa: resta fuori dalla fusione"
fi
for F in data/judged_massive.jsonl data/judged_presto.jsonl data/judged_oasst.jsonl; do
  [ -s "$F" ] && MERGE+=("$F")
done
cat "${MERGE[@]}" > data/all_judged.jsonl
uv run "${DEPS[@]}" python pipeline/curate.py --in data/all_judged.jsonl --out data/dataset_full.jsonl
say "curato: $(wc -l < data/dataset_full.jsonl) esempi da ${#MERGE[@]} file"

# 4. the judge yields to the second teacher. The 27B has NEVER been
#    measured beside the 35B, so this waits for the generation to be
#    truly over: the raw store at its target (or the watchdog gone, which
#    only happens after it — or after a session death, in which case a
#    dead generator is final) AND no generate.py alive. Then the watchdog
#    is retired so nothing can resurrect the 35B behind our back.
until { [ "$(wc -l < data/raw_night.jsonl)" -ge 60000 ] || ! pgrep -f "[w]atchdog.sh" >/dev/null; } && ! pgrep -f "[g]enerate.py --target" >/dev/null; do
  sleep 300
done
pkill -f "[w]atchdog.sh" 2>/dev/null
free_port 8017
free_port 8020

# relabel under the same guard: relabel.py resumes by index and writes
# every input row to exactly one of its two outputs, so progress is the
# sum of the two and completion is progress == input.
TOTAL=$(wc -l < data/dataset_full.jsonl)
last=-1
stalls=0
while true; do
  count=$(( $(wc -l < data/dataset_v1.jsonl 2>/dev/null || echo 0) + $(wc -l < data/preference_pairs.jsonl 2>/dev/null || echo 0) ))
  [ "$count" -ge "$TOTAL" ] && break
  if [ "$count" -le "$last" ] && [ "$last" -ge 0 ]; then
    stalls=$((stalls + 1))
  else
    stalls=0
  fi
  last=$count
  if [ "$stalls" -ge 12 ]; then
    say "CONSENSO INCOMPLETO: $count/$TOTAL dopo un'ora senza progresso"
    break
  fi
  if [ "$stalls" -ge 2 ] || ! pgrep -f "[r]elabel.py" >/dev/null; then
    if [ "$stalls" -ge 2 ] || ! curl -s -m 10 http://127.0.0.1:9225/health 2>/dev/null | grep -q '"ok"'; then
      say "GUASTO 27B: riavvio (consenso a $count/$TOTAL)"
      pkill -f "[r]elabel.py" 2>/dev/null; sleep 3
      if ! start_server 9225 "$ALT_GGUF" qwen38-27b-bench.log; then
        say "il 27B non torna in salute; riprovo al prossimo giro"
        sleep 60
        continue
      fi
    fi
    if ! pgrep -f "[r]elabel.py" >/dev/null; then
      nohup uv run "${DEPS[@]}" python pipeline/relabel.py \
        --in data/dataset_full.jsonl --out data/dataset_v1.jsonl \
        >> /tmp/relabel.log 2>&1 &
      stalls=0
    fi
  fi
  sleep 300
done
free_port 9225
say "consenso: $(wc -l < data/dataset_v1.jsonl 2>/dev/null || echo 0) esempi | coppie DPO: $(wc -l < data/preference_pairs.jsonl 2>/dev/null || echo 0) | ingresso: $TOTAL"

# 5. render and gate, with the gate actually able to stop the claim
uv run "${DEPS[@]}" python pipeline/render.py --in data/dataset_v1.jsonl --out train/data
if uv run "${DEPS[@]}" python pipeline/render_gate.py --data data/dataset_v1.jsonl; then
  say "DATASET V1 COMPLETO: $(wc -l < data/dataset_v1.jsonl) esempi, renderizzato in train/data, gate PASS"
else
  say "DATASET V1 RENDERIZZATO MA GATE FALLITO: non usare train/data prima di aver letto i FAIL"
fi
