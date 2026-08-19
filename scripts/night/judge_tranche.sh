#!/bin/zsh
# Judges tranche 1 in parallel with generation, with a self-healing guard,
# then curates, renders, gates, and dry-runs the real trainer.
#
# Division of labour with judge.py: judge.py never advances past a
# transport error (it retries the same batch with a 180s timeout), so
# this guard's only jobs are (a) restart a dead/wedged 31B, (b) restart
# a dead/wedged judge.py, (c) give up loudly after an hour of no
# progress instead of thrashing all night. Resume is by row index, so
# killing judge.py at any moment loses nothing and redoes nothing.
#
# Every landmark line is echoed AND appended to $STATUS: stdout lives in
# a per-task file that changes identity on every relaunch, while other
# scripts (cpt_after_dryrun.sh) need one stable place to watch.
set -u
PROJECT=$HOME/progetti/semantic-repair-270m
OUT=$PROJECT/data/tranche1_judged.jsonl
STATUS=/tmp/tranche_status.log
DEPS=(--with httpx --with numpy --with python-dotenv --with pydantic-settings --with psycopg --with pyyaml --with pyarrow)

cd "$PROJECT" || exit 1

say() { echo "$1"; echo "$(date '+%H:%M:%S') $1" >> $STATUS; }

# Freeze the tranche only once the raw store holds it: judging a file
# that is still growing would make "15000" mean whatever the clock said.
if [ ! -s data/tranche1_raw.jsonl ]; then
  until [ "$(wc -l < data/raw_night.jsonl)" -ge 15000 ]; do sleep 300; done
  head -15000 data/raw_night.jsonl > data/tranche1_raw.jsonl
  say "tranche 1 congelata: $(wc -l < data/tranche1_raw.jsonl) righe"
fi

start_judge_server() {
  # Free the port with escalation (SIGTERM, then SIGKILL: a 17 GB model
  # can take longer than any polite pause to unmap, and a fresh server
  # against a busy port dies instantly at bind time), then spawn once
  # and wait a bounded five minutes. Failure returns to the caller,
  # which retries the whole kill+spawn on its next cycle.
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
  nohup llama-server -m $HOME/progetti/models/gemma-4-31B-qat-gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
    --host 127.0.0.1 --port 8020 -c 8192 -ngl 99 --jinja \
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
  total=$(wc -l < data/tranche1_raw.jsonl)
  [ "$count" -ge "$total" ] && break

  # Progress is the only health signal that cannot lie: a wedged-but-
  # alive server, a stuck client and a dead process all look the same
  # here — the count stops moving. So the check lives OUTSIDE any
  # process test.
  if [ "$count" -le "$last" ] && [ "$last" -ge 0 ]; then
    stalls=$((stalls + 1))
  else
    stalls=0
  fi
  last=$count

  if [ "$stalls" -ge 12 ]; then
    say "TRANCHE INCOMPLETA: $count/$total dopo un'ora senza progresso; proseguo con quello che c'è"
    break
  fi

  # Two silent cycles (10 min) mean the world needs rebuilding, dead or
  # wedged alike; a judge.py that simply is not running gets started
  # against whatever healthy server exists.
  if [ "$stalls" -ge 2 ] || ! pgrep -f "[j]udge.py --in data/tranche1_raw" >/dev/null; then
    if [ "$stalls" -ge 2 ] || ! curl -s -m 10 http://127.0.0.1:8020/health 2>/dev/null | grep -q '"ok"'; then
      say "GUASTO GIUDICE: riavvio il 31B (giudicati finora: $count/$total)"
      pkill -f "[j]udge.py --in data/tranche1_raw" 2>/dev/null; sleep 3
      if ! start_judge_server; then
        say "il 31B non torna in salute; riprovo al prossimo giro"
        sleep 60
        continue
      fi
    fi
    if ! pgrep -f "[j]udge.py --in data/tranche1_raw" >/dev/null; then
      nohup uv run "${DEPS[@]}" python pipeline/judge.py \
        --in data/tranche1_raw.jsonl --out data/tranche1_judged.jsonl \
        >> /tmp/judge_tranche.log 2>&1 &
      stalls=0
    fi
  fi
  sleep 300
done

say "TRANCHE 1 GIUDICATA: $(wc -l < "$OUT") righe su $(wc -l < data/tranche1_raw.jsonl)"
uv run "${DEPS[@]}" python pipeline/curate.py --in data/tranche1_judged.jsonl --out data/dataset_t1.jsonl
uv run "${DEPS[@]}" python pipeline/render.py --in data/dataset_t1.jsonl --out train/data
if ! uv run "${DEPS[@]}" python pipeline/render_gate.py --data data/dataset_t1.jsonl; then
  say "RENDER GATE FALLITO sulla tranche 1: vedi le righe FAIL sopra"
fi
say "TRANCHE 1 PRONTA PER IL TRAINING: $(wc -l < data/dataset_t1.jsonl) esempi puliti"

# Dry run of the real trainer: ten iterations on the real rendering, so
# format, masking and the gemma3 architecture on mlx are proven tonight
# rather than discovered tomorrow. The judge is done by now, so memory
# is free. prepare_model.py is idempotent: it materialises the local
# model copy with the identity chat template the served format needs
# (the upstream repo has no template at all, and the standard gemma one
# would silently train a different surface than we serve).
lsof -nP -iTCP:8020 -sTCP:LISTEN -t | xargs kill 2>/dev/null
if ! uv run --with huggingface_hub --with transformers --with jinja2 python train/prepare_model.py >> /tmp/dryrun.log 2>&1; then
  say "DRY-RUN TRAINING FALLITO: prepare_model.py non riuscito, vedi /tmp/dryrun.log"
  exit 1
fi
sed -e 's/^iters: .*/iters: 10/' -e 's/^save_every: .*/save_every: 10/' \
    -e 's/^steps_per_eval: .*/steps_per_eval: 10/' \
    -e 's|^adapter_path: .*|adapter_path: "runs/dryrun"|' \
    train/config_gemma3_270m_base.yaml > /tmp/dryrun.yaml
if uv run --with mlx-lm python -m mlx_lm lora -c /tmp/dryrun.yaml > /tmp/dryrun.log 2>&1; then
  say "DRY-RUN TRAINING: OK ($(grep -cE 'Iter [0-9]+' /tmp/dryrun.log) iterazioni registrate)"
  grep -E "Trainable parameters" /tmp/dryrun.log | head -1
  grep -E "Iter (1|10)[^0-9]" /tmp/dryrun.log | head -2
else
  say "DRY-RUN TRAINING FALLITO: prime righe dell'errore:"
  tail -5 /tmp/dryrun.log
fi
