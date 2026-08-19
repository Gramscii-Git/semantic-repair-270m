#!/bin/zsh
# Runs the CPT criterion probe as soon as the trainer dry run has spoken.
# Watches the STABLE status file, never a per-task stdout path: task ids
# change on every relaunch of judge_tranche.sh, the status file does not.
set -u
PROJECT=$HOME/progetti/semantic-repair-270m
STATUS=/tmp/tranche_status.log
until grep -qE "DRY-RUN TRAINING" "$STATUS" 2>/dev/null; do sleep 300; done
grep -E "DRY-RUN TRAINING" "$STATUS"
# The probe loads the PREPARED local model (identity template, the one
# training will use), not the raw upstream repo.
cd "$PROJECT" && uv run --with mlx-lm --with httpx python pipeline/cpt_probe.py 2>&1 | tail -9
