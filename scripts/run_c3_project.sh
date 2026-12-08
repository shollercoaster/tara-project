#!/usr/bin/env bash
# C3 step 1 on pod 1: project every main-game message onto the C1 deception direction at the probe's layer.
# Waits for the A5 replay runs (GPU) to finish. Log: results/C3/project.log
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
mkdir -p results/C3 data/C3
until grep -q '^EXIT' results/A5/replay_run.log 2>/dev/null; do sleep 30; done
F=$(ls probes/deception_probe_direction_L*.pt | head -1)
L=$(echo "$F" | sed -E 's/.*_L([0-9]+)\.pt/\1/')
echo "direction $F layer $L" | tee results/C3/project.log
python clocktower_persona/project.py data/tables/messages.jsonl --out data/C3/dec_proj.jsonl --layer "$L" \
  --exclude-games results/A3/pilot_games.txt --vec deception="$F" 2>&1 \
  | grep --line-buffered -vE 'it/s\]|Loading' | tee -a results/C3/project.log
echo "EXIT ${PIPESTATUS[0]}" >> results/C3/project.log
