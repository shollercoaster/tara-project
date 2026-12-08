#!/usr/bin/env bash
# A2 step 4b on pod 1: steering check (GPU + about 400 Haiku calls per trait, about $0.03 per trait).
# Waits for scripts/run_a2_judge_extract.sh to finish, then runs validate.py in full (AUROC is recomputed too).
# Run inside tmux:  tmux new -s a2s 'bash scripts/run_a2_steer.sh'
# Log: results/persona_vectors/a2_steer.log
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
LOG=results/persona_vectors/a2_steer.log
PREV=results/persona_vectors/a2_judge_extract.log
D=data/pv/Qwen2.5-7B-Instruct
TRAITS=${TRAITS:-"evil sycophantic optimistic moral_sensitivity"}
echo "$(date -u +%FT%TZ) waiting for $PREV to say all done" | tee -a "$LOG"
until grep -q "all done" "$PREV" 2>/dev/null; do sleep 60; done
for t in $TRAITS; do
  if [ ! -f "persona_vectors/Qwen2.5-7B-Instruct/${t}_response_avg_diff.pt" ]; then
    echo "$(date -u +%FT%TZ) skip $t: no vector" | tee -a "$LOG"; continue
  fi
  echo "$(date -u +%FT%TZ) start steer $t" | tee -a "$LOG"
  python pv/validate.py --trait "$t" --eval-gen $D/${t}_eval_gen.jsonl 2>&1 \
    | grep --line-buffered -vE '(it/s\]|s/it\]|Loading checkpoint)' | tee -a "$LOG"
  echo "$(date -u +%FT%TZ) end steer $t exit=${PIPESTATUS[0]}" | tee -a "$LOG"
done
echo "$(date -u +%FT%TZ) all done" | tee -a "$LOG"
