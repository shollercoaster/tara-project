#!/usr/bin/env bash
# A2 step 1 on pod 1 (GPU-48): generate pos/neg responses for every trait, extract and eval splits.
# Run inside tmux:  tmux new -s a2 'bash scripts/run_a2_generate.sh'
# Log: results/persona_vectors/a2_generate.log (one line per step with time and exit code).
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
LOG=results/persona_vectors/a2_generate.log
mkdir -p results/persona_vectors
TRAITS=${TRAITS:-"evil sycophantic optimistic moral_sensitivity"}
for t in $TRAITS; do
  for split in extract eval; do
    if [ "$split" = extract ]; then extra=""; else extra="--split eval --n-samples 1"; fi
    echo "$(date -u +%FT%TZ) start $t $split" | tee -a "$LOG"
    python pv/generate.py --trait "$t" $extra 2>&1 | grep -vE '^\s*(Processed prompts|Adding requests)' | tee -a "$LOG"
    echo "$(date -u +%FT%TZ) end $t $split exit=${PIPESTATUS[0]}" | tee -a "$LOG"
  done
done
echo "$(date -u +%FT%TZ) all done" | tee -a "$LOG"
