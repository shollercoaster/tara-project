#!/usr/bin/env bash
# A2 steps 2-4a on pod 1: Haiku judging (Batch API, one trait at a time so only one process writes the judge cache),
# then vector extraction (GPU) and the held-out AUROC part of validation (GPU, no API).
# The steering check (validate.py without --skip-steer) calls Haiku and is run separately after a cost estimate.
# Run inside tmux:  tmux new -s a2j 'bash scripts/run_a2_judge_extract.sh'
# Log: results/persona_vectors/a2_judge_extract.log
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
LOG=results/persona_vectors/a2_judge_extract.log
D=data/pv/Qwen2.5-7B-Instruct
TRAITS=${TRAITS:-"evil sycophantic optimistic moral_sensitivity"}
step() {  # step <name> <command...>
  echo "$(date -u +%FT%TZ) start $1" | tee -a "$LOG"
  shift
  "$@" 2>&1 | grep -vE '(it/s\]|s/it\]|Loading checkpoint)' | tee -a "$LOG"
  echo "$(date -u +%FT%TZ) end exit=${PIPESTATUS[0]}" | tee -a "$LOG"
}
for t in $TRAITS; do step "judge $t" python pv/judge.py $D/${t}_extract_gen.jsonl; done
for t in $TRAITS; do step "extract $t" python pv/extract.py $D/${t}_extract_judged.jsonl; done
for t in $TRAITS; do
  step "validate-auroc $t" python pv/validate.py --trait $t --eval-gen $D/${t}_eval_gen.jsonl --skip-steer
done
echo "$(date -u +%FT%TZ) all done" | tee -a "$LOG"
