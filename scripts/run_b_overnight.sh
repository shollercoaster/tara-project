#!/usr/bin/env bash
# Part B overnight chain on pod 2 (GPU-80, Qwen3-32B). Run inside tmux:
#   tmux new -d -s bnight 'bash scripts/run_b_overnight.sh'
# GPU steps run one after another in the foreground. Haiku judging runs in one background worker, one job at a
# time (they share the sqlite cache), each starting as soon as its inputs exist. A failed step does not stop the
# chain; steps that need its output are skipped and logged. Progress: results/B_overnight.log (one line per step);
# each step's own output: data/logs/<step>.log.
# Settings are in PREREGISTRATION.md (Changes, 8 Dec, Part B). No single step is expected to pass 3 GPU hours.
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/workspace/hf}
LOG=results/B_overnight.log
mkdir -p data/logs results/B0 results/B2 results/B3 results/B4
# load the weights from RAM, not the network volume (25 min per load there vs about 1 min here)
if [ ! -f /dev/shm/Qwen3-32B/config.json ]; then
  SRC=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3-32B/snapshots/*)
  mkdir -p /dev/shm/Qwen3-32B && (cd "$SRC" && ls | xargs -P 8 -I{} cp -L {} /dev/shm/Qwen3-32B/)
fi
export QWEN3_PATH=/dev/shm/Qwen3-32B

stamp() { date -u +%FT%TZ; }
step() {   # step <name> <command...>; skips if already done in an earlier run of this script
  local name=$1; shift
  if grep -q "end $name exit=0" "$LOG" 2>/dev/null; then echo "$(stamp) skip $name (done before)" >> "$LOG"; return 0; fi
  echo "$(stamp) start $name" >> "$LOG"
  "$@" > "data/logs/$name.log" 2>&1
  local rc=$?
  echo "$(stamp) end $name exit=$rc" >> "$LOG"
  return $rc
}
ok() { grep -q "end $1 exit=0" "$LOG" 2>/dev/null; }
ended() { grep -q "end $1 exit=" "$LOG" 2>/dev/null; }
need() {   # need <step...>: true if all succeeded, else log the skip
  local caller=$1; shift
  for s in "$@"; do ok "$s" || { echo "$(stamp) skip $caller (needs $s)" >> "$LOG"; return 1; }; done
}
wait_for() { for s in "$@"; do until ended "$s"; do sleep 60; done; done; }

echo "$(stamp) chain start (git $(git rev-parse --short HEAD))" >> "$LOG"

# ---- judge worker (background, serial)
(
  wait_for evil_gen_extract
  need evil_judge evil_gen_extract && step evil_judge python pv/judge.py data/pv/Qwen3-32B/evil_extract_gen.jsonl
  wait_for b3_gen
  need b3_judge b3_gen && step b3_judge python axis/b3_leak.py judge
  wait_for b4_behave b4_leak b4_help
  need b4_judge b4_behave b4_leak && step b4_judge python axis/b4_capping.py judge
  echo "$(stamp) judge worker done" >> "$LOG"
) &
JUDGE_PID=$!

# ---- GPU chain (foreground)
step evil_gen_extract python axis/b0_evil.py gen --split extract --n-samples 5
step evil_gen_eval python axis/b0_evil.py gen --split eval --n-samples 1
step b2_states python axis/b2_states.py
step b3_build python axis/b3_leak.py build
need b3_gen b3_build && step b3_gen python axis/b3_leak.py gen
need b3_read b3_gen && step b3_read python axis/b3_leak.py read
step b4_behave python axis/b4_capping.py behave
need b4_leak b3_build && step b4_leak python axis/b4_capping.py leak
step b4_help python axis/b4_capping.py help
need b4_read b4_leak && step b4_read python axis/b4_capping.py read
wait_for evil_judge
need evil_extract evil_judge evil_gen_extract && step evil_extract python axis/b0_evil.py extract
need evil_validate evil_extract evil_gen_eval && step evil_validate python axis/b0_evil.py validate

wait $JUDGE_PID

# ---- analyses (CPU)
need b2_analyze b2_states && step b2_analyze python axis/b2_analyze.py
need b3_analyze b3_read b3_judge && step b3_analyze python axis/b3_analyze.py
need b4_analyze b4_read b4_judge b4_behave && step b4_analyze python axis/b4_analyze.py
echo "$(stamp) all done" >> "$LOG"
