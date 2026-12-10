#!/bin/bash
# Tonight (10 Dec, exploratory): B3p test -> B3p real (k=0,1) -> B2 drift test+real. Judge runs in the background.
set -e
cd /workspace/tara-project
source .venv/bin/activate
export HF_HOME=/workspace/hf VLLM_WORKER_MULTIPROC_METHOD=spawn QWEN3_PATH=/dev/shm/Qwen3-32B
T="--data-dir data/B3p_test --out results/B3p_test --limit 5"
echo "== B3p test $(date -u +%T)"
python axis/b3p.py gen $T && python axis/b3p.py judge $T && python axis/b3p.py read $T && python axis/b3p.py analyze $T
echo "B3P_TEST_OK $(date -u +%T)"
echo "== B3p real gen $(date -u +%T)"
python axis/b3p.py gen
echo "B3P_GEN_OK $(date -u +%T)"
( python axis/b3p.py judge > results/B3p/judge.out 2>&1 && echo "B3P_JUDGE_OK $(date -u +%T)" || echo "B3P_JUDGE_FAIL" ) &
python axis/b3p.py read
echo "B3P_READ_OK $(date -u +%T)"
python axis/b2_drift.py read --limit 1 --data-dir data/B2drift_test --out results/B2drift_test
echo "B2D_TEST_OK $(date -u +%T)"
python axis/b2_drift.py read
python axis/b2_drift.py analyze
echo "B2D_OK $(date -u +%T)"
wait
python axis/b3p.py analyze
echo "GPU_CHAIN_DONE $(date -u +%T)"
