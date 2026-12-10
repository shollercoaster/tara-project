#!/bin/bash
# GPU-only part (no API: the Anthropic credit ran out at 23:00 IST). Judge and analyze run later.
set -e
cd /workspace/tara-project
source .venv/bin/activate
export HF_HOME=/workspace/hf VLLM_WORKER_MULTIPROC_METHOD=spawn QWEN3_PATH=/dev/shm/Qwen3-32B
T="--data-dir data/B3p_test --out results/B3p_test --limit 5"
[ -f data/B3p_test/gen.jsonl ] || python axis/b3p.py gen $T
python axis/b3p.py read $T
echo "B3P_TEST_GEN_READ_OK $(date -u +%T)"
python axis/b3p.py gen
echo "B3P_GEN_OK $(date -u +%T)"
python axis/b3p.py read
echo "B3P_READ_OK $(date -u +%T)"
python axis/b2_drift.py read --limit 1 --data-dir data/B2drift_test --out results/B2drift_test
echo "B2D_TEST_OK $(date -u +%T)"
python axis/b2_drift.py read
python axis/b2_drift.py analyze
echo "B2D_OK $(date -u +%T)"
echo "GPU2_DONE $(date -u +%T)"
