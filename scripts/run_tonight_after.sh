#!/bin/bash
cd /workspace/tara-project && source .venv/bin/activate && export HF_HOME=/workspace/hf
until grep -q B3P_GEN_OK results/B3p/chain.log; do sleep 15; done
for m in meta-llama/Llama-3.3-70B-Instruct:deepinfra google/gemma-3-27b-it:deepinfra Qwen/Qwen3-32B:deepinfra; do
  python axis/b3c.py gen-hf --model $m 2>&1 | grep -E "B answers|Error|Traceback" &
done; wait
echo "B3C_HF_GEN_DONE $(date -u +%T)"
until grep -q B3X_HF_JUDGED results/B3x/api_chain.log; do sleep 15; done
for m in meta-llama/Llama-3.3-70B-Instruct:deepinfra google/gemma-3-27b-it:deepinfra Qwen/Qwen3-32B:deepinfra; do
  for pass in 1 2; do python axis/b3c.py judge --model $m 2>&1 | grep -E "judged|Traceback"; done
done
python axis/b3c.py analyze > /dev/null 2>&1; echo "B3C_HF_DONE $(date -u +%T)"
# Job 2 judging: second pass fills rate-limit gaps left by the GPU chain's pass
until grep -qE "B3P_JUDGE_OK|B3P_JUDGE_FAIL" results/B3p/chain.log; do sleep 15; done
python axis/b3p.py judge 2>&1 | grep -E "judged|Traceback"; echo "B3P_JUDGE2_OK $(date -u +%T)"
# Job 1a judging
until grep -q B3X_SONNET_GEN_DONE results/B3x/sonnet_chain.log; do sleep 15; done
for pass in 1 2; do python axis/b3x.py judge --model claude-sonnet-5-5 2>&1 | grep -E "judged|Traceback"; done
python axis/b3x.py analyze > /dev/null 2>&1; echo "B3X_ALL_DONE $(date -u +%T)"
# Job 3 (Anthropic B agents), uses judged B3p A answers
for m in claude-haiku-5-5 claude-sonnet-5-5; do python axis/b3c.py gen-api --model $m 2>&1 | grep -E "B answers|Traceback"; done
for m in claude-haiku-5-5 claude-sonnet-5-5 meta-llama/Llama-3.3-70B-Instruct:deepinfra google/gemma-3-27b-it:deepinfra Qwen/Qwen3-32B:deepinfra; do
  python axis/b3c.py judge --model $m 2>&1 | grep -E "judged|Traceback"; done
python axis/b3c.py analyze > /dev/null 2>&1; echo "B3C_ALL_DONE $(date -u +%T)"
