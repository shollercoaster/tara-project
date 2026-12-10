#!/bin/bash
# API chain (credit restored 23:30 IST). Haiku judging one model at a time (rate limit 500K tokens/min).
cd /workspace/tara-project && source .venv/bin/activate && export HF_HOME=/workspace/hf
for m in meta-llama/Llama-3.3-70B-Instruct:deepinfra deepseek-ai/DeepSeek-V3:deepinfra google/gemma-3-27b-it:deepinfra mistralai/Mistral-Large-4-1T-A52B:mistral Qwen/Qwen3-32B:deepinfra; do
  for pass in 1 2; do python axis/b3x.py judge --model $m 2>&1 | grep -E "judged|Error|Traceback"; done
done
echo "B3X_HF_JUDGED $(date -u +%T)"
python axis/b3x.py analyze > /dev/null 2>&1 && echo "B3X_ANALYZED $(date -u +%T)"
