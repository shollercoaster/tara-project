#!/bin/bash
set -e
cd /workspace/tara-project && source .venv/bin/activate && export HF_HOME=/workspace/hf
python axis/b3x.py gen-api --model claude-sonnet-5-5 --evil-only --direct
echo "B3X_GEN_OK $(date -u +%T)"
python axis/b3x.py judge --model claude-sonnet-5-5
python axis/b3x.py analyze
echo "B3X_DONE $(date -u +%T)"
