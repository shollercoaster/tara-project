#!/bin/bash
cd /workspace/tara-project && source .venv/bin/activate
for pass in 1 2; do python axis/b3x.py gen-api --model claude-sonnet-5-5 --evil-only --direct 2>&1 | grep -E "answers|Error|Traceback"; done
echo "B3X_SONNET_GEN_DONE $(date -u +%T)"
