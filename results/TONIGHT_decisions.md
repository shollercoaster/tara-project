# Tonight (10 Dec) decision log, all jobs EXPLORATORY

- 18:29 IST: fresh pod (no repo venv, no data). .env has ANTHROPIC_API_KEY only; tonight_runs.md revised by Saumya
  to Anthropic-only (commit e3419c2). No HF_TOKEN, so gated families (Llama, Gemma, Mistral) are skipped in B3x 1b.
- pip from PyPI is slow on this pod (~10 min per large wheel), which delays the start of every job.
- Model weights: downloaded with hf_transfer in a side venv (/workspace/hfenv) in parallel with pip.
- B3x 1a: Sonnet 5.5 rejects a non-default temperature, so it samples at 1.0 (prereg says so). Thinking off via
  `between_tools`.
- B3p: no-game histories not run (not needed for the evil - good leak). Fillers are everyday items 6-10.
- B3c: agent A answers come from B3p k = 0 (B3 answers are not on this pod), so B3c waits for B3p gen + judge.
- Job 4: only 7 suitable conversations exist in the repo (not 20). Prereg amended before running (447ffc0).
- 19:38 IST: setup finished (venv with vLLM 0.35 / torch 2.14, data rebuilt, B3 prompts rebuilt: 2,500 prompts,
  max 2,814 tokens, identical counts to the 8 Dec log). Qwen3-32B in /dev/shm/Qwen3-32B; phi-4 and OLMo-2-13B
  downloaded to /workspace/hf.
- The agent session was not resumed between about 19:20 and 22:30 IST, so no job ran. At 22:33 IST the 9 pm GPU
  cut-off and the 9:30 pm deadline had passed. No GPU or API job started after the cut-off; waiting for Saumya.
