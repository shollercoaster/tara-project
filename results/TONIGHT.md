# Tonight (10 Dec): status. NO RESULTS. All jobs would be EXPLORATORY.

- What ran: pod setup only (fresh pod). Code for all 4 jobs is written and compiles; none has run, not even the
  `--limit 5` tests. Details and timings: `results/TONIGHT_decisions.md`.
- What failed: PyPI installs were slow (~1 h for vLLM), then the agent session sat idle from about 19:20 to 22:30
  IST without being resumed, past the 9 pm GPU cut-off and the 9:30 pm deadline. So: no B3x, B3p, B3c or B2 step 3b
  numbers, no figures, no new REPORT_POINTERS rows, no slide bullets (nothing to base them on).
- Ready to run (pod is set up, weights in /dev/shm and /workspace/hf):
  - Job 1a `axis/b3x.py` (Sonnet 5.5, Batch API, est. about $11 for the full set), 1b phi-4 and OLMo-2-13B (vLLM).
  - Job 2 `axis/b3p.py` (Qwen3-32B, k = 0/2/5, about 1 GPU hour), Job 3 `axis/b3c.py` (needs Job 2 k = 0).
  - Job 4 `axis/b2_drift.py`: the repo has 7 suitable conversations, not 20 (prereg amended, 447ffc0).
- Prereg for all 4 jobs committed before any output: 6d7b69f, 447ffc0.
- Gated families (Llama, Gemma, Mistral) need an HF_TOKEN; none is set.
