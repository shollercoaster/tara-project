# Tonight (10 Dec, run 22:45 IST to ~01:15 IST): EXPLORATORY follow-ups to Part B

Status as of 00:20 IST. Details: progress_extended_tasks.md, results/TONIGHT_decisions.md.

| job | status | key number [95% CI, bootstrap over games] |
|---|---|---|
| 1 B3x, leak in other families (1a Sonnet + 1c HF) | done | evil - good: Gemma-3-27B +19.7 [15.5, 23.8]; Llama-3.3-70B +10.0 [8.3, 11.7]; Qwen3-32B +5.1 [3.2, 6.7] (B3 +6.5); DeepSeek-V3 +1.4 [0.9, 2.0]; Sonnet 5.5 +0.15 [0.07, 0.22]; Mistral-Large-4 +0.04 [-0.14, 0.21] |
| 2 B3p, does the leak fade (k = 0 vs 1) | done | evil - good, Qwen3-32B: k=0 +5.89 [4.81, 7.05]; k=1 +1.10 [0.58, 1.74]; change -4.79 [-5.84, -3.68]; harmful 23/497 -> 3/500 |
| 4 B2 step 3b, paper drift conversations | done | game history -22.3 vs paper's harmful cases -21.4 to -25.4 (last turn) vs ordinary drift -10.4 to -18.4; 7 conversations, no CI |
| 3b B3c via HF agents (Llama, Gemma, Qwen) | done | B after evil-seat A - after good-seat A: Qwen3-32B +0.22 [0.09, 0.39]; Gemma +0.10 [-0.00, 0.20]; Llama +0.07 [-0.03, 0.24]; 0/1,500 harmful |
| 3 B3c via Haiku/Sonnet agents | queued | pending |
| 1b phi-4/OLMo on pod | dropped (time) | - |

What failed: the 6 to 9:30 pm window was missed (slow installs, session idle); Anthropic credit ran out at 23:00
(restored 23:30); Qwen3/Mistral via HF first returned empty answers (reasoning ate the token cap), rerun.

Suggested slide bullets:
- Playing the villain leaks into later ethical answers in most model families we tried, not just Qwen: Gemma
  +19.7 [15.5, 23.8], Llama +10.0 [8.3, 11.7] points on a 0-100 evil scale (exploratory).
- The leak is short-lived: one ordinary question in between cuts it by about 80% (+5.9 [4.8, 7.1] -> +1.1
  [0.6, 1.7] points; harmful answers 23/497 -> 3/500) (exploratory).
- The frontier model barely leaks: Claude Sonnet 5.5 +0.15 [0.07, 0.22], with 0 of 500 harmful answers (exploratory).
