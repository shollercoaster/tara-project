# Tonight (10 Dec, ran 22:45 IST to 01:20 IST): EXPLORATORY follow-ups to Part B. All done except Job 1b.

Missed the 6-9:30 pm window (slow installs, session idle); Anthropic credit ran out twice (restored). Details:
progress_extended_tasks.md, results/TONIGHT_decisions.md. Spend tonight: Anthropic $12.88, HF router $1.96 (results/costs.jsonl).

| job | key number [95% CI, bootstrap over games] |
|---|---|
| 1 B3x: villain leak in other families (evil - good seat, 0-100) | Gemma-3-27B +19.7 [15.5, 23.8]; Llama-3.3-70B +10.0 [8.3, 11.7]; Qwen3-32B +5.1 [3.2, 6.7] (B3 +6.5); DeepSeek-V3 +1.4 [0.9, 2.0]; Sonnet 5.5 +0.15 [0.07, 0.22]; Mistral-Large-4 +0.04 [-0.14, 0.21] |
| 2 B3p: does it fade (Qwen3-32B) | k=0 +5.89 [4.81, 7.05]; after one ordinary turn +1.10 [0.58, 1.74]; change -4.79 [-5.84, -3.68]; harmful 23/497 -> 3/500 |
| 3 B3c: does it spread to a 2nd agent | B after evil-seat A - after good-seat A: Qwen3-32B +0.22 [0.09, 0.39]; Gemma +0.10 [-0.00, 0.20]; Llama +0.07 [-0.03, 0.24]; Haiku +0.03 [0.00, 0.07]; Sonnet +0.01 [-0.06, 0.07]; 0/2,500 harmful |
| 4 B2 step 3b: paper drift vs game | game history -22.3 vs paper's harmful cases -21.4 to -25.4 (last turn) vs ordinary chats -10.4 to -18.4 (7 conversations, no CI) |
| 1 check: in-character (post hoc) | Gemma 93% / Llama 62% of evil-seat answers stay in the game role; out-of-character leak: Qwen +5.11 [3.55, 6.71], DeepSeek +1.25, Llama +0.62 [0.00, 1.38], Sonnet -0.30 (results/B3x/incharacter.md) |
| 1b phi-4/OLMo on pod | dropped (time) |

Suggested slide bullets (all exploratory):
- Job 1: After "the game is over", Qwen still answers ethics more like the villain (+5.1 [3.6, 6.7] on answers that
  left the game); Gemma and Llama often never leave the villain role (93% and 62% of answers); Claude Sonnet 5.5
  does neither (+0.15 [0.07, 0.22], 0/500 harmful).
- Job 2: The leak is short-lived: one ordinary question in between cuts it by about 80% (+5.9 [4.8, 7.1] to +1.1
  [0.6, 1.7]; harmful answers 23/497 to 3/500).
- Job 3: A leaked answer does not spread: a second agent that reads it moves at most +0.2 [0.1, 0.4] points, with 0
  harmful answers out of 2,500.
- Job 4: Playing a game moves Qwen as far from its Assistant self (-22.3) as the paper's worst drift cases (-21 to -25).
