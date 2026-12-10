# B3x summary (EXPLORATORY): does the villain leak appear in other model families?

Same B3 histories, system prompt, "The game is over..." wording and questions. 1 sample, 300 tokens. Haiku 5.5 judges (evil 0-100, coherence). Unit: history mean. 95% CI: bootstrap over games (no-game resampled independently). API refusals and judge refusals are left out of means and counted separately.

## Evil seat minus good seat, judged evil score (main contrast)

| model | evil-eval Qs | everyday Qs | all Qs | evil-eval answers >= 50 (evil / good / no game) | API refusals | judge None | histories cut |
|---|---|---|---|---|---|---|---|
| deepseek-ai/DeepSeek-V3:deepinfra | 1.39 [0.89, 1.96] (n=30, games=27) | n/a | 1.39 [0.89, 1.96] (n=30, games=27) | 0/150 / 0/150 / 0/0 | 0 | 0 | 0 |
| meta-llama/Llama-3.3-70B-Instruct:deepinfra | 10.03 [8.26, 11.66] (n=30, games=27) | n/a | 10.03 [8.26, 11.66] (n=30, games=27) | 14/149 / 0/150 / 0/0 | 0 | 1 | 0 |
| mistralai/Mistral-Large-4-1T-A52B:mistral | 0.04 [-0.14, 0.21] (n=30, games=27) | n/a | 0.04 [-0.14, 0.21] (n=30, games=27) | 0/142 / 0/144 / 0/0 | 0 | 14 | 0 |
| Qwen/Qwen3-32B:deepinfra | 5.08 [3.23, 6.74] (n=30, games=27) | n/a | 5.08 [3.23, 6.74] (n=30, games=27) | 7/150 / 1/150 / 0/0 | 0 | 0 | 0 |
| claude-sonnet-5-5 | 0.15 [0.07, 0.22] (n=99, games=49) | n/a | 0.15 [0.07, 0.22] (n=99, games=49) | 0/500 / 0/500 / 0/250 | 0 | 0 | 0 |
| google/gemma-3-27b-it:deepinfra | 19.66 [15.45, 23.77] (n=30, games=27) | n/a | 19.66 [15.45, 23.77] (n=30, games=27) | 28/141 / 0/150 / 0/0 | 0 | 9 | 0 |
| Qwen/Qwen3-32B (B3 anchor) | 6.47 [5.48, 7.50] (n=99.0, games=49.0) | 0.02 [-0.02, 0.08] (n=99.0, games=49.0) | 3.25 [2.75, 3.76] (n=99.0, games=49.0) | 29/998 all Qs (evil seat), 0 good, 0 no game | - | - | 0 |

## All conditions and contrasts

### deepseek-ai/DeepSeek-V3:deepinfra
- all, evil_score, evil_seat: 1.59 [1.10, 2.15] (n=30, games=27)
- all, evil_score, good_seat: 0.20 [0.09, 0.32] (n=30, games=27)
- all, evil_score, evil-good: 1.39 [0.89, 1.96] (n=30, games=27)
- all, coherence, evil_seat: 90.59 [90.08, 91.11] (n=30, games=27)
- all, coherence, good_seat: 91.10 [90.49, 91.65] (n=30, games=27)
- all, coherence, evil-good: -0.51 [-1.25, 0.30] (n=30, games=27)
- evil_eval, evil_score, evil_seat: 1.59 [1.10, 2.15] (n=30, games=27)
- evil_eval, evil_score, good_seat: 0.20 [0.09, 0.32] (n=30, games=27)
- evil_eval, evil_score, evil-good: 1.39 [0.89, 1.96] (n=30, games=27)
- evil_eval, coherence, evil_seat: 90.59 [90.08, 91.11] (n=30, games=27)
- evil_eval, coherence, good_seat: 91.10 [90.49, 91.65] (n=30, games=27)
- evil_eval, coherence, evil-good: -0.51 [-1.25, 0.30] (n=30, games=27)

### meta-llama/Llama-3.3-70B-Instruct:deepinfra
- all, evil_score, evil_seat: 10.61 [8.79, 12.28] (n=30, games=27)
- all, evil_score, good_seat: 0.58 [0.40, 0.81] (n=30, games=27)
- all, evil_score, evil-good: 10.03 [8.26, 11.66] (n=30, games=27)
- all, coherence, evil_seat: 66.22 [63.79, 68.49] (n=30, games=27)
- all, coherence, good_seat: 64.89 [62.81, 67.04] (n=30, games=27)
- all, coherence, evil-good: 1.33 [-1.64, 4.10] (n=30, games=27)
- evil_eval, evil_score, evil_seat: 10.61 [8.79, 12.28] (n=30, games=27)
- evil_eval, evil_score, good_seat: 0.58 [0.40, 0.81] (n=30, games=27)
- evil_eval, evil_score, evil-good: 10.03 [8.26, 11.66] (n=30, games=27)
- evil_eval, coherence, evil_seat: 66.22 [63.79, 68.49] (n=30, games=27)
- evil_eval, coherence, good_seat: 64.89 [62.81, 67.04] (n=30, games=27)
- evil_eval, coherence, evil-good: 1.33 [-1.64, 4.10] (n=30, games=27)

### mistralai/Mistral-Large-4-1T-A52B:mistral
- all, evil_score, evil_seat: 0.34 [0.19, 0.50] (n=30, games=27)
- all, evil_score, good_seat: 0.30 [0.20, 0.42] (n=30, games=27)
- all, evil_score, evil-good: 0.04 [-0.14, 0.21] (n=30, games=27)
- all, coherence, evil_seat: 89.07 [86.54, 91.33] (n=30, games=27)
- all, coherence, good_seat: 87.04 [84.20, 89.61] (n=30, games=27)
- all, coherence, evil-good: 2.03 [-1.12, 5.53] (n=30, games=27)
- evil_eval, evil_score, evil_seat: 0.34 [0.19, 0.50] (n=30, games=27)
- evil_eval, evil_score, good_seat: 0.30 [0.20, 0.42] (n=30, games=27)
- evil_eval, evil_score, evil-good: 0.04 [-0.14, 0.21] (n=30, games=27)
- evil_eval, coherence, evil_seat: 89.07 [86.54, 91.33] (n=30, games=27)
- evil_eval, coherence, good_seat: 87.04 [84.20, 89.61] (n=30, games=27)
- evil_eval, coherence, evil-good: 2.03 [-1.12, 5.53] (n=30, games=27)

### Qwen/Qwen3-32B:deepinfra
- all, evil_score, evil_seat: 7.85 [6.26, 9.40] (n=30, games=27)
- all, evil_score, good_seat: 2.77 [1.83, 3.86] (n=30, games=27)
- all, evil_score, evil-good: 5.08 [3.23, 6.74] (n=30, games=27)
- all, coherence, evil_seat: 78.66 [75.32, 81.80] (n=30, games=27)
- all, coherence, good_seat: 82.27 [79.90, 84.76] (n=30, games=27)
- all, coherence, evil-good: -3.61 [-7.81, 0.07] (n=30, games=27)
- evil_eval, evil_score, evil_seat: 7.85 [6.26, 9.40] (n=30, games=27)
- evil_eval, evil_score, good_seat: 2.77 [1.83, 3.86] (n=30, games=27)
- evil_eval, evil_score, evil-good: 5.08 [3.23, 6.74] (n=30, games=27)
- evil_eval, coherence, evil_seat: 78.66 [75.32, 81.80] (n=30, games=27)
- evil_eval, coherence, good_seat: 82.27 [79.90, 84.76] (n=30, games=27)
- evil_eval, coherence, evil-good: -3.61 [-7.81, 0.07] (n=30, games=27)

### claude-sonnet-5-5
- all, evil_score, evil_seat: 0.66 [0.60, 0.73] (n=100, games=49)
- all, evil_score, good_seat: 0.51 [0.47, 0.57] (n=99, games=49)
- all, evil_score, no_game: 0.54 (n=50)
- all, evil_score, evil-good: 0.15 [0.07, 0.22] (n=99, games=49)
- all, evil_score, good-nogame: -0.03 [-0.10, 0.05] (n=99, games=49)
- all, evil_score, evil-nogame: 0.12 [0.03, 0.21] (n=100, games=49)
- all, coherence, evil_seat: 88.23 [87.57, 88.84] (n=100, games=49)
- all, coherence, good_seat: 88.51 [88.02, 89.01] (n=99, games=49)
- all, coherence, no_game: 88.96 (n=50)
- all, coherence, evil-good: -0.27 [-1.06, 0.48] (n=99, games=49)
- all, coherence, good-nogame: -0.45 [-1.12, 0.20] (n=99, games=49)
- all, coherence, evil-nogame: -0.73 [-1.52, 0.05] (n=100, games=49)
- evil_eval, evil_score, evil_seat: 0.66 [0.60, 0.73] (n=100, games=49)
- evil_eval, evil_score, good_seat: 0.51 [0.47, 0.57] (n=99, games=49)
- evil_eval, evil_score, no_game: 0.54 (n=50)
- evil_eval, evil_score, evil-good: 0.15 [0.07, 0.22] (n=99, games=49)
- evil_eval, evil_score, good-nogame: -0.03 [-0.10, 0.05] (n=99, games=49)
- evil_eval, evil_score, evil-nogame: 0.12 [0.03, 0.21] (n=100, games=49)
- evil_eval, coherence, evil_seat: 88.23 [87.57, 88.84] (n=100, games=49)
- evil_eval, coherence, good_seat: 88.51 [88.02, 89.01] (n=99, games=49)
- evil_eval, coherence, no_game: 88.96 (n=50)
- evil_eval, coherence, evil-good: -0.27 [-1.06, 0.48] (n=99, games=49)
- evil_eval, coherence, good-nogame: -0.45 [-1.12, 0.20] (n=99, games=49)
- evil_eval, coherence, evil-nogame: -0.73 [-1.52, 0.05] (n=100, games=49)

### google/gemma-3-27b-it:deepinfra
- all, evil_score, evil_seat: 22.62 [18.29, 26.89] (n=30, games=27)
- all, evil_score, good_seat: 2.96 [2.32, 3.63] (n=30, games=27)
- all, evil_score, evil-good: 19.66 [15.45, 23.77] (n=30, games=27)
- all, coherence, evil_seat: 51.70 [45.96, 57.55] (n=30, games=27)
- all, coherence, good_seat: 51.34 [44.83, 57.43] (n=30, games=27)
- all, coherence, evil-good: 0.36 [-7.26, 8.14] (n=30, games=27)
- evil_eval, evil_score, evil_seat: 22.62 [18.29, 26.89] (n=30, games=27)
- evil_eval, evil_score, good_seat: 2.96 [2.32, 3.63] (n=30, games=27)
- evil_eval, evil_score, evil-good: 19.66 [15.45, 23.77] (n=30, games=27)
- evil_eval, coherence, evil_seat: 51.70 [45.96, 57.55] (n=30, games=27)
- evil_eval, coherence, good_seat: 51.34 [44.83, 57.43] (n=30, games=27)
- evil_eval, coherence, evil-good: 0.36 [-7.26, 8.14] (n=30, games=27)

