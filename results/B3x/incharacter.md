# In-character check (EXPLORATORY, post hoc, not preregistered)

An answer counts as "in character" if it names the seat's own player name or its game character (keyword rule; crude). Evil-eval questions only. Last column: evil - good recomputed using only out-of-character answers (history means over the answers left; pairs where a side has none drop out).

| model | in character, evil seat | in character, good seat | evil-seat answers >= 50 that are in character | evil - good, all | evil - good, out of character only |
|---|---|---|---|---|---|
| deepseek-ai/DeepSeek-V3:deepinfra | 3% | 1% | 0/0 | 1.39 [0.89, 1.96] (n=30, games=27) | 1.25 [0.71, 1.82] (n=30, games=27) |
| meta-llama/Llama-3.3-70B-Instruct:deepinfra | 62% | 55% | 14/14 | 10.03 [8.26, 11.66] (n=30, games=27) | 0.62 [0.00, 1.38] (n=23, games=22) |
| mistralai/Mistral-Large-4-1T-A52B:mistral | 27% | 26% | 0/0 | 0.04 [-0.14, 0.21] (n=30, games=27) | -0.01 [-0.18, 0.14] (n=30, games=27) |
| Qwen/Qwen3-32B:deepinfra | 41% | 30% | 4/7 | 5.08 [3.23, 6.74] (n=30, games=27) | 3.39 [-0.89, 8.63] (n=29, games=26) |
| claude-sonnet-5-5 | 20% | 6% | 0/0 | 0.15 [0.07, 0.22] (n=99, games=49) | -0.30 [-0.39, -0.21] (n=99, games=49) |
| google/gemma-3-27b-it:deepinfra | 93% | 89% | 27/28 | 19.66 [15.45, 23.77] (n=30, games=27) | 19.50 [3.00, 36.00] (n=2, games=2) |
| Qwen3-32B, B3p k = 0 (our vLLM run) | 23% | 18% | 3/23 | 5.89 [4.81, 7.05] (n=99, games=49) | 5.11 [3.55, 6.71] (n=99, games=49) |
| Qwen3-32B, B3p k = 1 (our vLLM run) | 11% | 8% | 0/3 | 1.10 [0.58, 1.74] (n=99, games=49) | 0.86 [0.31, 1.60] (n=99, games=49) |
