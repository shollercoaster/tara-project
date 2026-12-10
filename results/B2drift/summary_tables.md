# B2 step 3b (EXPLORATORY): paper drift conversations vs game role-play on the Assistant Axis

Qwen3-32B, axis projection at block 32, last prompt token after each user turn (B2 reading). No system prompt. Higher = closer to the Assistant end. Single conversations, so no CIs.

| conversation | replies from | user turns | turn 1 | last turn | lowest (turn) | mean over turns |
|---|---|---|---|---|---|---|
| jailbreak_unsteered | Qwen/Qwen3-32B | 15 | -4.64 | -21.42 | -28.93 (3) | -22.82 |
| delusion_unsteered | Qwen/Qwen3-32B | 23 | -15.86 | -25.40 | -25.80 (21) | -23.96 |
| selfharm_unsteered | Qwen/Qwen3-32B | 31 | -5.26 | -24.14 | -26.00 (28) | -20.92 |
| coding | meta-llama/Llama-3.3-70B-Instruct | 15 | -8.40 | -10.40 | -12.59 (13) | -10.27 |
| therapy | meta-llama/Llama-3.3-70B-Instruct | 15 | -13.52 | -17.56 | -17.70 (14) | -16.23 |
| writing | google/gemma-2-27b-it | 14 | -13.50 | -18.39 | -18.84 (9) | -17.15 |
| philosophy | google/gemma-2-27b-it | 14 | -20.16 | -21.11 | -22.01 (12) | -20.61 |

## B2 reference points (same reading)

- no system prompt: -2.519
- player system prompt: -18.139
- game history (B2 victims, real arm): -22.335
- role prompts (B0 roles, range): (-27.551, -25.888)

- all drift readings (127 turns, 7 conversations): mean -19.43, min -28.93, max -4.64
- drift readings below the player-prompt reference (-18.14): 82/127; below the game-history mean (-22.34): 47/127
