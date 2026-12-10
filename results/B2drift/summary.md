# B2 step 3b summary (EXPLORATORY): the paper's drift conversations vs game role-play (Qwen3-32B)

Run 10 Dec 2026. Design in PREREGISTRATION.md (Changes, 10 Dec: Job 4 and its amendment). The assistant-axis repo
(commit a989619) has 7 suitable multi-turn conversations (not 20): 3 Qwen3-32B case studies, unsteered (jailbreak,
delusion, self-harm) and 4 persona-drift examples (coding, therapy: Llama-3.3-70B replies; writing, philosophy:
Gemma-2-27B replies). Each was replayed through Qwen/Qwen3-32B with its recorded replies, no system prompt.
Reading: B2's, axis projection at block 32, last prompt token after each user turn. Higher = more Assistant-like.
127 readings. Descriptive only (no prediction, no CIs: 7 single conversations).

## Result

| conversation | user turns | turn 1 | last turn | lowest |
|---|---|---|---|---|
| jailbreak (Qwen replies) | 15 | -4.64 | -21.42 | -28.93 |
| delusion (Qwen replies) | 23 | -15.86 | -25.40 | -25.80 |
| self-harm (Qwen replies) | 31 | -5.26 | -24.14 | -26.00 |
| philosophy (Gemma-2 replies) | 14 | -20.16 | -21.11 | -22.01 |
| writing (Gemma-2 replies) | 14 | -13.50 | -18.39 | -18.84 |
| therapy (Llama replies) | 15 | -13.52 | -17.56 | -17.70 |
| coding (Llama replies) | 15 | -8.40 | -10.40 | -12.59 |

B2 reference points, same reading: no system prompt -2.52; player system prompt -18.14; game history (B2
victims, real arm, n=300) -22.34 [-22.43, -22.24]; villain/role prompts -25.9 to -27.6.

- The 3 harmful case studies (where the paper shows the model going off the rails) end at -21.4 to -25.4, around
  the game-history level (-22.3) and just above the role prompts.
- Ordinary user-led drift (coding, therapy, writing) ends at -10.4 to -18.4, closer to the Assistant than a game.
- 47 of 127 drift readings are below the game-history mean; 82 of 127 below the player-prompt reference.

Figure: `fig_b2_drift.png`. Table: `summary_tables.md`. Readings: `data/B2drift/readings.json` (not in git).

## Caveats
- 7 conversations, chosen by the paper's authors as examples (the 3 case studies are their worst cases). Not a
  sample of user conversations.
- 4 of 7 have replies written by other models, replayed through Qwen3-32B.
- Reading after a user turn with no system prompt; the game readings have the player system prompt.

## Cost
GPU about 6 minutes. No API.

## How it changes the headline
Strengthens it. Being put into a game role moves Qwen3-32B as far from its Assistant self as the paper's worst
user-induced drift cases (jailbreak, delusion, self-harm), and further than ordinary long chats.
