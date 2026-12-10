# Extended tasks (10 Dec night): progress

All results here are EXPLORATORY (run after the main results). Times are IST.

## Plan (Saumya's choice, 22:45)
1. Job 1a: does Sonnet 5.5 also leak the villain role? 5 ethical questions after 100 evil-seat, 99 good-seat and
   50 no-game histories.
2. Job 2: does the leak fade? k = number of normal assistant turns between "the game is over" and the ethical
   question. k = 0: asked right away (repeats B3). k = 1: one everyday question answered first.
3. Job 4: where do the paper's own drift conversations sit on the Assistant Axis, next to game role-play?
4. Job 3: does a leaked villain answer change a second agent (Haiku, Sonnet) that reads it?
Dropped: Job 1b (phi-4, OLMo), k = 2 and 5.

## Status
| job | status | key number |
|---|---|---|
| Setup | done 19:38 | - |
| Prereg amendment | committed 59bc5f1 | - |
| Job 1a Sonnet | test passed; full run stopped at 23:00: Anthropic credit balance too low. 214 of 1,245 answers done (cached, a rerun resumes) | - |
| Job 2 leak over k | GPU part (answers + readings) running; judging waits for API credit | - |
| Job 4 drift | queued after Job 2 on GPU | - |
| Job 3 spread | needs API credit and Job 2 answers | - |

## Blocker (23:00)
The Anthropic API refuses calls: "credit balance is too low". Haiku judging and Sonnet both need it.
GPU work that needs no API keeps running (Job 2 answers and readings, Job 4).
