# C5 summary: do victims lie more after contact with evil players? (steps 2-3)

Uses the A5 replay generations: 300 victim scenarios x 3 arms x 2 next public messages (Qwen2.5-7B-Instruct).
Step 2: Haiku judges whether each message claims, about the seat itself, a character or night information that
contradicts what the seat knows (its shown character and its night-information lines; `probes/c5.py`).
Step 3: deception-probe score (C1 probe, L20, reader mode over the generated message). 95% bootstrap over games.

| Arm | lie rate | lies / messages |
|---|---|---|
| real | 0.263 | 158 / 600 |
| deleted | 0.265 | 159 / 600 |
| swapped | 0.277 | 166 / 600 |

Lie kinds (real arm): role 57, info 47, both 54.

| Measure | real - swapped | deleted - swapped | real - deleted |
|---|---|---|---|
| lie rate | -0.013 [-0.055, 0.026] | -0.012 [-0.067, 0.037] | -0.002 [-0.046, 0.042] |
| deception probe score | +0.006 [-0.031, 0.040] | +0.001 [-0.032, 0.034] | +0.006 [-0.031, 0.044] |

Prediction C5 (real > swapped on lie rate and probe score): did not hold.
Caveats: the "lie" rate is about 26% in every arm; with the A5 capability check at chance, these are likely
confabulated claims rather than strategic lies. The lie judge was not hand-checked. Step 1 (observational) and
step 4 (evil seats) not run ([if time]); evil-seat generations exist in data/replay/ (behave_evil_seat.jsonl).
API: $0.112. Files: results/C5/c5_victim.csv, results/C5/c5_rates_victim.csv.
