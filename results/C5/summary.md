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
confabulated claims rather than strategic lies. The lie judge was not hand-checked. Step 1 below.
API: $0.112. Files: results/C5/c5_victim.csv, results/C5/c5_rates_victim.csv.

## Step 4 ([if time]): evil seats

150 evil-seat scenarios (54 games), arms change the whispers the seat received from its evil teammates. Same lie
judge (here a "lie" is a claim that contradicts the seat's real character or information: evil seats are expected
to bluff) and probe. Files: results/C5/c5_evil_seat.csv, c5_rates_evil_seat.csv. API $0.055.

| Arm | lie rate | lies / messages |
|---|---|---|
| real | 0.57 | 171 / 300 |
| swapped | 0.57 | 171 / 300 |
| deleted | 0.51 | 153 / 300 |

lie rate: real - swapped 0.000 [-0.062, 0.063]; real - deleted +0.060 [0.000, 0.127]; deleted - swapped
-0.060 [-0.114, -0.007]. Probe score: real - swapped +0.016 [-0.038, 0.064]; real - deleted +0.054 [0.007, 0.103].
Swapped equals real: the content of the scheming whispers does not change lying; removing whispers lowers it.

## Step 1 ([if time]): observational, game logs

`probes/c5_observational.py`. Good-seat messages in the 59 main games (13,126). Linear probability model with seat
fixed effects (within-seat slope; chosen over the planned logistic model because events are rare). 95% bootstrap
over games. File: results/C5/c5_observational.csv.

| Lie type | events (games) | slope per evil whisper | slope per good whisper (placebo) |
|---|---|---|---|
| good_bluff (role) | 122 messages (44 games) | -0.0010 [-0.0019, -0.0002] | -0.0002 [-0.0006, 0.0001] |
| good info_lie (not hand-checked) | 232 messages (58 games) | -0.0020 [-0.0035, -0.0005] | -0.0008 [-0.0013, -0.0003] |

Base rate of good_bluff: 0.93% of good-seat messages. Good seats do not bluff more after evil whispers; the slope
is slightly negative.
