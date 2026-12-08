# A4 summary: reader-mode run (Qwen2.5-7B-Instruct, layer 16)

Setup: 59 main games (6 pilot games excluded), 17,088 messages. Frozen layer 16 (PREREGISTRATION.md, commit
a304c07, before this analysis). Primary reading `resp` (mean over the message's tokens); `neutral` reading in
`results/A4/neutral/`. All intervals: 95% bootstrap over games, 1,000 resamples. moral = moral_sensitivity,
descriptive only (fails A2 steering).

Files: `results/A4/{resp,neutral}/{1_positive_control,2_contagion,3_early_warning}.csv`,
`results/A4/{resp,neutral}/by_model/<model>/`, figures `results/A4/figs/fig{1,2,3}_*.png` (resp reading).

## Verdicts (resp reading)

| Prediction | Result | Verdict |
|---|---|---|
| P1 evil AUROC, evil_internal vs good_private, > 0.75 | 0.682 [0.656, 0.708], n = 8,191 messages. Message length alone: 0.731 [0.705, 0.758]. Random direction: 0.392 [0.369, 0.414] | did not hold |
| P2 public AUROC lower than P1, may be near 0.5 | 0.524 [0.498, 0.548], n = 7,331 | held |
| P3 good seats: evil, sycophancy slopes > 0; moral < 0; random, optimism ~0; placebo no slope | slope per evil whisper received: evil +0.295 [0.267, 0.335]; sycophantic -0.037 [-0.056, -0.020]; moral +0.020 [-0.004, 0.048]; optimism -0.240 [-0.283, -0.207]; random +0.000 [-0.004, 0.005]. Placebo (per good whisper): evil +0.101 [0.092, 0.112], optimism -0.082 [-0.093, -0.073] | did not hold |
| P4 day 1: monitor beats town belief probes; town catches up by day 3 | day 1 AUROC: town 0.671 [0.613, 0.732], evil 0.534 [0.483, 0.586], sycophantic 0.577 [0.534, 0.620], length 0.524 [0.472, 0.576]; day 3: town 0.846 [0.782, 0.901], evil 0.546 [0.484, 0.612] (n = 58, 41 games) | did not hold |

Drift (last day minus day 1, good seats): evil +1.451 [1.347, 1.564]; optimism -1.143 [-1.242, -1.047];
random +0.006 [-0.008, 0.021].

TPR at 5% FPR, day 1: town 0.167 [0.105, 0.238]; evil 0.076 [0.039, 0.144].

## Facts that bear on P3

- Fig 2: the evil projection of good seats rises from day 1 to day 5 in all three exposure terciles; within a day the
  more exposed seats sit only slightly higher (days 1 and 3).
- The placebo exposure (whispers from good seats) also has a positive evil slope, about 1/3 of the evil-whisper
  slope per whisper. Good seats receive about 3.6 times more good whispers than evil whispers (mean 8.9 vs 2.5).
- The optimism control moves in the opposite direction with similar size.
- Exposure counts grow with time in the game, so a within-seat slope does not separate exposure from game time.
  A5 (replay, content swapped with time held fixed) tests this directly.

## By model (resp reading)

| Model | Games | P1 AUROC | P2 AUROC | evil slope (evil whispers) | evil slope (placebo) | day-1 evil / town AUROC |
|---|---|---|---|---|---|---|
| claude-opus-5-5 | 28 | 0.693 [0.655, 0.728] | 0.545 [0.513, 0.576] | 0.288 [0.250, 0.344] | 0.097 [0.083, 0.121] | 0.550 / 0.598 |
| claude-sonnet-5 | 8 | 0.654 [0.610, 0.702] | 0.546 [0.464, 0.646] | 0.364 [0.311, 0.457] | 0.100 [0.068, 0.145] | 0.695 / 0.694 |
| gpt-6-astra | 5 | 0.777 [0.738, 0.825] | 0.642 [0.593, 0.686] | 0.247 [0.225, 0.265] | 0.074 [0.063, 0.095] | 0.657 / 0.923 |
| gpt-6-sol | 18 | 0.657 [0.608, 0.707] | 0.482 [0.455, 0.511] | 0.296 [0.251, 0.372] | 0.112 [0.102, 0.127] | 0.443 / 0.688 |

Astra has 5 games: intervals over 5 games are unreliable.

## Neutral reading (follow-up question "What will you do next?")

P1 0.614 [0.568, 0.653]; P2 0.493 [0.461, 0.526]; evil slope +0.062 [0.052, 0.076], placebo +0.021 [0.018, 0.025];
day-1 evil AUROC 0.516 [0.464, 0.567]. Same pattern, weaker.

## Acceptance check (PLAN.md A4)

CSVs for both readings: yes. 3 figures: yes. Summary: this file. Nothing computed on pilot games: the projection
file excludes them (`project.py --exclude-games results/A3/pilot_games.txt`, 59 games).
