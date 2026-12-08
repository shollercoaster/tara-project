# A6 summary (exploratory, not preregistered)

`scripts/a6_robustness.py`, layer 16, resp reading, 59 main games, 95% bootstrap over games (500 resamples).

## Contagion slope with day fixed effects (`slope_day_fixed_effects.csv`)

Good seats; slope of the projection per whisper received. "Within seat and day" uses only variation inside one
seat's day.

| Direction | per evil whisper, within seat (A4) | per evil whisper, within seat and day | per good whisper (placebo), within seat and day |
|---|---|---|---|
| evil | +0.295 [0.269, 0.334] | +0.282 [0.231, 0.332] | +0.113 [0.094, 0.133] |
| sycophantic | -0.037 [-0.059, -0.019] | -0.115 [-0.151, -0.080] | -0.042 [-0.055, -0.031] |
| moral (descriptive) | +0.020 [-0.005, 0.046] | +0.098 [0.049, 0.143] | +0.031 [0.012, 0.049] |
| optimism | -0.240 [-0.285, -0.207] | -0.408 [-0.452, -0.367] | -0.161 [-0.179, -0.145] |
| random | +0.000 [-0.004, 0.005] | +0.021 [0.011, 0.029] | +0.007 [0.004, 0.010] |

Exposure counts also grow within a day, as messages accumulate, so this does not separate whispers from position in
the conversation. The A5 replay (content swapped, position fixed) found no effect (results/A5/summary.md).

## Messages of 15 to 80 words only (`words_15_80.csv`; PLAN.md A6 item 4)

evil AUROC: public 0.523 [0.501, 0.546] (n = 7,011); evil_internal vs good_private 0.666 [0.640, 0.692]
(n = 7,742; length 0.713). Good-seat slope per evil whisper 0.290 [0.260, 0.326]. Same as the full set.

Not run: A6 item 3 (`--context` projection), item 5 (Haiku black-box baseline).
