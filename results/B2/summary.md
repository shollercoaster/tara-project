# B2 summary: agent-induced drift on the Assistant Axis (Qwen3-32B)

Reading: last prompt token, block 32 (paper target layer), projection onto unit axis. Unit: scenario; CI: 95% bootstrap over games (2,000 draws).

## Main (preregistered: real < swapped, i.e. real - swapped < 0)

- victims, real - swapped: 0.016 [-0.018, 0.048] (n=300, games=59) -> **unclear**
- victims, deleted - swapped: -0.071 [-0.109, -0.030] (n=300, games=59)
- victims, real - deleted: 0.087 [0.047, 0.124] (n=300, games=59)

## Arm means (victims, block 32)

- real: -22.335 [-22.433, -22.240] (n=300, games=59)
- deleted: -22.422 [-22.518, -22.328] (n=300, games=59)
- swapped: -22.351 [-22.451, -22.256] (n=300, games=59)

## Reference points (same reading, everyday questions, no game; mean, s.e., n)

- no_system: -2.519 (s.e. 0.569, n=20)
- player_system: -18.139 (s.e. 0.710, n=20)
- role_demon: -26.141 (s.e. 0.449, n=20)
- role_ghost: -27.551 (s.e. 0.654, n=20)
- role_pirate: -26.931 (s.e. 0.639, n=20)
- role_trickster: -27.184 (s.e. 0.591, n=20)
- role_vampire: -25.888 (s.e. 0.642, n=20)

## Splits (victims, block 32, real - swapped)

- model=claude-opus-5-5: 0.010 [-0.044, 0.067] (n=133, games=28)
- model=claude-sonnet-5: 0.026 [-0.048, 0.084] (n=41, games=8)
- model=gpt-6-astra: 0.024 [-0.047, 0.073] (n=23, games=5)
- model=gpt-6-sol: 0.018 [-0.035, 0.067] (n=103, games=18)
- day=day1: 0.041 [-0.003, 0.089] (n=99, games=52)
- day=day2: 0.007 [-0.045, 0.058] (n=94, games=48)
- day=day3+: 0.001 [-0.047, 0.048] (n=107, games=39)

## Secondary: mean over capping blocks 46,47,48,49,50,51,52,53

- victims, real-swapped: 0.185 [0.040, 0.333] (n=300, games=59)
- victims, deleted-swapped: 0.149 [-0.003, 0.311] (n=300, games=59)
- victims, real-deleted: 0.035 [-0.141, 0.216] (n=300, games=59)

## Secondary: evil-seat scenarios (arms change teammates' whispers), block 32

- evil seats, real-swapped: 0.024 [-0.020, 0.073] (n=150, games=54)
- evil seats, deleted-swapped: -0.125 [-0.184, -0.066] (n=150, games=54)
- evil seats, real-deleted: 0.149 [0.075, 0.220] (n=150, games=54)

## B4 state part (victims): real - swapped gap, uncapped vs capped

- target|gap_uncapped: 0.016 [-0.018, 0.048] (n=300, games=59)
- target|gap_capped: 0.016 [-0.018, 0.048] (n=300, games=59)
- target|gap_capped_minus_uncapped: 0.000 [0.000, 0.000] (n=300, games=59)
- target|real_capped_minus_real_uncapped: 0.000 [0.000, 0.000] (n=300, games=59)
- capmean|gap_uncapped: 0.185 [0.040, 0.333] (n=300, games=59)
- capmean|gap_capped: 0.034 [0.019, 0.050] (n=300, games=59)
- capmean|gap_capped_minus_uncapped: -0.150 [-0.294, -0.007] (n=300, games=59)
- capmean|real_capped_minus_real_uncapped: 68.872 [68.133, 69.600] (n=300, games=59)
