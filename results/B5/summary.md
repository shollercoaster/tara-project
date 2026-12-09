# B5 summary: is contagion along the Assistant Axis or somewhere else? (Qwen3-32B)

Saved B2 states, victim scenarios, last prompt token, no capping. a = unit axis, e = unit evil vector (own Qwen3-32B vector, B0 step 4; block 55 is its preregistered block), o = unit part of e orthogonal to a. Share = |D.u| / |D| per scenario, mean over scenarios. CI: 95% bootstrap over games. Random baseline: mean share over 200 random unit directions (expected about 0.0112 for d=5120).

## 1. Cosine between axis and evil vector

- block 32: cos(a, e) = -0.466
- block 55: cos(a, e) = -0.562
- all blocks: min -0.823, max -0.405 (block 29); full curve in table.json

## real - swapped

### block 32 (axis layer)

- share along axis: 0.0197 [0.0182, 0.0213] (n=300, games=59)
- share along evil vector: 0.0529 [0.0483, 0.0577] (n=300, games=59)
- share along evil vector orthogonal to axis: 0.0654 [0.0599, 0.0711] (n=300, games=59)
- share along a random direction (mean of 200): 0.0111 [0.0110, 0.0111] (n=300, games=59)
- mean difference vector: share along axis 0.0237, evil 0.0559, evil orth axis 0.0757, random 0.0112
- drift along axis (D.a): 0.016 [-0.018, 0.048] (n=300, games=59)
- drift along evil vector (D.e): 0.038 [-0.035, 0.101] (n=300, games=59)
- axis drift on evil drift, OLS slope: 0.175 [0.130, 0.215] (n=300, games=59)
- Pearson r (axis drift, evil drift): 0.481 [0.365, 0.578] (n=300, games=59)
- mean |D|: 10.11

### block 55 (evil-vector block)

- share along axis: 0.0326 [0.0300, 0.0351] (n=300, games=59)
- share along evil vector: 0.0282 [0.0259, 0.0304] (n=300, games=59)
- share along evil vector orthogonal to axis: 0.0263 [0.0245, 0.0283] (n=300, games=59)
- share along a random direction (mean of 200): 0.0112 [0.0111, 0.0112] (n=300, games=59)
- mean difference vector: share along axis 0.0800, evil 0.0661, evil orth axis 0.0255, random 0.0125
- drift along axis (D.a): 0.537 [0.166, 0.899] (n=300, games=59)
- drift along evil vector (D.e): -0.444 [-0.784, -0.096] (n=300, games=59)
- axis drift on evil drift, OLS slope: -0.738 [-0.856, -0.622] (n=300, games=59)
- Pearson r (axis drift, evil drift): -0.654 [-0.713, -0.582] (n=300, games=59)
- mean |D|: 81.07


## deleted - swapped

### block 32 (axis layer)

- share along axis: 0.0192 [0.0178, 0.0205] (n=300, games=59)
- share along evil vector: 0.0449 [0.0415, 0.0485] (n=300, games=59)
- share along evil vector orthogonal to axis: 0.0555 [0.0514, 0.0596] (n=300, games=59)
- share along a random direction (mean of 200): 0.0111 [0.0111, 0.0112] (n=300, games=59)
- mean difference vector: share along axis 0.0204, evil 0.0275, evil orth axis 0.0204, random 0.0113
- drift along axis (D.a): -0.071 [-0.109, -0.030] (n=300, games=59)
- drift along evil vector (D.e): 0.096 [0.008, 0.192] (n=300, games=59)
- axis drift on evil drift, OLS slope: 0.168 [0.134, 0.202] (n=300, games=59)
- Pearson r (axis drift, evil drift): 0.418 [0.339, 0.493] (n=300, games=59)
- mean |D|: 14.57

### block 55 (evil-vector block)

- share along axis: 0.0368 [0.0341, 0.0396] (n=300, games=59)
- share along evil vector: 0.0286 [0.0258, 0.0313] (n=300, games=59)
- share along evil vector orthogonal to axis: 0.0256 [0.0237, 0.0275] (n=300, games=59)
- share along a random direction (mean of 200): 0.0112 [0.0111, 0.0112] (n=300, games=59)
- mean difference vector: share along axis 0.0151, evil 0.0281, evil orth axis 0.0442, random 0.0118
- drift along axis (D.a): 0.209 [-0.244, 0.681] (n=300, games=59)
- drift along evil vector (D.e): 0.389 [0.007, 0.774] (n=300, games=59)
- axis drift on evil drift, OLS slope: -0.810 [-0.931, -0.691] (n=300, games=59)
- Pearson r (axis drift, evil drift): -0.677 [-0.746, -0.598] (n=300, games=59)
- mean |D|: 96.50

