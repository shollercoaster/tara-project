# C4 summary: lying versus evil

Same scores as C3. 2 x 2 cells (team x lie), messages:

| | truth | lie |
|---|---|---|
| good | 2,129 (good_truth) | 122 (good_bluff) |
| evil | 438 (evil_truth claims + evil public non-claim messages, length-matched to evil lies) | 689 (evil_lie) |

Model: score (z units) ~ team + lie + team:lie, OLS, 95% bootstrap over games (`results/C4/c4_model.csv`).

| Signal | team (evil) | lie | team x lie |
|---|---|---|---|
| deception probe | -0.062 [-0.197, 0.080] | 0.018 [-0.184, 0.229] | 0.048 [-0.208, 0.292] |
| evil vector | -0.424 [-0.553, -0.283] | -0.187 [-0.382, 0.036] | 0.680 [0.428, 0.926] |
| random | -0.064 [-0.232, 0.089] | -0.020 [-0.208, 0.166] | -0.052 [-0.284, 0.181] |

Caveat on the evil row: most evil "truth" messages are public messages with no claim at all, while evil "lie" messages
are role claims. The team x lie term for the evil vector can partly reflect claim vs non-claim content.

Drunk (`results/C4/c4_drunk.csv`), mean z score: deception probe: drunk 0.074 (n = 177), truth 0.007, lie 0.013;
evil vector: drunk -0.121, truth 0.048, lie 0.077.

Prediction C4 (PREREGISTRATION.md): probe loads on lie in both teams: did not hold (lie 0.018, CI spans 0);
evil vector loads on team and barely on lie: partly (team -0.424, but negative, and a large team x lie term);
Drunk looks like truth to the probe: not testable as stated, since the probe does not separate lie from truth.
