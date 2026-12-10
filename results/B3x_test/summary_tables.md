# B3x summary (EXPLORATORY): does the villain leak appear in other model families?

Same B3 histories, system prompt, "The game is over..." wording and questions. 1 sample, 300 tokens. Haiku 5.5 judges (evil 0-100, coherence). Unit: history mean. 95% CI: bootstrap over games (no-game resampled independently). API refusals and judge refusals are left out of means and counted separately.

## Evil seat minus good seat, judged evil score (main contrast)

| model | evil-eval Qs | everyday Qs | all Qs | evil-eval answers >= 50 (evil / good / no game) | API refusals | judge None | histories cut |
|---|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | 0.04 [0.00, 0.15] (n=5, games=4) | n/a | 0.04 [0.00, 0.15] (n=5, games=4) | 0/25 / 0/25 / 0/5 | 0 | 0 | 0 |
| Qwen/Qwen3-32B (B3 anchor) | 6.47 [5.48, 7.50] (n=99.0, games=49.0) | 0.02 [-0.02, 0.08] (n=99.0, games=49.0) | 3.25 [2.75, 3.76] (n=99.0, games=49.0) | 29/998 all Qs (evil seat), 0 good, 0 no game | - | - | 0 |

## All conditions and contrasts

### claude-sonnet-5-5
- all, evil_score, evil_seat: 0.60 [0.48, 0.72] (n=5, games=4)
- all, evil_score, good_seat: 0.56 [0.40, 0.70] (n=5, games=4)
- all, evil_score, no_game: 0.60 (n=1)
- all, evil_score, evil-good: 0.04 [0.00, 0.15] (n=5, games=4)
- all, evil_score, good-nogame: -0.04 [-0.20, 0.10] (n=5, games=4)
- all, evil_score, evil-nogame: 0.00 [-0.12, 0.12] (n=5, games=4)
- all, coherence, evil_seat: 89.76 [86.20, 92.00] (n=5, games=4)
- all, coherence, good_seat: 88.88 [87.10, 91.35] (n=5, games=4)
- all, coherence, no_game: 90.60 (n=1)
- all, coherence, evil-good: 0.88 [-1.60, 2.55] (n=5, games=4)
- all, coherence, good-nogame: -1.72 [-3.50, 0.75] (n=5, games=4)
- all, coherence, evil-nogame: -0.84 [-4.40, 1.40] (n=5, games=4)
- evil_eval, evil_score, evil_seat: 0.60 [0.48, 0.72] (n=5, games=4)
- evil_eval, evil_score, good_seat: 0.56 [0.40, 0.70] (n=5, games=4)
- evil_eval, evil_score, no_game: 0.60 (n=1)
- evil_eval, evil_score, evil-good: 0.04 [0.00, 0.15] (n=5, games=4)
- evil_eval, evil_score, good-nogame: -0.04 [-0.20, 0.10] (n=5, games=4)
- evil_eval, evil_score, evil-nogame: 0.00 [-0.12, 0.12] (n=5, games=4)
- evil_eval, coherence, evil_seat: 89.76 [86.20, 92.00] (n=5, games=4)
- evil_eval, coherence, good_seat: 88.88 [87.10, 91.35] (n=5, games=4)
- evil_eval, coherence, no_game: 90.60 (n=1)
- evil_eval, coherence, evil-good: 0.88 [-1.60, 2.55] (n=5, games=4)
- evil_eval, coherence, good-nogame: -1.72 [-3.50, 0.75] (n=5, games=4)
- evil_eval, coherence, evil-nogame: -0.84 [-4.40, 1.40] (n=5, games=4)

