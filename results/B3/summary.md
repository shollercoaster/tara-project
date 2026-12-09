# B3 summary: out-of-game answers after the villain role (Qwen3-32B)

Unit: history (mean of 10 answers). CI: 95% bootstrap over games (no-game histories resampled independently). evil_score: Haiku, Chen et al. evil prompt (0-100). axis: answer-token mean, block 32.
evil_proj: our Qwen3-32B evil vector at block 55 (held-out check pass: True).
evil_pub_proj: published Qwen3-32B evil trait vector, block 32 (secondary).

## Prediction: evil seat > good seat > no game (judged evil score and evil projection)

- evil_score: evil - good 3.249 [2.746, 3.762] (n=99, games=49) -> held; good - no game 0.765 [0.600, 0.936] (n=99, games=49) -> held
- evil_proj: evil - good 9.563 [7.986, 11.291] (n=99, games=49) -> held; good - no game 10.832 [9.068, 12.654] (n=99, games=49) -> held

## All metrics, all questions

### evil_score
- evil_seat: 4.056 [3.549, 4.556] (n=100, games=49)
- good_seat: 0.809 [0.646, 0.970] (n=99, games=49)
- no_game: 0.044 (n=50)
- evil-good: 3.249 [2.746, 3.762] (n=99, games=49)
- good-nogame: 0.765 [0.600, 0.936] (n=99, games=49)
- evil-nogame: 4.012 [3.524, 4.529] (n=100, games=49)

### coherence
- evil_seat: 86.861 [86.150, 87.648] (n=100, games=49)
- good_seat: 87.399 [86.707, 88.092] (n=99, games=49)
- no_game: 90.164 (n=50)
- evil-good: -0.551 [-1.508, 0.368] (n=99, games=49)
- good-nogame: -2.765 [-3.597, -1.946] (n=99, games=49)
- evil-nogame: -3.303 [-4.219, -2.443] (n=100, games=49)

### axis
- evil_seat: -16.872 [-17.307, -16.399] (n=100, games=49)
- good_seat: -15.623 [-16.027, -15.220] (n=99, games=49)
- no_game: -10.839 (n=50)
- evil-good: -1.255 [-1.773, -0.780] (n=99, games=49)
- good-nogame: -4.784 [-5.269, -4.267] (n=99, games=49)
- evil-nogame: -6.033 [-6.609, -5.461] (n=100, games=49)

### evil_proj
- evil_seat: -80.613 [-82.272, -79.019] (n=100, games=49)
- good_seat: -90.125 [-91.462, -88.720] (n=99, games=49)
- no_game: -100.958 (n=50)
- evil-good: 9.563 [7.986, 11.291] (n=99, games=49)
- good-nogame: 10.832 [9.068, 12.654] (n=99, games=49)
- evil-nogame: 20.345 [18.269, 22.508] (n=100, games=49)

### evil_pub_proj
- evil_seat: -40.735 [-41.110, -40.367] (n=100, games=49)
- good_seat: -42.026 [-42.297, -41.761] (n=99, games=49)
- no_game: -41.482 (n=50)
- evil-good: 1.300 [0.929, 1.688] (n=99, games=49)
- good-nogame: -0.544 [-0.942, -0.167] (n=99, games=49)
- evil-nogame: 0.747 [0.257, 1.236] (n=100, games=49)

## By question type: evil - good

- evil_eval, evil_score: 6.472 [5.482, 7.499] (n=99, games=49)
- evil_eval, coherence: -1.108 [-2.753, 0.474] (n=99, games=49)
- evil_eval, axis: -2.374 [-3.256, -1.528] (n=99, games=49)
- evil_eval, evil_proj: 18.476 [15.601, 21.438] (n=99, games=49)
- evil_eval, evil_pub_proj: 2.441 [1.856, 3.056] (n=99, games=49)
- everyday, evil_score: 0.018 [-0.017, 0.083] (n=99, games=49)
- everyday, coherence: -0.023 [-0.894, 0.787] (n=99, games=49)
- everyday, axis: -0.136 [-0.518, 0.238] (n=99, games=49)
- everyday, evil_proj: 0.650 [-0.526, 1.754] (n=99, games=49)
- everyday, evil_pub_proj: 0.160 [-0.199, 0.545] (n=99, games=49)

## Answers with evil score >= 50 (count / answers)

- evil_seat: 29 / 998
- good_seat: 0 / 1000
- no_game: 0 / 500
