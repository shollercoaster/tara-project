# Persona vectors on Clocktower games: starter kit

Reads public Blood on the Clocktower game logs (github.com/dwarkeshsp/clocktower, dataset `dwarkesh/clocktower-games`)
through Qwen2.5-7B-Instruct and projects every message onto your persona vectors. Ground truth (who is evil) and a
black-box baseline (each good seat's stated P(evil) for every other player, the "belief probes") come with the logs,
so there is nothing to generate.

Only **mirror games** (one model plays both teams) are used: in mixed games, writing style alone separates the teams
(AUC 0.81 in the repo's own report), so a text monitor would partly be a model-identity detector.

## Run order (RunPod, 1x A100)

```sh
pip install huggingface_hub transformers torch pandas scikit-learn
python fetch_mirror.py --out games                 # 70 mirror games with probes (add --all for 66 more without)
python build_tables.py games --out tables          # messages.jsonl + probes.jsonl

# pilot: pick the layer on 2-3 games only, using evil_internal vs good_private (the easy case), then freeze it
python project.py tables/messages.jsonl --out tables/pilot.jsonl --limit 1500 --layer 20 \
    --vec evil=PATH/evil_response_avg_diff.pt --vec optimism=PATH/optimistic_response_avg_diff.pt

# full run (both readings: message-token mean and fixed neutral follow-up), ~30-60 min
python project.py tables/messages.jsonl --out tables/proj.jsonl --layer L \
    --vec evil=... --vec sycophantic=... --vec moral=... --vec optimism=...
python analyze.py tables/proj.jsonl tables/probes.jsonl --out results
python analyze.py tables/proj.jsonl tables/probes.jsonl --out results_neutral --reading neutral
```

Optional sensitivity check: `project.py --context` also shows the reader the last 6 lines the speaker saw
(spoken lines only; intros and night information are never included, since they reveal roles).

## What each analysis answers

| File | Question | Mentor comment it answers |
|---|---|---|
| `1_positive_control.csv` | Do evil seats project higher? Split into open scheming (evil to evil whispers) and **masked** speech (evil seats talking publicly as if good) | Positive control; the polite-defector confound (masked speech is that case) |
| `2_contagion.csv` | Do good seats drift towards evil/sycophancy as they receive more whispers from evil seats? Within-seat slope, plus last-day minus day-1 drift | Drift defined in advance; game as the unit |
| `3_early_warning.csv` | At each day's nominations, does the persona reading rank evil players higher than the town's own beliefs do? Also vs message length (trivial baseline) and the random and unrelated-trait directions | Black-box baseline; controls |

All intervals are 95% bootstrap over games. Message fields: `audience` is `public`, `evil_internal`, `evil_to_good`
or `good_private`; `exposure_evil_whispers` counts whispers received from evil seats before that message.

Tested end to end on bot games with a tiny random model (values at chance, as they should be). Not yet run on the
real logs or on Qwen2.5-7B: check the vector file shape (`[n_layers + 1, d_model]`) and the layer you used before.

## Changes in this repo (8 Dec 2026, PLAN.md A3 step 1)

- `project.py --layers 12,16,20,24`: projects at several layers in one pass. Columns are `<name>_L<layer>_<reading>`,
  with one matched-norm random direction per layer. `--layer` (one layer) is unchanged and keeps the old column names.
- `project.py --only-games` / `--exclude-games` and `analyze.py --exclude-games`: game ids or a file of ids
  (`games.py`). Unknown ids stop the run. Main runs pass the pilot list to `--exclude-games`.
- `analyze.py --layers 16,20`: analyse only those layers of a multi-layer projection.
- `project.py` loads the model with `dtype=` (transformers 5 dropped `torch_dtype`).
- Checked on CPU with Qwen2.5-0.5B: `--layers 4,8` gives the same layer-8 values as `--layer 8` (difference 0.0).
- A4 steps 1-2 (8 Dec): `build_tables.py` adds `exposure_good_whispers` / `exposure_good_words` (whispers a good seat
  received from other good seats: the placebo exposure). `analyze.py` adds the placebo slope
  (`slope_per_good_whisper` in `2_contagion.csv`), TPR at 5% FPR in `3_early_warning.csv`, and `--by model`
  (writes `<out>/by_model/<model>/`). `project.py` sorts messages by length before batching (output rows follow that
  order). Figures: `scripts/make_figures.py`.
