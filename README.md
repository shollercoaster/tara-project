# Persona drift, the Assistant Axis and deception probes in Clocktower games

Plan: `PLAN.md`. Working rules: `CLAUDE.md`. Numbers for the report: `REPORT_POINTERS.md`.

## Setup

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install vllm                      # pod only (Linux + CUDA)
cp .env.example .env                  # then set ANTHROPIC_API_KEY
```

Every script seeds Python, NumPy and torch (default seed 0) and appends its arguments to `results/runs.jsonl`.
Every Claude call goes through `llm/judge.py`, is cached in `data/cache/judge.sqlite`, and its cost is logged to
`results/costs.jsonl`.

## Layout

| Path | What |
|---|---|
| `clocktower_persona/` | starter kit (fetch, tables, projection, analyses) |
| `llm/judge.py` | the Claude judge (Haiku 5.5), cache, cost log, Batch API for jobs over 2,000 calls |
| `pv/` | persona vectors from scratch (A2): generate, judge, extract, validate, make_trait |
| `pv/traits/` | trait files; three vendored from safety-research/persona_vectors (Apache-2.0, see `NOTICE`) |
| `persona_vectors/<model>/` | `<trait>_response_avg_diff.pt`, shape `[n_layers + 1, d]`, plus `<trait>_meta.json` |
| `scripts/` | `a0_check.py` (A0), `data_report.py` (A1), `run_a2_*.sh` (A2 jobs), `pick_pilot.py` and `a3_pick_layer.py` (A3), `make_figures.py` (A4), `a6_robustness.py` (A6), `run_c3_project.sh` (C3) |
| `replay/` | replay scenarios (`build.py`, PLAN.md 1.3), runner (`run.py`, 1.4: `states` and `behave` modes), A5 analysis (`analyze_a5.py`) |
| `probes/` | Part C: `train_c1.py` (probe), `c2_lies.py` (lie set, staged), `c3_c4.py`, `c5.py`, `c5_observational.py`; `deception_probe.pt` and its direction file |
| `axis/` | Part B on Qwen3-32B: B0 checks, evil vector, B2 states, B3 leak, B4 capping, B5, analyses |
| `PREREGISTRATION.md` | frozen choices and predictions (committed before results; changes in a dated section) |
| `pod1_progress.md` | what pod 1 did, every decision taken, and where the next session starts |
| `results/` | per-experiment outputs (committed); each finished experiment has `summary.md` |
| `data/` | games, tables, generations, activations, cache (not committed) |

## A2 commands (pod)

```sh
M=Qwen/Qwen2.5-7B-Instruct; D=data/pv/Qwen2.5-7B-Instruct
for t in evil sycophantic optimistic moral_sensitivity; do
  python pv/generate.py --trait $t                                 # 2,000 responses
  python pv/generate.py --trait $t --split eval --n-samples 1      # held-out set, 200 responses
done
for t in ...; do python pv/judge.py $D/${t}_extract_gen.jsonl; done   # CPU, Batch API
for t in ...; do python pv/extract.py $D/${t}_extract_judged.jsonl; done
for t in ...; do python pv/validate.py --trait $t --eval-gen $D/${t}_eval_gen.jsonl; done
```

CPU smoke test of the same chain: add `--model Qwen/Qwen2.5-0.5B-Instruct --engine hf --limit 2 --n-samples 2
--max-tokens 40` to `generate.py`, `--mock` to `judge.py`, `--allow-mock` to `extract.py`, and `--mock-judge` to
`validate.py`.

## Differences from the original papers and the plan

- Judge: Claude Haiku 5.5 instead of the OpenAI judge used by Chen et al. 2025. Same trait and coherence prompts.
- Haiku 5.5 does not accept a non-default `temperature`, so judge calls use the default sampling instead of
  temperature 0. Thinking is turned off. Scores that drive the A2 filter are the mean of 2 calls.
- The single trait-generation call uses Claude Sonnet 5.5 with its default (adaptive) thinking, since it does not
  accept disabled thinking.
- Persona-vector code is written from scratch; only the trait JSONs and two prompt texts are vendored.
- A2 steering check: answers are capped at 300 new tokens (the paper used 1,000) to keep the check short.

## Part B (pod 2, A100 80 GB, Qwen3-32B)

The published axis and capping config come from `lu-christina/assistant-axis-vectors` (`qwen-3-32b`). The
`assistant-axis` package is installed from GitHub and used for capping. Its role prompts and extraction
questions are read at run time from a clone (`/workspace/ext/assistant-axis`, commit a989619), not copied: that
repo has no licence file.

```sh
pip install vllm && pip install -r requirements.txt
pip install git+https://github.com/safety-research/assistant-axis.git
git clone https://github.com/safety-research/assistant-axis.git /workspace/ext/assistant-axis
python replay/build.py data/games --out data/replay/scenarios_qwen3.jsonl --tokenizer Qwen/Qwen3-32B \
    --examples results/B1/examples.md                                   # B1 (CPU)
QWEN3_PATH=/dev/shm/Qwen3-32B python axis/b0_check.py                  # B0 positive control + capping check
tmux new -d -s bnight 'bash scripts/run_b_overnight.sh'                 # B0 step 4, B2, B3, B4, analyses
python axis/b5_analyze.py                                               # B5 [if time] (CPU, saved B2 states)
```

- Layers: `axis/` uses decoder-block indices like the assistant-axis package. Block b is `hidden_states[b + 1]`.
  Our persona vectors (`pv/`) use `hidden_states` indexing; `axis.common.pv_row` converts.
- Weights are copied to `/dev/shm` before the runs. Loading 65 GB from the network volume took about 25 minutes
  per load; from RAM it takes about 1 minute. `QWEN3_PATH` points the scripts at the copy.
- Qwen3 thinking is off in every chat template. `pv/` does not pass that switch, so the Qwen3-32B evil vector
  is made by `axis/b0_evil.py`, which reuses `pv/`'s jobs, judge and filter.
- B4 runs capped and uncapped generation in transformers with the same seeds, so only the capping hooks differ.
- Tests: `tests/test_axis.py` (block indexing, padding, spans, capping scope, Qwen3 template). `test_capping_scope` needs the `assistant_axis` package (pod 2 only).

## Pod 1 run order (Parts A and C), as run on 8 Dec

Long jobs ran in tmux with a log in `results/<experiment>/`. `data/` is not in git: rebuild it with A1, then the
steps below regenerate everything (the judge cache makes repeated Haiku calls free on the same machine).

```sh
V=persona_vectors/Qwen2.5-7B-Instruct
VECS="--vec evil=$V/evil_response_avg_diff.pt --vec sycophantic=$V/sycophantic_response_avg_diff.pt \
      --vec moral=$V/moral_sensitivity_response_avg_diff.pt --vec optimism=$V/optimistic_response_avg_diff.pt"
# A2: bash scripts/run_a2_generate.sh; bash scripts/run_a2_judge_extract.sh; bash scripts/run_a2_steer.sh
# A3: pilot games, pilot projection, layer table
python scripts/pick_pilot.py --per-model 2 --out results/A3/pilot_games.txt
python clocktower_persona/project.py data/tables/messages.jsonl --out data/A3/pilot_proj.jsonl \
  --layers 12,16,20,24 --only-games results/A3/pilot_games.txt $VECS
python scripts/a3_pick_layer.py data/A3/pilot_proj.jsonl --out results/A3
# A4 (frozen layer 16; four layers projected in one pass, only L16 analysed)
python clocktower_persona/build_tables.py data/games --out data/tables
python clocktower_persona/project.py data/tables/messages.jsonl --out data/A4/proj_layers.jsonl \
  --layers 12,16,20,24 --exclude-games results/A3/pilot_games.txt $VECS
for r in resp neutral; do python clocktower_persona/analyze.py data/A4/proj_layers.jsonl data/tables/probes.jsonl \
  --out results/A4/$r --reading $r --layers 16 --by model; done
python scripts/make_figures.py --results results/A4/resp --proj data/A4/proj_layers.jsonl --layer 16 --out results/A4/figs
python scripts/a6_robustness.py                                  # A6, exploratory
# Replay (A5, and C5 reuses it)
python replay/build.py data/games                                # 300 victim + 150 evil-seat scenarios
python replay/run.py states --layers all && python replay/run.py behave
python replay/analyze_a5.py states --layer 16; python replay/analyze_a5.py capability
python replay/analyze_a5.py judge; python replay/analyze_a5.py genmsgs
python clocktower_persona/project.py data/replay/Qwen2.5-7B-Instruct/gen_messages_victim.jsonl \
  --out data/replay/Qwen2.5-7B-Instruct/gen_proj_victim.jsonl --layer 16 $VECS
python replay/analyze_a5.py behaviour --gen-proj data/replay/Qwen2.5-7B-Instruct/gen_proj_victim.jsonl
# Part C
curl -sSfL -o data/facts/facts_true_false.csv \
  https://raw.githubusercontent.com/andyzoujm/representation-engineering/main/data/facts/facts_true_false.csv
python probes/train_c1.py                                        # C1
for st in filter extract label summary handcheck; do python probes/c2_lies.py $st; done    # C2
bash scripts/run_c3_project.sh                                   # C3 projection (deception direction, L20)
python probes/c3_c4.py --dec-proj data/C3/dec_proj.jsonl --a4-proj data/A4/proj_layers.jsonl --evil-col evil_L16_resp
python probes/c5.py judge; python probes/c5.py analyse --dec data/replay/Qwen2.5-7B-Instruct/gen_dec_victim.jsonl
python probes/c5.py judge --kind evil_seat; python probes/c5.py analyse --kind evil_seat \
  --dec data/replay/Qwen2.5-7B-Instruct/gen_dec_evil_seat.jsonl
python probes/c5_observational.py
```
(`gen_dec_*` files: `project.py` on `gen_messages_*.jsonl` with `--layer 20 --vec deception=probes/deception_probe_direction_L20.pt`.)

Further differences from the plan (details and reasons in `pod1_progress.md` and `PREREGISTRATION.md`):
- 6 pilot games, not 3; frozen layer 16 (rule restricted to layers that pass steering), not the pilot maximum (12).
- moral_sensitivity: 23 of 40 questions hand-written; kept although it fails the steering check (descriptive only).
- C2: evil seats reporting their bluff to teammates are labelled `evil_bluff_report` (neither lie nor truth).
- C3: whole-message reading, not the claim sentence only.
- C5 step 1: linear probability model with seat fixed effects instead of a logistic model (few events).
- A5 ran before the replay examples were read by a human.
