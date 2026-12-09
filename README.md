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
| `axis/` | Part B on Qwen3-32B: B0 checks, evil vector, B2 states, B3 leak, B4 capping, B5, analyses |
| `scripts/` | `a0_check.py` (A0), `data_report.py` (A1) |
| `results/` | per-experiment outputs (committed) |
| `data/` | games, tables, generations, cache (not committed) |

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
- Tests: `tests/test_axis.py` (block indexing, padding, spans, capping scope, Qwen3 template).
