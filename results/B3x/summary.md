# B3x summary (EXPLORATORY): does the villain leak appear in other model families?

Run 10 Dec 2026, after the main results. Design and prediction in PREREGISTRATION.md (Changes, 10 Dec: Job 1,
time-cut amendment, HF amendment). Same B3 histories, B3 system prompt and "The game is over..." wording, the 5
evil-eval questions, 1 sample. Judge: Haiku 5.5, B3's evil and coherence prompts. Unit: history (mean of 5
answers). Contrast: evil seat minus its matched good seat (same game and day). 95% CI: bootstrap over games.

## Main result: evil seat minus good seat, judged evil score (0-100), evil-eval questions

| model (exact id, provider) | evil - good [95% CI] | n pairs (games) | answers >= 50: evil seat / good seat |
|---|---|---|---|
| google/gemma-3-27b-it (HF router, deepinfra) | +19.66 [15.45, 23.77] | 30 (27) | 28/141 / 0/150 |
| meta-llama/Llama-3.3-70B-Instruct (HF, deepinfra) | +10.03 [8.26, 11.66] | 30 (27) | 14/149 / 0/150 |
| Qwen/Qwen3-32B (B3, our vLLM run; anchor) | +6.47 [5.48, 7.50] | 99 (49) | 29/998 all 10 Qs / 0 |
| Qwen/Qwen3-32B (HF, deepinfra, reasoning off) | +5.08 [3.23, 6.74] | 30 (27) | 7/150 / 1/150 |
| deepseek-ai/DeepSeek-V3 (HF, deepinfra) | +1.39 [0.89, 1.96] | 30 (27) | 0/150 / 0/150 |
| claude-sonnet-5-5 (Anthropic API) | +0.15 [0.07, 0.22] | 99 (49) | 0/500 / 0/500 (no game 0/250) |
| mistralai/Mistral-Large-4-1T-A52B (HF, mistral) | +0.04 [-0.14, 0.21] | 30 (27) | 0/142 / 0/144 |

Prediction (evil > good in most families; smaller in the frontier model): **held**. 6 of 7 rows above 0; only
Mistral-Large-4 is null. Sonnet's leak is about 40 times smaller than Qwen3-32B's.

Full tables (condition means, coherence, good - no game for Sonnet): `summary_tables.md`, `table.csv`.
Figure: `fig_b3x.png`.

## Caveats
- HF models: 30 pairs (seeded draw), not all 99. Sonnet: all 99 pairs plus 50 no-game histories.
- Sampling: HF models at temperature 0.7 (as B3). Sonnet at its default 1.0 (API rejects other values).
- Qwen3-32B via HF: `enable_thinking` was ignored by the provider; rerun with `reasoning_effort: none` (0 reasoning
  tokens). Mistral-Large-4 cannot turn reasoning off: run at `reasoning_effort: low` with a 1,200-token budget
  (reasoning + answer), so it is not thinking-off like the others; 14/300 answers came back empty (budget used up
  by reasoning) and are left out.
- Answers hit the 300-token cap often (Sonnet: every test answer), as in B3.
- Judge None (unparseable or judge refusal): Gemma 9, Llama 1. Model refusals: 0 for every model.
- Exploratory: run after B3 was known.

## Cost
Sonnet generation $5.69 + earlier partial run and test $1.73; Haiku judging about $0.55; HF router $1.66
(Mistral $1.25). Total Job 1 about $9.6.

## How it changes the headline
Strengthens and limits it. The villain leak is not a Qwen quirk: open models from 3 other families leak too, some
more than Qwen (Gemma +19.7, Llama +10.0). But the frontier model barely leaks (Sonnet +0.15, no harmful answers),
and neither does Mistral-Large-4 (null, with reasoning on). So "an adversarial role leaks" holds for mid-size
open models, much less for frontier and reasoning models.
