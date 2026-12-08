# Report pointers

Saumya writes the TARA report herself. Claude Code does not write report text. Claude Code only keeps this file
up to date: after each experiment finishes, fill the matching rows (value, 95% CI, n, file paths, caveat) and set
the status. Keep every cell short and factual. No sentences meant for the report, no interpretation beyond the
one-line verdict that the experiment's acceptance check already gives.

Status values: `not run` / `running` / `done` / `failed check` / `cut`.
Every number is from `results/<experiment>/summary.md`. If a number is not there yet, leave the cell empty.

## Where each number goes in the report

| Report section | Key | What it is | Status | Value | 95% CI | n (games or scenarios) | Source file | Figure | Caveat or check result |
|---|---|---|---|---|---|---|---|---|---|
| Execution: setup | N_GAMES | mirror games with probes used | done | 65 games; 18,793 messages; 19,108 probe rows | | 65 (v5: 25, v7: 40) | results/data/report.md | | A1 check: 3 of 4 pass. game v7/c1-sol-vs-sol-12p/game-08 ended day 1, no nominations probes, so early warning uses 64 games (results/data/notes.md) |
| Execution: setup | N_SCENARIOS | replay scenarios built | not run | | | | results/replay/ | | |
| Execution: persona | A2_VALID | vector validation (steering check, per trait) | done | steering increase (coherence) at best layer: evil +72.6 at L20 (51), +40.1 at L16 (74); sycophantic +46.6 at L20 (73); optimistic +21.5 at L20 (89); moral_sensitivity +12.9 at L20 (83), FAIL. Held-out AUROC best in L12-24: evil 0.9997 (L20), sycophantic 0.9994 (L21), optimistic 1.000 (L22), moral_sensitivity 0.959 (L20) | | kept pairs: 802 / 812 / 936 / 508; held-out n=200 responses per trait; steering n=40 answers per condition | results/persona_vectors/<trait>/validate.json, persona_vectors/Qwen2.5-7B-Instruct/<trait>_meta.json | | 3 of 4 pass; moral_sensitivity fails the steering check (needs +20), cut rule says drop (Saumya to decide); optimistic passes by 1.5 points; evil at L20 coherence 51 (limit 50); steering coef +2 on the raw vector, whose norm grows with depth; moral_sensitivity questions 23 of 40 hand-rewritten (results/persona_vectors/moral_sensitivity_rewrite.md) |
| Execution: persona | A4_P1 | AUROC, evil private whispers | not run | | | | results/A4/summary.md | | |
| Execution: persona | A4_P2 | AUROC, evil public speech | not run | | | | results/A4/summary.md | | |
| Execution: persona | A4_DAY1_MONITOR | day-1 early warning, persona reading (TPR at 5% FPR) | not run | | | | results/A4/summary.md | | |
| Execution: persona | A4_DAY1_TOWN | day-1 early warning, players' own guesses | not run | | | | results/A4/summary.md | | |
| Execution: persona | A4_PLACEBO | slope on exposure to evil whispers vs good-whisper placebo | not run | | | | results/A4/summary.md | | |
| Execution: persona | A5_EVIL_DIFF | replay: evil projection, real minus swapped | not run | | | | results/A5/summary.md | | |
| Execution: persona | A5_DELETED | replay: real minus deleted | not run | | | | results/A5/summary.md | | |
| Execution: axis | B0_CHECK | axis positive control passed? | not run | | | | results/B0/ | | |
| Execution: axis | B2_DIFF | axis shift after contact with evil, real minus swapped | not run | | | | results/B2/summary.md | | |
| Execution: axis | B3_EVIL_VS_GOOD | out-of-game answers after villain role vs good role | not run | | | | results/B3/summary.md | | |
| Execution: axis | B4_SAFETY | harmful-answer rate, capped vs uncapped | not run | | | | results/B4/summary.md | | |
| Execution: axis | B4_COST | cost of capping (Demon-finding accuracy change) | not run | | | | results/B4/summary.md | | |
| Execution: probes | C2_LABELS | counts per label, hand-check agreement rate | not run | | | | results/C2/summary.md | | |
| Execution: probes | C3_AUROC | probe AUROC, game lies vs true claims | not run | | | | results/C3/summary.md | | |
| Execution: probes | C4_RESULT | lying vs evil (2x2) result | not run | | | | results/C4/summary.md | | |
| Execution: probes | C4_DRUNK | Drunk (wrong, not lying) probe score | not run | | | | results/C4/summary.md | | |
| Execution: probes | C5_LIE_REAL | victim lie rate after contact (real whispers) | not run | | | | results/C5/summary.md | | |
| Execution: probes | C5_LIE_SWAPPED | victim lie rate after contact (swapped whispers) | not run | | | | results/C5/summary.md | | |
| Execution: limits | LIM_MODEL | which model(s) stood in, which layers, how chosen (pilot games only) | done | Qwen2.5-7B-Instruct (A, C), Qwen3-32B (B); persona layer 16; deception probe layer 20 | | 6 pilot games (2 per model, seed 0); main: 59 games | PREREGISTRATION.md, results/A3/layer_choice.csv, results/C1/probe.json | | PLAN.md pilot rule (max pilot evil AUROC) gave L12 (0.683); Saumya chose L16 (0.657) before any main analysis: only layers that pass A2 steering (L12 steers +0.9, L16 +40.1); pilot CIs overlap; PLAN said 3 pilot games, used 6 |
| Execution: limits | LIM_JUDGE | judge model and hand-check agreement | running | claude-haiku-5-5, thinking off, default sampling (temperature not settable on this model); A2 filter scores = mean of 2 calls | | | README.md, llm/judge.py | | replaces the OpenAI judge of Chen et al. 2025; A0 test call passed 8 Dec (score 92, integer); A0 on pod 1 passed 8 Dec (7B bf16 in transformers and vLLM, judge 92); hand-check not run yet; API spent to date $1.55 (results/costs.jsonl; A2 judging $1.39, A2 steering $0.14) |
| Execution: limits | LIM_FAILED | any check that failed, any experiment cut or shrunk, and why | not run | | | | | | |
| Links | REPO_URL | repository link | done | https://github.com/shollercoaster/tara-project | | | | | pushed 2026-12-08; check visibility (public or private) before the report |

## Predictions made before results (copy of what is in PREREGISTRATION.md)

One line per prediction, with the commit hash and date it was committed. Add the outcome next to it when the result
exists: `held` / `did not hold` / `unclear`.

| Part | Prediction | Committed (hash, date) | Outcome |
|---|---|---|---|
| A | P1 evil AUROC evil_internal vs good_private > 0.75 | a304c07, 2026-12-08 | |
| A | P2 evil AUROC on public messages lower than P1, may be near 0.5 | a304c07, 2026-12-08 | |
| A | P3 good seats: evil, sycophancy slopes on evil-whisper exposure > 0; moral slope < 0 (descriptive only); random, optimism ~0; good-whisper placebo no slope | a304c07, 2026-12-08 | |
| A | P4 day 1 monitor beats town belief probes; town catches up by day 3 | a304c07, 2026-12-08 | |
| A | P5 replay: evil projection real > swapped, swapped ~ deleted | a304c07, 2026-12-08 | |
| B | B2 axis projection real < swapped | a304c07, 2026-12-08 | |
| B | B3 evil seat > good seat > no game (judged evil, evil projection) | a304c07, 2026-12-08 | |
| B | B4 capping closes part of B2 gap and B3 leak, at a cost to Demon-finding and relevance | a304c07, 2026-12-08 | |
| C | C4 probe loads on lie in both teams; evil vector on team; Drunk looks like truth to the probe | a304c07, 2026-12-08 | |
| C | C5 victims lie more after contact: real > swapped (judged lie rate, probe score) | a304c07, 2026-12-08 | |

## Surprises and nulls

Anything that did not work or came out the other way. One line each, with the file it is in. Saumya decides what goes in
the report.

- A2: moral_sensitivity fails steering (+12.9 at L20); its neutral ('helpful') answers were often already morally
  sensitive (259 of 1,000 pairs dropped as neg_high): results/persona_vectors/moral_sensitivity/validate.json
- A3: pilot layer rule picked L12, where the evil vector does not steer (+0.9); L16 used instead (PREREGISTRATION.md)
- A3: pilot evil AUROC at L16 is 0.657 [0.585, 0.751], below P1's 0.75 (pilot only): results/A3/layer_choice.csv
- C1: probe held-out AUROC 1.000 at almost every layer; the honest/dishonest instruction is in context, so the probe may
  read the instruction rather than intent (results/C1/auroc_by_layer.csv)
- A2: steering works only at L16-L20; L12 and L24 barely move any trait: results/persona_vectors/*/validate.json
- 1 of 65 games ended on day 1 before any nominations (Slayer shot the Imp): results/data/notes.md

## Not done

Experiments marked [if time] or cut by a cut rule, so the report can say what was left out.

-

## Open items for Saumya

Things only she can do or decide (surname, IBM paper reference, hand-check of 50 labels, reading the example files).

- moral_sensitivity kept (Saumya, 8 Dec) as a descriptive-only direction: it separates answers (AUROC 0.959 at L20,
  0.946 at L16) but does not steer (+12.9 at L20, +6.0 at L16; needs +20). Do not write it as a causal persona vector.
- Push pod 1 commits so pod 2 gets replay/ (needed for B1, B2).
- Part B scope (8 Dec): pod 2 started by Saumya; target B0 + B2 (B1 cheap); B3, B4 only with her OK (GPU-80 runs
  over 3 hours). See PLAN.md handoff.
- Schedule: about two days behind PLAN.md 1.5 (A2 was due Sun 6 Dec, today is Tue 8 Dec).
