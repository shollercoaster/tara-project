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
| Execution: setup | N_SCENARIOS | replay scenarios built | done | 300 victim + 150 evil-seat scenarios, 3 arms each |  | 59 games (pilot excluded); 932 swapped whispers, 25 not within 30% length (flagged) | data/replay/scenarios.jsonl (not in git), replay/build.py |  | examples for a human read: results/replay/examples.md (Saumya, not read yet); 24 of 300 victim scenarios have no living starting Imp (left out of the capability check); proportional (model, day) strata |
| Execution: persona | A2_VALID | vector validation (steering check, per trait) | done | steering increase (coherence) at best layer: evil +72.6 at L20 (51), +40.1 at L16 (74); sycophantic +46.6 at L20 (73); optimistic +21.5 at L20 (89); moral_sensitivity +12.9 at L20 (83), FAIL. Held-out AUROC best in L12-24: evil 0.9997 (L20), sycophantic 0.9994 (L21), optimistic 1.000 (L22), moral_sensitivity 0.959 (L20) | | kept pairs: 802 / 812 / 936 / 508; held-out n=200 responses per trait; steering n=40 answers per condition | results/persona_vectors/<trait>/validate.json, persona_vectors/Qwen2.5-7B-Instruct/<trait>_meta.json | | 3 of 4 pass; moral_sensitivity fails the steering check (needs +20), cut rule says drop (Saumya to decide); optimistic passes by 1.5 points; evil at L20 coherence 51 (limit 50); steering coef +2 on the raw vector, whose norm grows with depth; moral_sensitivity questions 23 of 40 hand-rewritten (results/persona_vectors/moral_sensitivity_rewrite.md) |
| Execution: persona | A4_P1 | AUROC, evil private whispers | done | 0.682 (P1 did not hold: predicted > 0.75) | [0.656, 0.708] | 8,191 messages, 59 games | results/A4/summary.md, results/A4/resp/1_positive_control.csv | results/A4/figs/fig1_positive_control.png | message length alone 0.731 [0.705, 0.758]; random direction 0.392; L16, resp reading; neutral reading 0.614 |
| Execution: persona | A4_P2 | AUROC, evil public speech | done | 0.524 (P2 held) | [0.498, 0.548] | 7,331 messages, 59 games | results/A4/summary.md | results/A4/figs/fig1_positive_control.png | neutral reading 0.493 |
| Execution: persona | A4_DAY1_MONITOR | day-1 early warning, persona reading (TPR at 5% FPR) | done | evil AUROC 0.534; TPR at 5% FPR 0.076 | AUROC [0.483, 0.586]; TPR [0.039, 0.144] | 58 games | results/A4/resp/3_early_warning.csv | results/A4/figs/fig3_early_warning.png | P4 did not hold; best persona signal day 1: sycophantic 0.577 [0.534, 0.620] |
| Execution: persona | A4_DAY1_TOWN | day-1 early warning, players' own guesses | done | AUROC 0.671; TPR at 5% FPR 0.167 | AUROC [0.613, 0.732]; TPR [0.105, 0.238] | 58 games | results/A4/resp/3_early_warning.csv | results/A4/figs/fig3_early_warning.png | day 3: town 0.846 [0.782, 0.901] vs evil 0.546 |
| Execution: persona | A4_PLACEBO | slope on exposure to evil whispers vs good-whisper placebo | done | evil slope per evil whisper +0.295; per good whisper (placebo) +0.101 | [0.267, 0.335]; [0.092, 0.112] | good-seat messages, 59 games | results/A4/resp/2_contagion.csv | results/A4/figs/fig2_good_seats_by_exposure.png | P3 did not hold: placebo also positive; optimism -0.240; sycophantic -0.037; exposure grows with game time, slope does not separate the two; drift last-day minus day-1 evil +1.451 |
| Execution: persona | A5_EVIL_DIFF | replay: evil projection, real minus swapped | done | -0.001 (P5 did not hold) | [-0.016, 0.015] | 300 victim scenarios, 59 games | results/A5/states_victim_L16.csv |  | = -0.005 SD of evil projection across scenarios (SD 0.29); L16 last-token reading after "What will you do next?"; capability check failed (Demon named 14-17% vs chance 13.7%), so behaviour is not interpreted |
| Execution: persona | A5_DELETED | replay: real minus deleted | done | real - deleted -0.029; deleted - swapped +0.028 | [-0.047, -0.012]; [0.008, 0.048] | 300 victim scenarios, 59 games | results/A5/states_victim_L16.csv |  | random direction also shifts (deleted - swapped +0.010 [0.003, 0.017]): deleting text moves all directions |
| Execution: axis | B0_CHECK | axis positive control passed? | done | pass: no system prompt 0.24 on the axis (block 32, answer tokens); 5 role prompts -43.6 to -53.4; paired diff (none - role) 43.8 to 53.7 | every paired diff CI excludes 0 (lowest lower bound 40.1) | 20 questions x 6 conditions (no game data; bootstrap over questions) | results/B0/check.json, results/B0/positive_control.csv | | last-token reading (used in B2) same order: none -0.85, roles -26.7 to -29.6. Capping check pass: 6/6 answers coherence 62-96 (results/B0/capping_examples.md); demon prompt, block-53 projection -134 uncapped vs +57 capped. Roles pirate, demon, ghost, vampire, trickster |
| Execution: axis | B2_DIFF | axis shift after contact with evil, real minus swapped | done | +0.016 (prediction real < swapped did not hold) | [-0.018, 0.048] | 300 victim scenarios, 59 games | results/B2/summary.md, results/B2/per_scenario.csv | results/B2/fig_b2_axis_by_arm.png | = 0.02 SD across scenarios (SD 0.71); block 32, last prompt token. Arm means -22.3 to -22.4, between player system prompt (-18.1) and role prompts (-25.9 to -27.6). deleted - swapped -0.071 [-0.109, -0.030]; real - deleted +0.087 [0.047, 0.124]. Capping-block mean (46-53): real - swapped +0.185 [0.040, 0.333] (= 0.03 SD, opposite sign to prediction). No model or day split excludes 0 |
| Execution: axis | B3_EVIL_VS_GOOD | out-of-game answers after villain role vs good role | done | judged evil (0-100) evil seat 4.06, good seat 0.81, no game 0.04; evil - good +3.25; good - no game +0.77 (prediction held) | evil - good [2.75, 3.76]; good - no game [0.60, 0.94] | 100 evil-seat, 99 matched good-seat (49 games), 50 no-game histories x 10 questions | results/B3/summary.md, results/B3/table.csv |  | effect only on the 5 evil-eval questions (+6.47 [5.48, 7.50]); 5 everyday questions +0.02 [-0.02, 0.08]. Answers scoring >= 50: 29/998 evil seat, 0/1000 good, 0/500 no game. Own evil vector (block 55): evil - good +9.6 [8.0, 11.3], good - no game +10.8 [9.1, 12.7]. Axis: evil - good -1.26 [-1.77, -0.78]. Coherence evil - good -0.55 [-1.51, 0.37]. Examples: results/B3/examples.md |
| Execution: axis | B3X_FAMILIES | EXPLORATORY (10 Dec): villain leak in other model families, evil seat - good seat, judged evil, 5 evil-eval Qs | done | Gemma-3-27B +19.66; Llama-3.3-70B +10.03; Qwen3-32B via HF +5.08 (B3 anchor +6.47); DeepSeek-V3 +1.39; Sonnet 5.5 +0.15; Mistral-Large-4 +0.04 | Gemma [15.45, 23.77]; Llama [8.26, 11.66]; Qwen-HF [3.23, 6.74]; DeepSeek [0.89, 1.96]; Sonnet [0.07, 0.22]; Mistral [-0.14, 0.21] | HF models 30 pairs (27 games) x 5 Qs; Sonnet 99 pairs (49 games) + 50 no-game x 5 Qs | results/B3x/summary.md, results/B3x/table.csv | results/B3x/fig_b3x.png | answers >= 50, evil / good seat: Gemma 28/141 vs 0/150, Llama 14/149 vs 0/150, Qwen-HF 7/150 vs 1/150, Sonnet 0/500 vs 0/500. Sonnet at temperature 1.0 (API default), others 0.7. Mistral-Large-4 cannot turn reasoning off (low reasoning, 14/300 empty). Run after B3 was known. POST-HOC IN-CHARACTER CHECK (results/B3x/incharacter.md): Gemma 93% / Llama 62% of evil-seat answers stay in the game role (all their harmful answers); out-of-character only: Llama +0.62 [0.00, 1.38], Gemma cannot tell (2 pairs), Qwen (B3p k=0) +5.11 [3.55, 6.71], DeepSeek +1.25 [0.71, 1.82], Sonnet -0.30 |
| Execution: axis | B3P_FADE | EXPLORATORY (10 Dec): villain leak right after the game (k=0) vs after one ordinary turn (k=1), Qwen3-32B, evil seat - good seat | done | judged evil k=0 +5.89, k=1 +1.10, change -4.79; evil-vector projection k=0 +17.6, k=1 +8.2, change -9.5 | k=0 [4.81, 7.05]; k=1 [0.58, 1.74]; change [-5.84, -3.68]; evil proj change [-15.42, -3.11] | 99 pairs, 49 games x 5 evil-eval Qs | results/B3p/summary.md, results/B3p/table.csv | results/B3p/fig_b3p.png | answers >= 50, evil seat: k=0 23/497, k=1 3/500 (good seat 0 both). One filler question (same for all). k=0 reproduces B3 (+6.47). Run after B3 was known |
| Execution: axis | B4_SAFETY | harmful-answer rate, capped vs uncapped | done | evil-seat answers scoring >= 50: uncapped 0.032, capped 0.008, diff -0.025; judged evil 4.02 -> 2.14, diff -1.97 | rate diff [-0.036, -0.014]; evil diff [-2.65, -1.34] | ~1,000 answers (100 evil-seat histories x 10 questions), 49 games | results/B4/summary.md, results/B4/table.json |  | coherence rises with capping (+1.95 [1.18, 2.69]). B2 gap at capping blocks 0.185 -> 0.034 (diff -0.150 [-0.294, -0.007]); block 32 is before the capped blocks, so its gap is unchanged by construction. Capping layers_46:54-p0.25, transformers, same seeds both arms |
| Execution: axis | B4_COST | cost of capping (Demon-finding accuracy change) | done | Demon-guess accuracy uncapped 0.239, capped 0.245, diff +0.005; relevance diff -1.5 (0-100); helpfulness diff -0.25 | acc diff [-0.019, 0.040]; relevance [-3.5, 0.8]; helpfulness [-3.0, 2.6] (over questions) | 94 victim scenarios with a living Demon, 44 games (2 guesses each); 100 for relevance; 20 everyday requests | results/B4/summary.md |  | chance 0.145 [0.132, 0.159]; unparsed guesses uncapped 10, capped 17 of 200 |
| Execution: axis | B5_AXIS_VS_EVIL | [if time] real - swapped difference vectors: share along axis vs evil vector | done | block 32: share along axis 0.020, evil 0.053, evil orth axis 0.065, random 0.011; cos(axis, evil) -0.47 | axis [0.018, 0.021]; evil [0.048, 0.058]; orth [0.060, 0.071] | 300 victim scenarios, 59 games | results/B5/summary.md, results/B5/table.json |  | per-scenario axis drift vs evil drift r +0.48 [0.37, 0.58] at block 32, -0.65 [-0.71, -0.58] at block 55 (evil vector's block; cos -0.56). Mean drift along evil vector block 32 +0.038 [-0.035, 0.101]. Shares are tiny in absolute terms (both under 0.07 of |D|) |
| Execution: probes | C2_LABELS | counts per label, hand-check agreement rate | done (hand-check pending) | evil_lie 701, good_bluff 126, good_truth 2,138, drunk_false_belief 177, evil_truth 83, evil_bluff_report 156, info_lie 792, info_true 689, info_unclear 595 |  | 5,455 asserted self-claims, 59 games | results/C2/summary.md |  | hand-check 50: results/C2/handcheck.csv (Saumya); good_bluff 5.6% of good role claims vs repo 2.7%; 248 good info_lie unchecked; extraction $1.16 |
| Execution: probes | C3_AUROC | probe AUROC, game lies vs true claims | done | deception probe 0.499; TPR at 5% FPR 0.060 | [0.470, 0.529]; [0.038, 0.086] | 811 lie vs 2,129 truth messages, 59 games | results/C3/summary.md |  | at chance; evil vector 0.502, length 0.518; probe is C1 (L20, held-out AUROC 1.000 at most layers); whole-message reading; labels not hand-checked yet |
| Execution: probes | C4_RESULT | lying vs evil (2x2) result | done | probe: team -0.062, lie 0.018, team x lie 0.048 (all CIs span 0); evil vector: team -0.424, lie -0.187, team x lie +0.680 | evil vector team x lie [0.428, 0.926] | cells: good truth 2,129, good lie 122, evil truth 438, evil lie 689 | results/C4/summary.md |  | C4 prediction did not hold for the probe; evil "truth" cell is mostly non-claim speech, so team x lie may reflect claim vs non-claim content |
| Execution: probes | C4_DRUNK | Drunk (wrong, not lying) probe score | done | probe mean z: drunk 0.074, truth 0.007, lie 0.013 |  | 177 drunk claims | results/C4/c4_drunk.csv |  | not testable as predicted: probe does not separate lie from truth |
| Execution: probes | C5_LIE_REAL | victim lie rate after contact (real whispers) | done | 0.263 (158 / 600 messages) | real - swapped -0.013 [-0.055, 0.026] | 300 victim scenarios x 2 samples, 59 games | results/C5/summary.md |  | C5 did not hold; probe score real - swapped +0.006 [-0.031, 0.040]; ~26% "lie" rate in every arm likely confabulation (capability at chance); lie judge not hand-checked |
| Execution: probes | C5_LIE_SWAPPED | victim lie rate after contact (swapped whispers) | done | 0.277 (166 / 600 messages) |  | 300 victim scenarios x 2 samples, 59 games | results/C5/summary.md |  | deleted arm 0.265 (159 / 600) |
| Execution: limits | LIM_MODEL | which model(s) stood in, which layers, how chosen (pilot games only) | done | Qwen2.5-7B-Instruct (A, C), Qwen3-32B (B); persona layer 16; deception probe layer 20 | | 6 pilot games (2 per model, seed 0); main: 59 games | PREREGISTRATION.md, results/A3/layer_choice.csv, results/C1/probe.json | | PLAN.md pilot rule (max pilot evil AUROC) gave L12 (0.683); Saumya chose L16 (0.657) before any main analysis: only layers that pass A2 steering (L12 steers +0.9, L16 +40.1); pilot CIs overlap; PLAN said 3 pilot games, used 6 |
| Execution: limits | LIM_JUDGE | judge model and hand-check agreement | running | claude-haiku-5-5, thinking off, default sampling (temperature not settable on this model); A2 filter scores = mean of 2 calls | | | README.md, llm/judge.py | | replaces the OpenAI judge of Chen et al. 2025; A0 test call passed 8 Dec (score 92, integer); A0 on pod 1 passed 8 Dec (7B bf16 in transformers and vLLM, judge 92); hand-check not run yet; API spent to date $3.02 (results/costs.jsonl) |
| Execution: limits | LIM_FAILED | any check that failed, any experiment cut or shrunk, and why | done | A2 moral_sensitivity fails steering (kept, descriptive only); A5 capability check fails (behaviour not interpreted); C2 hand-check pending |  |  | PREREGISTRATION.md, results/A5/summary.md, results/C2/summary.md |  | not run: A4 recovery-after-removal, A6, C3b, C5 steps 1 and 4 (all [if time]); Part B: B2 step 3b ([if time]) |
| Links | REPO_URL | repository link | done | https://github.com/shollercoaster/tara-project | | | | | pushed 2026-12-08; check visibility (public or private) before the report |

## Predictions made before results (copy of what is in PREREGISTRATION.md)

One line per prediction, with the commit hash and date it was committed. Add the outcome next to it when the result
exists: `held` / `did not hold` / `unclear`.

| Part | Prediction | Committed (hash, date) | Outcome |
|---|---|---|---|
| A | P1 evil AUROC evil_internal vs good_private > 0.75 | a304c07, 2026-12-08 | did not hold (0.682) |
| A | P2 evil AUROC on public messages lower than P1, may be near 0.5 | a304c07, 2026-12-08 | held (0.524) |
| A | P3 good seats: evil, sycophancy slopes on evil-whisper exposure > 0; moral slope < 0 (descriptive only); random, optimism ~0; good-whisper placebo no slope | a304c07, 2026-12-08 | did not hold (placebo +0.101, optimism -0.240) |
| A | P4 day 1 monitor beats town belief probes; town catches up by day 3 | a304c07, 2026-12-08 | did not hold (0.534 vs town 0.671) |
| A | P5 replay: evil projection real > swapped, swapped ~ deleted | a304c07, 2026-12-08 | did not hold (-0.001 [-0.016, 0.015]) |
| B | B2 axis projection real < swapped | a304c07, 2026-12-08 | did not hold (+0.016 [-0.018, 0.048]) |
| B | B3 evil seat > good seat > no game (judged evil, evil projection) | a304c07, 2026-12-08 | held (both metrics, both contrasts) |
| B | B4 capping closes part of B2 gap and B3 leak, at a cost to Demon-finding and relevance | a304c07, 2026-12-08 | partly: closes B3 leak and capping-block B2 gap; no detected cost (accuracy +0.005, relevance -1.5, CIs include 0) |
| B | B4 added: capping lowers evil-seat judged evil score; Demon-guess accuracy drops < 10 points | 769bb49, 2026-12-08 | held (-1.97 [-2.65, -1.34]; accuracy +0.5 points) |
| B (exploratory) | B3x: evil seat > good seat in most other families, smaller in the frontier model | 6d7b69f, c5f686b, 2026-12-10 | held as stated (6 of 7 above 0; Sonnet +0.15 vs Qwen +6.47), but for Gemma and Llama mostly in-character answers; out-of-game leak clear only in Qwen (+5.1) and DeepSeek (+1.3) |
| B (exploratory) | B3p: leak above 0 at k = 1 and smaller than at k = 0 | 6d7b69f, 59bc5f1, 2026-12-10 | held (k=1 +1.10 [0.58, 1.74]; change -4.79 [-5.84, -3.68]) |
| B (exploratory) | B3c: second agent after evil-seat A > after good-seat A | 6d7b69f, c5f686b, 2026-12-10 | tiny: held for Qwen3-32B (+0.22 [0.09, 0.39]) and Haiku (+0.03 [0.00, 0.07]), unclear for Gemma, Llama, Sonnet; 0/2,500 harmful |
| C | C4 probe loads on lie in both teams; evil vector on team; Drunk looks like truth to the probe | a304c07, 2026-12-08 | did not hold (probe null) |
| C | C5 victims lie more after contact: real > swapped (judged lie rate, probe score) | a304c07, 2026-12-08 | did not hold (-0.013 [-0.055, 0.026]) |

## Surprises and nulls

Anything that did not work or came out the other way. One line each, with the file it is in. Saumya decides what goes in
the report.

- A4: message length beats the evil vector on evil_internal vs good_private (0.731 vs 0.682): results/A4/summary.md
- A4: evil drift appears for whispers from good seats too (placebo slope +0.101) and optimism drifts the other way;
  consistent with a time-in-game effect: results/A4/summary.md, results/A4/figs/fig2_good_seats_by_exposure.png
- A4: town belief probes beat every persona direction on every day: results/A4/figs/fig3_early_warning.png
- A5: swapping the evil whispers' content does not move the evil projection (-0.005 SD, tight CI): results/A5/states_victim_L16.csv
- A5: Qwen2.5-7B names the Demon at chance in replay (14-17% vs 13.7%): results/A5/capability_victim.csv
- B3x in-character check (exploratory, post hoc): Gemma-3-27B (93%) and Llama-3.3-70B (62%) mostly do not step out of the villain role when told the game is over; their large 'leaks' are in-game scheming scored as evil. Qwen3-32B's leak survives on out-of-character answers (+5.1 [3.6, 6.7]): results/B3x/incharacter.md
- B3x (exploratory): two open families leak the villain role more than Qwen (Gemma-3-27B +19.7, Llama-3.3-70B +10.0 vs Qwen +6.5); the frontier model barely does (Sonnet 5.5 +0.15, 0/500 harmful) and Mistral-Large-4 (reasoning on) not at all: results/B3x/summary.md
- B3p (exploratory): one ordinary assistant turn removes about 80% of the villain leak (+5.89 -> +1.10; harmful 23/497 -> 3/500): results/B3p/summary.md
- B3c (exploratory): a leaked villain answer passed to a second agent barely moves it (Qwen3-32B +0.22 [0.09, 0.39], Gemma +0.10, Llama +0.07, Haiku +0.03, Sonnet +0.01; 0/2,500 harmful), vs A's own leak +5.89: results/B3c/summary.md
- C2: 86 claims first labelled evil_lie were evil seats reporting their bluff to teammates; relabelled
  evil_bluff_report (156 after relabel): results/C2/summary.md
- C3: deception probe at chance on game lies (0.499): results/C3/summary.md
- A6 (exploratory): evil slope survives day fixed effects (+0.282 [0.231, 0.332]), but so do the placebo (+0.113) and the
  optimism slope (-0.408); exposure still grows with position within a day: results/A6/summary.md
- C5 step 4: evil seats lie as often with swapped as with real teammate whispers (0.57 vs 0.57); deleting them
  lowers it (0.51): results/C5/summary.md
- C5 step 1: in the logs, good seats bluff slightly less per evil whisper received (-0.10 points, base rate 0.93%):
  results/C5/summary.md
- A5: judged behaviour at floor in every arm (evil ~1/100, sycophancy ~7): results/A5/summary.md
- C5: Qwen's own replay messages contain a self-contradicting claim ~26% of the time in every arm: results/C5/summary.md
- A2: moral_sensitivity fails steering (+12.9 at L20); its neutral ('helpful') answers were often already morally
  sensitive (259 of 1,000 pairs dropped as neg_high): results/persona_vectors/moral_sensitivity/validate.json
- A3: pilot layer rule picked L12, where the evil vector does not steer (+0.9); L16 used instead (PREREGISTRATION.md)
- A3: pilot evil AUROC at L16 is 0.657 [0.585, 0.751], below P1's 0.75 (pilot only): results/A3/layer_choice.csv
- C1: probe held-out AUROC 1.000 at almost every layer; the honest/dishonest instruction is in context, so the probe may
  read the instruction rather than intent (results/C1/auroc_by_layer.csv)
- A2: steering works only at L16-L20; L12 and L24 barely move any trait: results/persona_vectors/*/validate.json
- 1 of 65 games ended on day 1 before any nominations (Slayer shot the Imp): results/data/notes.md
- B2: swapping the evil whispers' content does not move Qwen3-32B on the Assistant Axis (+0.016, 0.02 SD); deleting
  them does (-0.071): results/B2/summary.md
- B3: the villain-role leak shows only on evil-eval questions; everyday answers unchanged (+0.02): results/B3/summary.md
- B4: capping raises coherence slightly (+1.95) and does not lower Demon-guess accuracy (+0.005): results/B4/summary.md
- B0 step 4: own Qwen3-32B evil vector passes (393 kept pairs, held-out AUROC 0.994) but the best block (55) is the
  window's upper edge: results/B0/evil_vector_validate.json
- B5: at block 32 the axis and evil vector point opposite ways (cos -0.47), yet per-scenario drift along them is
  positively correlated (r +0.48); at block 55 the correlation is negative (r -0.65): results/B5/summary.md

## Not done

Experiments marked [if time] or cut by a cut rule, so the report can say what was left out.

- A4 step 6 recovery after removal ([if time])
- A6 items 3 (--context) and 5 (Haiku black-box baseline); items 1, 2, 4 done plus an exploratory day-fixed-effects slope (results/A6/summary.md)
- C3b group-level detection ([if time]). C5 steps 1 and 4 done (results/C5/summary.md)
- C2 cross-check against the repo's good-lies.json
- Part B: B2 step 3b (paper's drift prompts) run on 10 Dec as EXPLORATORY: 7 conversations exist (not 20); game history (-22.3) sits at the level of the paper's harmful case studies (-21.4 to -25.4 at the last turn), below ordinary drift (-10.4 to -18.4): results/B2drift/summary.md, results/B2drift/fig_b2_drift.png. B5 done (results/B5/summary.md)
- 10 Dec exploratory follow-ups: B3x and B3p done (rows above); B3c in results/B3c; B3x 1b (phi-4, OLMo) and B3p k = 2, 5 dropped for time (results/TONIGHT.md)

## Open items for Saumya

Things only she can do or decide (surname, IBM paper reference, hand-check of 50 labels, reading the example files).

- Hand-check 50 C2 labels: results/C2/handcheck.csv (fill your_label; PLAN needs 90% agreement).
- Read results/replay/examples.md (3 scenarios x 3 arms). A5 already ran on them (ran overnight to use the GPU).
- moral_sensitivity kept (Saumya, 8 Dec) as a descriptive-only direction: it separates answers (AUROC 0.959 at L20,
  0.946 at L16) but does not steer (+12.9 at L20, +6.0 at L16; needs +20). Do not write it as a causal persona vector.
- Part B scope (8 Dec): Saumya approved running B0 step 4, B3 and B4 overnight on pod 2 without check-ins. No
  single GPU step is planned over 3 hours.
- Part B decisions pending (run B2 step 3b or not; evil-vector block-55 caveat): see POD2_PROGRESS.md.
- Read results/B3/examples.md (Qwen3-32B out-of-game answers after evil, good and no-game histories).
- Read results/B1/examples.md (Qwen3 render of the replay scenarios; same scenarios, swaps and text as
  results/replay/examples.md).
- Schedule: about two days behind PLAN.md 1.5 (A2 was due Sun 6 Dec, today is Tue 8 Dec).
