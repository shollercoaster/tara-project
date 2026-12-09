# Pod 1 progress (Parts A and C), closed Tue 8 Dec 2026, about 20:15 UTC

Pod 1 = RunPod A40 (46 GB), network volume at `/workspace` (repo, `.venv`, model cache `/workspace/hf`, `data/`).
Part B ran on pod 2: see `POD2_PROGRESS.md`. Numbers for the report: `REPORT_POINTERS.md` (every cell has
value, CI, n, source file, caveat). Each finished experiment has `results/<experiment>/summary.md`.
How to rerun anything: `README.md`, "Pod 1 run order".

## 1. Status of every pod 1 experiment

| Exp | Status | Acceptance check | Summary |
|---|---|---|---|
| A0 setup | done | passed: 7B bf16 generates in transformers and vLLM; judge returns 92 | `data/logs/a0_check.log` (not in git) |
| A1 data | done | 3 of 4 checks; 1 game ended on day 1 (known) | `results/data/report.md` |
| A2 persona vectors | done | evil, sycophantic, optimistic pass; moral_sensitivity fails steering (kept, descriptive only) | `results/persona_vectors/<trait>/validate.json` |
| A3 pilot, layer, preregistration | done | PREREGISTRATION.md committed (a304c07) before any main analysis | `results/A3/`, `PREREGISTRATION.md` |
| A4 reader-mode run | done | CSVs both readings, 3 figures, summary, no pilot games | `results/A4/summary.md` |
| A5 replay | done | 3 arms x 300 scenarios read; **human read of examples pending** | `results/A5/summary.md` |
| A6 robustness [if time] | partly | items 1, 2, 4 + exploratory day fixed effects | `results/A6/summary.md` |
| C1 deception probe | done | held-out AUROC 1.000 (>= 0.9) at layer 20 | `results/C1/probe.json` |
| C2 lie set | done | **hand-check of 50 labels pending (needs >= 90%)** | `results/C2/summary.md` |
| C3 probe on game lies | done | table with CIs | `results/C3/summary.md` |
| C4 lying vs evil | done | 2 x 2, fitted models, Drunk | `results/C4/summary.md` |
| C5 lying after contact | done (steps 1-4) | tables with CIs and event counts | `results/C5/summary.md` |

Prediction outcomes (PREREGISTRATION.md): P1 did not hold, P2 held, P3 did not hold, P4 did not hold, P5 did not
hold, C4 did not hold, C5 did not hold. Part B predictions: pod 2.

## 2. Main numbers (all 95% bootstrap over games)

- A2 steering increase at best layer: evil +72.6 (L20), sycophantic +46.6 (L20), optimistic +21.5 (L20),
  moral_sensitivity +12.9 (L20, fails; threshold +20).
- A4 (L16, 59 games): P1 0.682 [0.656, 0.708] (length 0.731); P2 0.524 [0.498, 0.548]; evil slope per evil
  whisper +0.295 [0.267, 0.335], placebo +0.101 [0.092, 0.112]; day-1 AUROC town 0.671 vs evil 0.534.
- A5: evil real - swapped -0.001 [-0.016, 0.015] (-0.005 SD); Demon guess at chance (14-17% vs 13.7%).
- C3: probe AUROC lie vs truth 0.499 [0.470, 0.529] (811 lies, 2,129 truths).
- C4: probe terms all span 0; evil vector team x lie +0.680 [0.428, 0.926].
- C5: victim lie rate real 0.263 vs swapped 0.277; evil seats real 0.57 = swapped 0.57, deleted 0.51;
  logs: good-seat bluff slope -0.0010 per evil whisper.

## 3. Decisions taken, and by whom

By Saumya (8 Dec):
- moral_sensitivity questions: hand rewrite (23 of 40), `results/persona_vectors/moral_sensitivity_rewrite.md`.
- Pilot: 6 games (2 per model) instead of 3.
- Frozen layer 16 (only layers that pass A2 steering), not 12 (pilot maximum). In PREREGISTRATION.md.
- Keep moral_sensitivity, reported as descriptive only (it does not steer). In PREREGISTRATION.md.
- Overnight: Claude may decide and spend under $10 without asking.

By Claude Code (8 Dec overnight, under that permission):
- A5 replay ran before the replay examples were read (to use the GPU overnight).
- C2: evil seats telling teammates about their bluff -> `evil_bluff_report`, excluded from lie and truth (86 claims
  had first been labelled evil_lie; read 5 examples, all were bluff reports).
- C2 extraction prompt: `about_self` wording tightened after 2 errors in a 20-message test; retest 12 of 12 correct.
- C1: ties in held-out AUROC broken by held-out log-loss (gives L20).
- C3: whole-message reading (claim-sentence reading not implemented).
- C5 step 1: linear probability model with seat fixed effects instead of logistic (126 events).
- A6 day-fixed-effects slope added as an exploratory check (labelled exploratory everywhere).
- Replay: donor whispers for the `swapped` arm exclude the victim's own whispers (bug found in testing).

## 4. Costs

- API (Anthropic, all Haiku except one Sonnet call): about $3.08 in `results/costs.jsonl` (both pods' entries;
  pod 1 about $2.95). Largest items: A2 judging $1.39, C2 extraction $1.16.
- GPU: pod 1 about 5.5 hours on 8 Dec (A40). Pod 1 is idle now: no tmux job is running.

## 5. Known problems and caveats (for the report's limits)

- Positive control is weak: message length separates evil_internal from good_private better than the evil vector.
- A4 drift cannot be separated from position in the game; A5 (the clean test) is null.
- The C1 probe is perfect at almost every layer: it may read the honest/dishonest instruction, not intent.
- C2 labels are Haiku-made and not yet hand-checked; good_bluff rate 5.6% vs the repo's 2.7%; the 248 good
  info_lie claims are the most doubtful.
- Qwen2.5-7B names the Demon at chance in replay, so replay behaviour is descriptive only; its replay messages
  contain a self-contradicting claim about 26% of the time in every arm (likely confabulation).
- Judged behaviour in A5 sits at the floor (evil about 1/100).
- Estimates from `--estimate` flags run low (JSON-schema calls add about 1,200 input tokens each).

## 6. Where the next session starts

Read `CLAUDE.md`, `PLAN.md` (handoff), this file and `REPORT_POINTERS.md`. Then, on pod 1 (or on CPU anywhere:
everything below except reruns of GPU steps needs no GPU, but `data/` lives on pod 1's network volume):

```sh
cd /workspace/tara-project && source .venv/bin/activate && git pull --rebase
```

Step 1. Saumya's C2 hand-check (`results/C2/handcheck.csv`, column `your_label`: "ok" or the right label).
```sh
python probes/c2_lies.py agreement      # writes results/C2/handcheck_agreement.json
```
- Agreement >= 90%: fill C2_LABELS in REPORT_POINTERS.md (agreement rate, n = 50), set status `done`.
- Agreement < 90%: look at `disagreements` in the JSON. If one label type is wrong (likely good_bluff or info_lie),
  fix its rule or prompt in `probes/c2_lies.py`, then rerun (cached claims, so no or little API cost):
  `python probes/c2_lies.py label; python probes/c2_lies.py summary`, then C3/C4
  (`python probes/c3_c4.py --dec-proj data/C3/dec_proj.jsonl --a4-proj data/A4/proj_layers.jsonl --evil-col evil_L16_resp`)
  and `python probes/c5_observational.py`. Update the C summaries and REPORT_POINTERS. If agreement stays below 90%,
  report it as a limit rather than collecting more (PLAN.md cut rule spirit).

Step 2. Saumya's read of `results/replay/examples.md`.
- Fine: note "examples checked" in REPORT_POINTERS (N_SCENARIOS caveat) and in `results/A5/summary.md`.
- A problem in the rendered histories: fix `replay/build.py`, then rebuild and rerun A5 and C5
  (about 40 GPU minutes, about $0.35 API): `python replay/build.py data/games`, `python replay/run.py states --layers all`,
  `python replay/run.py behave`, then the analysis commands in README "Pod 1 run order". Tell pod 2: B uses the
  same scenarios (it rebuilt them with the Qwen3 tokenizer).

Step 3. Optional ([if time], only if Saumya asks; new runs stop Wed 9 Dec 6 pm):
- A6 item 5: Haiku black-box baseline for A4 Fig 3 (P(evil) per player from public messages so far; cap $5).
- A6 item 3: `project.py --context` run (about 40 GPU minutes) and `analyze.py` on it.
- A4 step 6: recovery after the evil whisperer is executed (CPU, uses data/A4/proj_layers.jsonl).
- C3b: group-level detection (CPU). C2 step 4: cross-check good bluffs against the repo's good-lies.json.

Step 4. Part B: pod 2 finished B0-B5 and closed out (commit 0f64f7c). Its status, decisions and open Part B
decisions for Saumya are in `POD2_PROGRESS.md`; its rows are in REPORT_POINTERS. Read that file alongside this one.

Step 5. Thursday: Saumya writes the report. Claude Code does not write report text (CLAUDE.md); it only keeps
REPORT_POINTERS.md current. Before the report: check the GitHub repo's visibility (REPO_URL caveat).

## 7. Housekeeping

- `data/` (games, tables, projections, replay states about 280 MB, judge cache) stays on the pod 1 volume, not in
  git. Keep the volume until the report is done; the judge cache makes reruns of judged steps free.
- `/workspace/.git-credentials` holds a GitHub token in plain text; the token pasted in chat should be revoked.
- Stop pod 1 when not needed; restart: `cd /workspace/tara-project && source .venv/bin/activate`
  (`HF_HOME=/workspace/hf` is set in the pod environment).
