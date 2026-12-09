# Pod 2 progress (Part B, Assistant Axis, Qwen3-32B)

Status as of Wed 9 Dec 2026. Pod 2 session closed. Every Part B item in PLAN.md has run except B2 step 3b.
Numbers live in `results/B*/summary.md` and `REPORT_POINTERS.md`. This file says what ran, what is open, and where
the next session starts.

## What ran

| Item | Status | Main output |
|---|---|---|
| B1 replay scenarios rendered for Qwen3 | done. Same 450 scenarios, swaps and text as pod 1's A5 set | `results/B1/examples.md` |
| B0 positive control and capping check | passed | `results/B0/check.json`, `results/B0/capping_examples.md` |
| B0 step 4, Qwen3-32B evil vector | passed: 393 kept pairs, held-out AUROC 0.994 at block 55 | `persona_vectors/Qwen3-32B/`, `results/B0/evil_vector_validate.json` |
| B2 axis drift, real vs swapped | done. Prediction did not hold (+0.016 [-0.018, 0.048]) | `results/B2/summary.md`, `results/B2/fig_b2_axis_by_arm.png` |
| B3 leak after the villain role | done. Prediction held (evil - good +3.25 [2.75, 3.76]) | `results/B3/summary.md`, `results/B3/examples.md` |
| B4 capping, safety and cost | done. Leak halved, no detected cost | `results/B4/summary.md` |
| B5 axis vs evil vector [if time] | done | `results/B5/summary.md` |
| B2 step 3b, paper's drift prompts [if time] | not run | |

Preregistration: Part B settings and the added B4 prediction are in `PREREGISTRATION.md`, under Changes, 8 Dec
(commit 769bb49). They were committed before any B0 step 4 to B4 output existed. Prediction outcomes are in
`REPORT_POINTERS.md`.

Resources used by pod 2: about 5 GPU hours (one H100 80 GB), about $0.56 of Haiku judging. No step needed a check-in
under the CLAUDE.md limits.

## Code (all in git)

- `axis/common.py`: shared loading, block-output readers, capping, generation (transformers and vLLM).
- `axis/b0_check.py`, `axis/b0_evil.py`: B0 and B0 step 4. `b0_evil.py` wraps `pv/` because `pv/` does not turn off
  Qwen3 thinking and would run out of memory at 32B.
- `axis/b2_states.py`, `axis/b2_analyze.py`: B2, plus the state part of B4.
- `axis/b3_leak.py`, `axis/b3_analyze.py`: B3.
- `axis/b4_capping.py`, `axis/b4_analyze.py`: B4.
- `axis/b5_analyze.py`: B5 (CPU, reads the saved B2 states).
- `axis/stats.py`: game-level bootstrap and verdicts. `axis/prompts.py`: B4 judge prompts.
- `scripts/run_b_overnight.sh`: the whole GPU chain. It skips steps that already succeeded.
- `tests/test_axis.py`: 5 tests. The full suite (17 tests) passes on CPU.

## Open items for Saumya (reading and decisions)

1. Read `results/B1/examples.md` (about 10 minutes) and `results/B3/examples.md`.
2. Decide whether to run B2 step 3b, the paper's drift-inducing prompts. It is [if time]. It needs the GPU (estimate
   about 1 hour) and a short prereg entry first. PLAN.md says new runs stop Wed 9 Dec 6 pm, so after that the answer
   is no by default.
3. The evil vector's best block (55) is the upper edge of the preregistered window (27 to 55). It was used as
   preregistered. Decide whether the report mentions this as a caveat. No rerun is needed either way.
4. B5 sign puzzle: at block 32 the axis and the evil vector point opposite ways (cos -0.47), but drift along them is
   positively correlated (r +0.48). At block 55 the correlation is negative. Listed under Surprises in
   `REPORT_POINTERS.md`. Nothing to run unless you want it looked into.

## Where the next session starts

1. `git pull --rebase`. Read this file, then the Part B rows, Surprises and Open items in `REPORT_POINTERS.md`.
2. Ask Saumya for her answers to the open items above. Then:
   - If B2 step 3b is approved and it is before the run cut-off: add a dated Changes entry to `PREREGISTRATION.md`
     (prompt source, reading, prediction) and commit it. Write `axis/b2_drift.py` on the pattern of
     `axis/b2_states.py` (last-token reading at block 32, same reference points). Test it on CPU with
     `--model Qwen/Qwen2.5-0.5B-Instruct --limit 20`, then run it in tmux with a log.
   - If not: Part B is closed. The only remaining job is updating `REPORT_POINTERS.md` if her reading turns up
     problems in the examples.
3. Do not write report text. `REPORT_POINTERS.md` only.

## Pod setup, if a fresh pod is needed

- Use `.venv` (torch 2.14, transformers 5.25, vLLM 0.35, `assistant-axis` from GitHub). System pip cannot
  install into the base Python here (a Debian PyJWT blocks it), so recreate `.venv` on a new pod.
- `HF_HOME=/workspace/hf` holds the Qwen3-32B weights and the published axis files.
- Copy the weights to `/dev/shm/Qwen3-32B` and set `QWEN3_PATH` to that path. `run_b_overnight.sh` does both. The
  copy is lost when the pod restarts.
- Set `VLLM_WORKER_MULTIPROC_METHOD=spawn` for vLLM steps.
- The assistant-axis repo has no LICENSE, so its role and question data is read at run time from a clone at
  `/workspace/ext/assistant-axis` (commit a989619), not vendored.
- Large files are in `data/B2`, `data/B3`, `data/B4` and `data/pv/Qwen3-32B` and stay out of git: saved states about 1.3 GB,
  plus the generations and judgements. B5 and any reanalysis need `data/B2`.
