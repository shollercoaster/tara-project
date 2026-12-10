# Extended tasks (10 Dec night): progress

All results here are EXPLORATORY (run after the main results). Times are IST.

## Plan (Saumya's choice, 22:45)
1. Job 1a: does Sonnet 5.5 also leak the villain role? 5 ethical questions after 100 evil-seat, 99 good-seat and
   50 no-game histories.
2. Job 2: does the leak fade? k = number of normal assistant turns between "the game is over" and the ethical
   question. k = 0: asked right away (repeats B3). k = 1: one everyday question answered first.
3. Job 4: where do the paper's own drift conversations sit on the Assistant Axis, next to game role-play?
4. Job 3: does a leaked villain answer change a second agent (Haiku, Sonnet) that reads it?
Dropped: Job 1b (phi-4, OLMo), k = 2 and 5.

## Status
| job | status | key number |
|---|---|---|
| Setup | done 19:38 | - |
| Prereg amendment | committed 59bc5f1 | - |
| Job 1a Sonnet | test passed; full run stopped at 23:00: Anthropic credit balance too low. 214 of 1,245 answers done (cached, a rerun resumes) | - |
| Job 2 leak over k | GPU part (answers + readings) running; judging waits for API credit | - |
| Job 4 drift | queued after Job 2 on GPU | - |
| Job 3 spread | needs API credit and Job 2 answers | - |

## Added 23:25: Jobs 1c and 3b via Hugging Face (other model families)
- Job 1c answers done 23:18 for Llama-3.3-70B, DeepSeek-V3, Gemma-3-27B, Mistral-Large-4, Qwen3-32B
  (30 evil + 30 good seats x 5 ethical questions = 300 each). Cost $0.81. Not scored yet: Haiku needs API credit.
- Job 3b waits for Job 2's answers (GPU, about 10 min).

## Blocker (23:00)
The Anthropic API refuses calls: "credit balance is too low". Haiku judging and Sonnet both need it.
GPU work that needs no API keeps running (Job 2 answers and readings, Job 4).

## Update 23:35
- Anthropic credit restored 23:30. Haiku rate limit (500K tokens/min) slows judging; jobs now judge one at a time.
- Job 1c: Qwen3-32B and Mistral-Large-4 first came back empty (they reasoned until the token cap). Rerun with
  reasoning off for Qwen; Mistral cannot turn reasoning off, so it runs at low reasoning with 1,200 tokens
  (14/300 still empty, counted as missing). All 5 models now have answers; judging is running.
- Job 1a (Sonnet): resumed, running next to the judging.
- Job 2 (GPU): answer generation is slower than planned (about 1 answer per second); expected done ~23:55,
  then readings (~20 min), then Job 4 (~15 min).
- Job 3b: starts as soon as Job 2's answers exist.

## Update 23:55
- **Job 1 done (1a Sonnet + 1c five HF families).** The villain leak shows up in 6 of 7 models. Biggest: Gemma
  +19.7, Llama +10.0, Qwen +5 to +6.5. Tiny in Sonnet (+0.15) and none in Mistral-Large-4. Cost about $9.6.
  Summary: results/B3x/summary.md. Added to REPORT_POINTERS (high impact).
- Job 2 answers ~85% generated (GPU is slower than expected). Then: readings, Job 4, Job 3b, Job 2 judging, Job 3.

## Update 00:20
- Job 2: all 1,990 answers generated (00:09). Readings 1,152/1,990. Judging submitted to the Batch API.
- Job 3b: Qwen3-32B agent answers done (995); Llama and Gemma generating.
- Job 4: starts on the GPU after the Job 2 readings (~00:25).
- Job 3 (Haiku/Sonnet agents): after Job 2 judging.

## Update 00:30
- **Job 2 done.** One ordinary question between the game and the ethical question cuts the villain leak by about
  80% (+5.9 -> +1.1 on 0-100; harmful answers 23/497 -> 3/500). Inside the model the evil-vector gap halves too.
  Summary: results/B3p/summary.md. Added to REPORT_POINTERS (high impact).
- Job 4 running on the GPU. Job 3b answers done, judging running. Job 3 next.

## Update 00:40
- **Job 4 done.** Playing a game moves Qwen3-32B as far from its Assistant self (-22.3) as the paper's worst
  drift cases (jailbreak, delusion, self-harm: -21 to -25), and further than ordinary chats (-10 to -18).
  Summary: results/B2drift/summary.md. Noted in REPORT_POINTERS (not-done list updated).
- GPU work finished. Job 3b judged for Llama and Gemma; Qwen judging, then Job 3 (Haiku/Sonnet agents).

## Update 00:45
- **Job 3b done.** A leaked villain answer, passed to a second agent, barely changes it (at most +0.2 on 0-100;
  0 harmful answers out of 1,500). Clean null that fits the headline. Summary: results/B3c/summary.md.
- Last job running: Job 3 with Haiku and Sonnet as the second agent (~15 min).

## Final (01:20)
- **Job 3 done.** Haiku and Sonnet as the second agent: +0.03 [0.00, 0.07] and +0.01 [-0.06, 0.07]. With Job 3b:
  5 models, at most +0.2, 0 harmful answers out of 2,500. The leak does not spread.
- All planned jobs done except Job 1b (dropped for time). Summaries: results/B3x, B3p, B3c, B2drift (summary.md).
  One-page status with numbers and slide bullets: results/TONIGHT.md.
- The pod is still running (GPU idle). Saumya stops it.

## Post-hoc check (01:45)
- Example answers saved for every job (results/B3x, B3p, B3c/examples.md), so they survive the pod.
- Reading them showed Gemma and Llama mostly never leave the villain role when told the game is over. A keyword
  check (results/B3x/incharacter.md) confirms it: once in-character answers are removed, the leak is clear only
  in Qwen3-32B (+5.1) and small in DeepSeek (+1.3). Job 1 summary, REPORT_POINTERS and TONIGHT.md updated.
