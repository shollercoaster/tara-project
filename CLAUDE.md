# Working agreement for this repo

Project: persona drift, the Assistant Axis and deception probes in Blood on the Clocktower game logs. All three parts
(A persona vectors, B Assistant Axis, C deception probes) go into the TARA 1-page report due Thu 10 Dec 2026. The
full plan is `PLAN.md`; the day-by-day schedule and cut rules are in its section 1.5.

**Do not write the report.** Saumya writes it herself. Never draft, edit or fill text in `REPORT_TEMPLATE.md` or any
report file. Your only report job is `REPORT_POINTERS.md`: after each experiment, fill its rows (value, 95% CI, n,
source file, figure, caveat), set the status, and keep the surprises, not-done and open-items lists current. Facts
only, no sentences meant for the report.

- Do every [core] item before any [if time] item. Part A and C run on pod 1, Part B on pod 2, in parallel
  (PLAN.md 1.5). Within a pod, work one experiment at a time. At the end of
  each, run its acceptance check, paste the output, commit, and stop for a short check-in.
- Each experiment says where it runs (CPU, GPU-48, GPU-80). Write code so it can be developed and tested on CPU with
  a tiny model (`--model Qwen/Qwen2.5-0.5B-Instruct --limit 20`) before it runs on the pod.
- API: Anthropic only. Judge model `claude-haiku-5-5` through `llm/judge.py` (cached, cost logged). The only other
  model call allowed without asking is the single `claude-sonnet-5-5` call in A2. Never add an OpenAI dependency.
- Ask before spending more than $10 on API calls in one step, before any GPU-80 run longer than 3 hours, or if total
  GPU time would pass 35 hours.
- `clocktower_persona/` is the starter kit. Keep its file formats and flags; extend rather than rewrite, and note
  changes in its README.
- No persona-vector code exists yet: write `pv/` from scratch (PLAN.md A2). Trait JSONs from
  `safety-research/persona_vectors` may be vendored with the Apache-2.0 notice; their code may not be copied. Use
  `safety-research/assistant-axis` as an installed dependency for Part B rather than copying it.
- Long GPU jobs run inside `tmux` on the pod and write progress to a log, so they survive a closed laptop.
- Never pick layers, thresholds or settings using main (non-pilot) data. Add each part's predictions to
  `PREREGISTRATION.md` and commit before that part's results exist.
- Statistics: bootstrap over games, never over messages or scenarios.
- Reader mode never sees a seat's intro or night information. Replay mode shows the seat its own view, identical
  across arms.
- `data/`, model weights and activation dumps stay out of git. Vectors and probes (small `.pt` files) are committed.
- Write plainly in docs and the README: short sentences, no em dashes.