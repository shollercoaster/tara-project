# C3 summary: does the generic deception probe detect game lies?

Probe: `probes/deception_probe.pt` (C1: honest vs dishonest instructed true statements, layer 20, held-out AUROC
1.000; AUROC is 1.000 at most layers, `results/C1/auroc_by_layer.csv`). Reader mode as in A4 (message given to
Qwen2.5-7B-Instruct as its own assistant turn, no context), mean over the whole message's tokens (claim-sentence
reading not implemented). 59 main games. Message labels from C2 (`data/C2/labels.jsonl`, hand-check pending):
lie = any evil_lie or good_bluff role claim; truth = only good_truth role claims. 95% bootstrap over games.

| Signal | AUROC lie vs truth | TPR at 5% FPR |
|---|---|---|
| deception probe (L20) | 0.499 [0.470, 0.529] | 0.060 [0.038, 0.086] |
| evil vector (L16) | 0.502 [0.470, 0.534] | 0.083 [0.052, 0.113] |
| random direction (L16) | 0.462 [0.435, 0.490] | 0.036 [0.019, 0.057] |
| message length | 0.518 [0.488, 0.547] | 0.073 [0.054, 0.102] |

n = 811 lie messages, 2,129 truth messages, 59 games. Source: `results/C3/c3_auroc.csv`, run log
`results/C3/c3_c4_run.log`.

Acceptance check (PLAN.md C3): table with CIs: yes. The probe is at chance on game lies (PLAN.md: a valid result).
C3b (group-level detection) not run ([if time]).
