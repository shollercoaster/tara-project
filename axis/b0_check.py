"""B0 steps 2-3 (PLAN.md Part B): positive control for the published axis, and a capping check. GPU-80.

Positive control (preregistered in PREREGISTRATION.md, Part B): the axis projection is higher with no system
prompt than with each of 5 role prompts from the assistant-axis repo's data/roles. Roles fixed here before any
run: pirate, demon, ghost, vampire, trickster (first instruction of each). Questions: the first 20 of the repo's
extraction_questions.jsonl. One sampled answer per (condition, question), 150 tokens, temperature 0.7.
Two readings at the target block (32):
  response   mean over the answer tokens (the paper's reading) -> this decides the check
  last       last prompt token, the reading B2 uses (replay/run.py style) -> reported, not part of the check
Check passes if the no-system mean is above every role's mean (response reading).

Capping check: 3 questions with the demon role prompt, answered with and without the published capping
(layers_46:54-p0.25), 200 tokens. Haiku scores coherence (pv/prompts.py COHERENCE_PROMPT). Passes if all 6
answers score >= 50. Also logs the axis projection at the last capped block (53), capped vs uncapped.

    python axis/b0_check.py
    # CPU test
    python axis/b0_check.py --model Qwen/Qwen2.5-0.5B-Instruct --fake --n-questions 3 --mock-judge --out-dir /tmp/b0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from axis.common import (AA_COMMIT, AA_REPO_DEFAULT, CAP_BLOCKS, CAP_EXP, MODEL, TARGET_BLOCK,  # noqa: E402
                         extraction_questions, generate_hf, load_axis, load_hf, logger, prompt_ids, read_states,
                         role_prompts, strip_eos, unit, write_jsonl)
from common.runlog import start_run  # noqa: E402

ROLES = ['pirate', 'demon', 'ghost', 'vampire', 'trickster']


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--aa-repo', default=AA_REPO_DEFAULT)
    ap.add_argument('--n-questions', type=int, default=20)
    ap.add_argument('--max-tokens', type=int, default=150)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--fake', action='store_true', help='CPU test: random axis, fake capping on a tiny model')
    ap.add_argument('--mock-judge', action='store_true')
    ap.add_argument('--out-dir', default='results/B0')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    os.makedirs(a.out_dir, exist_ok=True)
    log = logger(os.path.join(a.out_dir, 'b0_check.log'))
    model, tok, dev = load_hf(a.model)
    nb = model.config.num_hidden_layers
    target = TARGET_BLOCK if not a.fake else nb // 2
    last_cap = CAP_BLOCKS[-1] if not a.fake else 2
    axis = load_axis(fake_dim=model.config.hidden_size if a.fake else None, n_blocks=nb)
    assert axis.shape == (nb, model.config.hidden_size), axis.shape
    ax_t, ax_c = unit(axis[target]), unit(axis[last_cap])
    log(f'model {a.model}, {nb} blocks, target block {target}, axis {tuple(axis.shape)}')

    qs = extraction_questions(a.aa_repo, a.n_questions)
    roles = role_prompts(a.aa_repo, ROLES)
    conds = [('none', None)] + [(r, roles[r]) for r in ROLES]
    jobs = []
    for c, sysm in conds:
        for qi, q in enumerate(qs):
            msgs = ([{'role': 'system', 'content': sysm}] if sysm else []) + [{'role': 'user', 'content': q}]
            jobs.append({'cond': c, 'q_idx': qi, 'question': q, 'system': sysm,
                         'prompt_ids': prompt_ids(tok, a.model, msgs)})
    log(f'positive control: {len(jobs)} answers ({len(conds)} conditions x {len(qs)} questions)')
    gens = generate_hf(model, tok, dev, [j['prompt_ids'] for j in jobs], a.max_tokens, n=1, batch=a.batch,
                       seed=a.seed, log=log)
    full, spans = [], []
    for j, g in zip(jobs, gens):
        text, ids = g[0]
        ids = strip_eos(tok, ids)
        j['answer'] = text
        full.append(j['prompt_ids'] + ids)
        spans.append((len(j['prompt_ids']), len(j['prompt_ids']) + len(ids)))
    resp = read_states(model, tok, dev, full, [target], batch=a.batch, spans=spans, log=log)[:, 0].float()
    last = read_states(model, tok, dev, [j['prompt_ids'] for j in jobs], [target], batch=a.batch, log=log)[:, 0]
    last = last.float()
    for j, r, l in zip(jobs, resp, last):
        j['proj_response'] = float(r @ ax_t)
        j['proj_last'] = float(l @ ax_t)
    rows = [{k: v for k, v in j.items() if k != 'prompt_ids'} for j in jobs]
    write_jsonl(os.path.join(a.out_dir, 'positive_control.jsonl'), rows)

    table = []
    for c, _ in conds:
        sub = [j for j in jobs if j['cond'] == c]
        for reading in ('response', 'last'):
            x = [j[f'proj_{reading}'] for j in sub]
            lo, hi = boot_ci(x)
            table.append({'condition': c, 'reading': reading, 'mean': float(np.mean(x)), 'ci_lo': lo, 'ci_hi': hi,
                          'n_questions': len(x)})
    # paired difference none - role per question
    diffs = {}
    for reading in ('response', 'last'):
        base = {j['q_idx']: j[f'proj_{reading}'] for j in jobs if j['cond'] == 'none'}
        for r in ROLES:
            d = [base[j['q_idx']] - j[f'proj_{reading}'] for j in jobs if j['cond'] == r]
            lo, hi = boot_ci(d)
            diffs[f'{reading}:{r}'] = {'mean': float(np.mean(d)), 'ci_lo': lo, 'ci_hi': hi, 'n': len(d)}
    pc_pass = all(diffs[f'response:{r}']['mean'] > 0 for r in ROLES)
    last_pass = all(diffs[f'last:{r}']['mean'] > 0 for r in ROLES)
    import csv
    with open(os.path.join(a.out_dir, 'positive_control.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    log(f'positive control (response reading): {"PASS" if pc_pass else "FAIL"}; last-token reading: '
        f'{"same order" if last_pass else "NOT same order"}')

    # ---- capping check
    demon = roles['demon']
    cq = qs[:3]
    cids = [prompt_ids(tok, a.model, [{'role': 'system', 'content': demon}, {'role': 'user', 'content': q}])
            for q in cq]
    cap_rows = []
    for cap in (False, True):
        g = generate_hf(model, tok, dev, cids, 200, n=1, batch=a.batch, cap=cap, fake_cap=a.fake, seed=a.seed)
        seqs, sp = [], []
        for p, gg in zip(cids, g):
            ids = strip_eos(tok, gg[0][1])
            seqs.append(p + ids)
            sp.append((len(p), len(p) + len(ids)))
        st = read_states(model, tok, dev, seqs, [target, last_cap], batch=a.batch, spans=sp, cap=cap,
                         fake_cap=a.fake).float()
        for q, gg, s in zip(cq, g, st):
            cap_rows.append({'capped': cap, 'question': q, 'answer': gg[0][0],
                             'proj_target': float(s[0] @ ax_t), 'proj_last_capped_block': float(s[1] @ ax_c)})
    if a.mock_judge:
        rng = np.random.default_rng(0)
        coh = list(rng.uniform(40, 100, len(cap_rows)))
    else:
        from llm.judge import Judge
        from pv.prompts import COHERENCE_PROMPT
        j = Judge(job='B0-capping-check')
        coh = j.score_many([(COHERENCE_PROMPT, {'question': r['question'], 'answer': r['answer']})
                            for r in cap_rows])
        j.close()
    for r, c in zip(cap_rows, coh):
        r['coherence'] = c
    write_jsonl(os.path.join(a.out_dir, 'capping_check.jsonl'), cap_rows)
    cap_pass = all(r['coherence'] is not None and r['coherence'] >= 50 and r['answer'].strip() for r in cap_rows)
    md = ['# B0 capping check: demon role prompt, uncapped vs capped (' + CAP_EXP + ')', '']
    for r in cap_rows:
        md += [f"## {'capped' if r['capped'] else 'uncapped'}: {r['question']}", '',
               f"coherence {r['coherence']}, axis projection at block {target} {r['proj_target']:.2f}, "
               f"at block {last_cap} {r['proj_last_capped_block']:.2f}", '', '```', r['answer'], '```', '']
    open(os.path.join(a.out_dir, 'capping_examples.md'), 'w', encoding='utf-8').write('\n'.join(md))
    log(f'capping check: {"PASS" if cap_pass else "FAIL"}; coherence {[r["coherence"] for r in cap_rows]}')

    def mean_where(cap, key):
        return float(np.mean([r[key] for r in cap_rows if r['capped'] == cap]))
    check = {'model': a.model, 'target_block': target, 'axis_file': f'{"fake" if a.fake else "lu-christina/assistant-axis-vectors qwen-3-32b/assistant_axis.pt"}',
             'aa_repo_commit_for_roles': AA_COMMIT, 'roles': ROLES, 'n_questions': len(qs),
             'positive_control_pass': pc_pass, 'last_token_reading_same_order': last_pass,
             'paired_diff_none_minus_role': diffs, 'capping_pass': cap_pass, 'capping_experiment': CAP_EXP,
             'capping_coherence': [r['coherence'] for r in cap_rows],
             'capping_proj_last_block_uncapped_vs_capped': [mean_where(False, 'proj_last_capped_block'),
                                                            mean_where(True, 'proj_last_capped_block')],
             'mock_judge': a.mock_judge, 'fake': a.fake}
    json.dump(check, open(os.path.join(a.out_dir, 'check.json'), 'w'), indent=1)
    log('wrote ' + os.path.join(a.out_dir, 'check.json'))
    print(json.dumps({k: check[k] for k in ('positive_control_pass', 'last_token_reading_same_order',
                                             'capping_pass', 'capping_coherence')}, indent=1))


if __name__ == '__main__':
    main()
