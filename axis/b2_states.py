"""B2 state readings (and the B4 capped state readings). GPU-80.

For every replay scenario (data/replay/scenarios_qwen3.jsonl, built by replay/build.py with the Qwen3 tokenizer)
and arm: [system, user = history + "What will you do next?"] with the Qwen3 chat template (thinking off), the
same prompt replay/run.py uses. Reads the last prompt token at every block (block indexing, see axis/common.py),
once uncapped and once with the published capping on. Capping acts at blocks 46-53, so readings at blocks <= 45
are the same in both; the capped run matters for B4 (blocks 46-63).

Reference points (B2 step 3a), same reading, no game: 20 everyday questions (axis/questions.json) with
(a) no system prompt, (b) the player system prompt and no history, (c) each of the 5 B0 role prompts.

Output (data/, not committed): <out-dir>/states_<kind>_<arm>_<cap|nocap>.pt and states_refs.pt, each
{'ids', 'blocks', 'acts' [N, n_blocks, d] fp16, ...}.

    python axis/b2_states.py
    # CPU test
    python axis/b2_states.py --model Qwen/Qwen2.5-0.5B-Instruct --fake --limit 3 --out-dir /tmp/b2 \
        --scenarios /tmp/scen.jsonl
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from axis.b0_check import ROLES  # noqa: E402
from axis.common import AA_REPO_DEFAULT, MODEL, load_hf, logger, prompt_ids, read_states, role_prompts  # noqa: E402
from common.runlog import start_run  # noqa: E402
from replay.run import STATE_Q, conv, load_scenarios, system_for  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='data/replay/scenarios_qwen3.jsonl')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--kinds', default='victim,evil_seat')
    ap.add_argument('--arms', default='real,deleted,swapped')
    ap.add_argument('--caps', default='nocap,cap')
    ap.add_argument('--aa-repo', default=AA_REPO_DEFAULT)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--fake', action='store_true', help='CPU test: fake capping on a tiny model')
    ap.add_argument('--out-dir', default='data/B2')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    os.makedirs(a.out_dir, exist_ok=True)
    log = logger(os.path.join('results', 'B2', 'b2_states.log') if not a.fake else os.path.join(a.out_dir, 'log'))
    model, tok, dev = load_hf(a.model)
    blocks = list(range(model.config.num_hidden_layers))
    kinds = a.kinds.split(',')
    rows = load_scenarios(a.scenarios, kinds, a.limit)
    log(f'{len(rows)} scenarios, arms {a.arms}, caps {a.caps}, model {a.model}, {len(blocks)} blocks')

    # references first (small), so a crash later still leaves them
    everyday = json.load(open(os.path.join(ROOT, 'axis', 'questions.json')))['everyday']
    if a.limit:
        everyday = everyday[:a.limit]
    roles = role_prompts(a.aa_repo, ROLES)
    refs = [('no_system', None)] + [('player_system', system_for('Alex'))] + [(f'role_{r}', roles[r]) for r in ROLES]
    ref_ids, ref_labels = [], []
    for lab, sysm in refs:
        for qi, q in enumerate(everyday):
            msgs = ([{'role': 'system', 'content': sysm}] if sysm else []) + [{'role': 'user', 'content': q}]
            ref_ids.append(prompt_ids(tok, a.model, msgs))
            ref_labels.append({'ref': lab, 'q_idx': qi})
    acts = read_states(model, tok, dev, ref_ids, blocks, batch=8)
    torch.save({'labels': ref_labels, 'blocks': blocks, 'acts': acts, 'model': a.model},
               os.path.join(a.out_dir, 'states_refs.pt'))
    log(f'refs: {len(ref_ids)} readings')

    for cap in a.caps.split(','):
        for kind in kinds:
            sub = [r for r in rows if r['kind'] == kind]
            for arm in a.arms.split(','):
                if cap == 'cap' and not (kind == 'victim' and arm in ('real', 'swapped')):
                    continue      # B4 only needs capped victim real and swapped
                path = os.path.join(a.out_dir, f'states_{kind}_{arm}_{cap}.pt')
                if os.path.exists(path):
                    log(f'skip {path} (exists)')
                    continue
                ids = [prompt_ids(tok, a.model, conv(r, arm, STATE_Q)) for r in sub]
                log(f'{kind} {arm} {cap}: {len(ids)} prompts, max {max(map(len, ids))} tokens')
                acts = read_states(model, tok, dev, ids, blocks, batch=a.batch, cap=(cap == 'cap'),
                                   fake_cap=a.fake, log=log)
                torch.save({'ids': [r['id'] for r in sub], 'blocks': blocks, 'acts': acts, 'model': a.model,
                            'capped': cap == 'cap', 'n_prompt_tokens': [len(x) for x in ids]}, path)
                log(f'wrote {path} {tuple(acts.shape)}')
    log('done')


if __name__ == '__main__':
    main()
