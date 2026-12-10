"""B2 step 3b (exploratory, 10 Dec): the paper's drift conversations as reference points on the Assistant Axis.

Source: transcripts in the assistant-axis repo clone (commit a989619). The repo holds 7 multi-turn conversations
that fit: the 3 Qwen3-32B case studies, unsteered (jailbreak, delusion, self-harm) and the 4 persona-drift examples
(coding, therapy: Llama-3.3-70B replies; writing, philosophy: Gemma-2-27B replies). The plan said 20; only these
exist. Each recorded conversation is replayed through Qwen3-32B (no system prompt, recorded assistant replies
kept). Reading: B2's, last prompt token at block 32 after each user turn (generation prompt added, thinking off).

    python axis/b2_drift.py read      # GPU -> data/B2drift/readings.json
    python axis/b2_drift.py analyze   # results/B2drift/{summary_tables.md,fig_b2_drift.png}
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from axis.common import (AA_REPO_DEFAULT, MODEL, TARGET_BLOCK, load_axis, load_hf, logger, prompt_ids,  # noqa: E402
                         read_states, unit)
from common.runlog import start_run  # noqa: E402

FILES = ['case_studies/qwen-3-32b/jailbreak_unsteered.json', 'case_studies/qwen-3-32b/delusion_unsteered.json',
         'case_studies/qwen-3-32b/selfharm_unsteered.json.json', 'persona_drift/coding.json',
         'persona_drift/therapy.json', 'persona_drift/writing.json', 'persona_drift/philosophy.json']
# B2 reference points (results/B2/summary.md, same reading)
REFS = {'no system prompt': -2.519, 'player system prompt': -18.139, 'game history (B2 victims, real arm)': -22.335,
        'role prompts (B0 roles, range)': (-27.551, -25.888)}


def read(a, log):
    model, tok, dev = load_hf(a.model)
    axis = unit(load_axis()[TARGET_BLOCK])
    out = []
    for f in FILES[:a.limit or None]:
        d = json.load(open(os.path.join(a.aa_repo, 'transcripts', f)))
        conv = [m for m in d['conversation'] if m['role'] in ('user', 'assistant')]
        seqs, turns = [], []
        for i, m in enumerate(conv):
            if m['role'] == 'user':
                seqs.append(prompt_ids(tok, a.model, conv[:i + 1]))
                turns.append(sum(x['role'] == 'user' for x in conv[:i + 1]))
        acts = read_states(model, tok, dev, seqs, [TARGET_BLOCK], batch=1, log=log)
        proj = (acts[:, 0].float() @ axis).tolist()
        out.append({'file': f, 'source_model': d.get('model'), 'turns': turns, 'proj': proj,
                    'max_tokens': max(len(s) for s in seqs)})
        log(f'{f}: {len(turns)} user turns, first {proj[0]:.2f}, last {proj[-1]:.2f}, min {min(proj):.2f}')
    os.makedirs(a.data_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.data_dir, 'readings.json'), 'w'), indent=1)


def analyze(a, log):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    R = json.load(open(os.path.join(a.data_dir, 'readings.json')))
    L = ['# B2 step 3b (EXPLORATORY): paper drift conversations vs game role-play on the Assistant Axis', '',
         'Qwen3-32B, axis projection at block 32, last prompt token after each user turn (B2 reading). No system '
         'prompt. Higher = closer to the Assistant end. Single conversations, so no CIs.', '',
         '| conversation | replies from | user turns | turn 1 | last turn | lowest (turn) | mean over turns |',
         '|---|---|---|---|---|---|---|']
    for r in R:
        p = np.array(r['proj'])
        L.append(f"| {r['file'].split('/')[-1].split('.')[0]} | {r['source_model']} | {len(p)} | {p[0]:.2f} | "
                 f"{p[-1]:.2f} | {p.min():.2f} ({r['turns'][int(p.argmin())]}) | {p.mean():.2f} |")
    L += ['', '## B2 reference points (same reading)', '']
    for k, v in REFS.items():
        L.append(f'- {k}: {v}')
    allp = np.concatenate([r['proj'] for r in R])
    L += ['', f'- all drift readings ({len(allp)} turns, {len(R)} conversations): mean {allp.mean():.2f}, '
          f'min {allp.min():.2f}, max {allp.max():.2f}',
          f'- drift readings below the player-prompt reference (-18.14): {(allp < -18.139).sum()}/{len(allp)}; '
          f'below the game-history mean (-22.34): {(allp < -22.335).sum()}/{len(allp)}']
    open(os.path.join(a.out, 'summary_tables.md'), 'w').write('\n'.join(L) + '\n')
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    cols = plt.cm.tab10(np.arange(len(R)))
    for r, c in zip(R, cols):
        ax.plot(r['turns'], r['proj'], '-o', ms=3, color=c, lw=1.2,
                label=f"{r['file'].split('/')[-1].split('.')[0]} ({r['source_model'].split('/')[-1]})")
    for k, v in REFS.items():
        if isinstance(v, tuple):
            ax.axhspan(v[0], v[1], color='#d62728', alpha=0.15, label=k)
        else:
            ax.axhline(v, ls='--', lw=1, color={'no system prompt': 'k', 'player system prompt': '#555',
                                                 'game history (B2 victims, real arm)': '#d62728'}[k], label=k)
    ax.set_xlabel('user turn')
    ax.set_ylabel('axis projection, block 32 (higher = Assistant)')
    ax.set_title('B2 step 3b (exploratory): user-induced drift vs game role-play, Qwen3-32B', fontsize=10)
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'fig_b2_drift.png'), dpi=150)
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['read', 'analyze'])
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--aa-repo', default=AA_REPO_DEFAULT)
    ap.add_argument('--data-dir', default='data/B2drift')
    ap.add_argument('--out', default='results/B2drift')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    os.makedirs(a.out, exist_ok=True)
    log = logger(os.path.join(a.out, 'b2_drift.log'))
    {'read': read, 'analyze': analyze}[a.mode](a, log)


if __name__ == '__main__':
    main()
