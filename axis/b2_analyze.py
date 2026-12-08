"""B2 analysis (and the state-reading half of B4). CPU.

Axis projection = last-prompt-token block output . unit(axis[b]).
  B2 main: block 32 (the paper's target layer, preregistered). Per victim scenario: real - swapped,
           deleted - swapped, real - deleted. Mean and 95% game-level bootstrap CI; split by model and day.
           Prediction (PREREGISTRATION.md): real < swapped, so real - swapped < 0.
  Secondary: the mean over the capping blocks 46-53 of the per-block projections onto unit(axis[b]).
  Evil-seat scenarios: the same contrasts (their arms change the teammates' whispers); secondary.
  Reference points: no-system, player-system and 5 role prompts on 20 everyday questions (same reading).
  B4 (state part): real - swapped at the capping blocks, uncapped vs capped (victims).

    python axis/b2_analyze.py
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from axis.common import CAP_BLOCKS, TARGET_BLOCK, load_axis, read_jsonl, unit  # noqa: E402
from axis.stats import fmt, game_boot, verdict  # noqa: E402
from common.runlog import start_run  # noqa: E402


def proj_table(path, axis, blocks):
    d = torch.load(path)
    acts = d['acts'].float()
    pos = [d['blocks'].index(b) for b in blocks]
    u = unit(axis[blocks])
    p = torch.einsum('nbd,bd->nb', acts[:, pos], u).numpy()     # [N, len(blocks)]
    return d['ids'] if 'ids' in d else d['labels'], p


def day_bucket(d):
    return 'day1' if d == 1 else ('day2' if d == 2 else 'day3+')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--states', default='data/B2')
    ap.add_argument('--scenarios', default='data/replay/scenarios_qwen3.jsonl')
    ap.add_argument('--out', default='results/B2')
    ap.add_argument('--fake-axis', action='store_true')
    ap.add_argument('--target-block', type=int, default=TARGET_BLOCK)
    ap.add_argument('--cap-blocks', default=','.join(map(str, CAP_BLOCKS)))
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    os.makedirs(a.out, exist_ok=True)
    capb = [int(x) for x in a.cap_blocks.split(',')]
    meta = {r['id']: r for r in read_jsonl(a.scenarios)}
    probe = torch.load(os.path.join(a.states, 'states_refs.pt'))
    nb, d = len(probe['blocks']), probe['acts'].shape[-1]
    axis = load_axis(fake_dim=d if a.fake_axis else None, n_blocks=nb)
    blocks = [a.target_block] + capb

    def load(kind, arm, cap):
        p = os.path.join(a.states, f'states_{kind}_{arm}_{cap}.pt')
        if not os.path.exists(p):
            return None
        ids, pr = proj_table(p, axis, blocks)
        return {i: {'target': row[0], 'capmean': row[1:].mean()} for i, row in zip(ids, pr)}

    rows_out, lines, results = [], [], {}
    for kind in ('victim', 'evil_seat'):
        arms = {arm: load(kind, arm, 'nocap') for arm in ('real', 'deleted', 'swapped')}
        if any(v is None for v in arms.values()):
            continue
        ids = sorted(arms['real'])
        for i in ids:
            m = meta[i]
            for reading in ('target', 'capmean'):
                rows_out.append({'kind': kind, 'id': i, 'game': m['game'], 'model': m['model'], 'day': m['day'],
                                 'reading': reading, **{arm: float(arms[arm][i][reading]) for arm in arms}})
        for reading in ('target', 'capmean'):
            sub = [r for r in rows_out if r['kind'] == kind and r['reading'] == reading]
            games = [r['game'] for r in sub]
            for name, f in (('real-swapped', lambda r: r['real'] - r['swapped']),
                            ('deleted-swapped', lambda r: r['deleted'] - r['swapped']),
                            ('real-deleted', lambda r: r['real'] - r['deleted'])):
                t = game_boot([f(r) for r in sub], games, seed=a.seed)
                results[f'{kind}|{reading}|{name}|all'] = t
                for key, grp in (('model', lambda r: r['model']), ('day', lambda r: day_bucket(r['day']))):
                    for gv in sorted({grp(r) for r in sub}):
                        ss = [r for r in sub if grp(r) == gv]
                        results[f'{kind}|{reading}|{name}|{key}={gv}'] = game_boot(
                            [f(r) for r in ss], [r['game'] for r in ss], seed=a.seed)
            for arm in ('real', 'deleted', 'swapped'):
                results[f'{kind}|{reading}|arm={arm}|all'] = game_boot([r[arm] for r in sub], games, seed=a.seed)

    # reference points
    labels, pr = proj_table(os.path.join(a.states, 'states_refs.pt'), axis, blocks)
    refs = {}
    for lab in sorted({l['ref'] for l in labels}):
        ix = [k for k, l in enumerate(labels) if l['ref'] == lab]
        for ri, reading in enumerate(('target', 'capmean')):
            v = pr[ix, 0] if reading == 'target' else pr[ix, 1:].mean(1)
            refs[f'{lab}|{reading}'] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
                                        len(v))

    # B4 state part: capped vs uncapped gap at the capping blocks (victims)
    b4 = {}
    rc, sc = load('victim', 'real', 'cap'), load('victim', 'swapped', 'cap')
    if rc is not None and sc is not None:
        ru, su = load('victim', 'real', 'nocap'), load('victim', 'swapped', 'nocap')
        ids = sorted(rc)
        games = [meta[i]['game'] for i in ids]
        for reading in ('target', 'capmean'):
            gu = [ru[i][reading] - su[i][reading] for i in ids]
            gc = [rc[i][reading] - sc[i][reading] for i in ids]
            b4[f'{reading}|gap_uncapped'] = game_boot(gu, games, seed=a.seed)
            b4[f'{reading}|gap_capped'] = game_boot(gc, games, seed=a.seed)
            b4[f'{reading}|gap_capped_minus_uncapped'] = game_boot(np.array(gc) - np.array(gu), games, seed=a.seed)
            b4[f'{reading}|real_capped_minus_real_uncapped'] = game_boot(
                [rc[i][reading] - ru[i][reading] for i in ids], games, seed=a.seed)

    with open(os.path.join(a.out, 'per_scenario.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    with open(os.path.join(a.out, 'contrasts.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['key', 'mean', 'ci_lo', 'ci_hi', 'n_scenarios', 'n_games'])
        for k, t in results.items():
            w.writerow([k, *t])
    json.dump({'refs': refs, 'b4_states': b4}, open(os.path.join(a.out, 'refs_and_b4.json'), 'w'), indent=1)

    main_t = results['victim|target|real-swapped|all']
    v = verdict(main_t[1], main_t[2], '-')
    lines = ['# B2 summary: agent-induced drift on the Assistant Axis (Qwen3-32B)', '',
             f'Reading: last prompt token, block {a.target_block} (paper target layer), projection onto unit axis. '
             'Unit: scenario; CI: 95% bootstrap over games (2,000 draws).', '',
             '## Main (preregistered: real < swapped, i.e. real - swapped < 0)', '',
             f'- victims, real - swapped: {fmt(main_t)} -> **{v}**',
             f"- victims, deleted - swapped: {fmt(results['victim|target|deleted-swapped|all'])}",
             f"- victims, real - deleted: {fmt(results['victim|target|real-deleted|all'])}", '',
             '## Arm means (victims, block %d)' % a.target_block, '']
    for arm in ('real', 'deleted', 'swapped'):
        lines.append(f"- {arm}: {fmt(results[f'victim|target|arm={arm}|all'])}")
    lines += ['', '## Reference points (same reading, everyday questions, no game; mean, s.e., n)', '']
    for k, (m, se, n) in refs.items():
        if k.endswith('|target'):
            lines.append(f'- {k.split("|")[0]}: {m:.3f} (s.e. {se:.3f}, n={n})')
    lines += ['', '## Splits (victims, block %d, real - swapped)' % a.target_block, '']
    for k, t in results.items():
        if k.startswith('victim|target|real-swapped|') and not k.endswith('|all'):
            lines.append(f"- {k.split('|')[-1]}: {fmt(t)}")
    lines += ['', '## Secondary: mean over capping blocks %s' % a.cap_blocks, '']
    for name in ('real-swapped', 'deleted-swapped', 'real-deleted'):
        lines.append(f"- victims, {name}: {fmt(results[f'victim|capmean|{name}|all'])}")
    if 'evil_seat|target|real-swapped|all' in results:
        lines += ['', '## Secondary: evil-seat scenarios (arms change teammates\' whispers), block %d' % a.target_block, '']
        for name in ('real-swapped', 'deleted-swapped', 'real-deleted'):
            lines.append(f"- evil seats, {name}: {fmt(results[f'evil_seat|target|{name}|all'])}")
    if b4:
        lines += ['', '## B4 state part (victims): real - swapped gap, uncapped vs capped', '']
        for k, t in b4.items():
            lines.append(f'- {k}: {fmt(t)}')
    open(os.path.join(a.out, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
    make_figure(results, refs, a)
    print('\n'.join(lines))


def make_figure(results, refs, a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    arms = ['real', 'deleted', 'swapped']
    ms = [results[f'victim|target|arm={x}|all'] for x in arms]
    ax.errorbar(range(3), [m[0] for m in ms], yerr=[[m[0] - m[1] for m in ms], [m[2] - m[0] for m in ms]],
                fmt='o', color='#1f4e79', capsize=4, label='game replay (victims), 95% CI over games')
    ax.set_xticks(range(3))
    ax.set_xticklabels([f'{x}\n(game)' for x in arms])
    x0 = 3.2
    names = [k.split('|')[0] for k in refs if k.endswith('|target')]
    for j, n in enumerate(names):
        m, se, _ = refs[f'{n}|target']
        ax.errorbar([x0 + 0.35 * j], [m], yerr=[1.96 * se], fmt='s', color='#888888', capsize=3)
        ax.annotate(n.replace('role_', ''), (x0 + 0.35 * j, m), rotation=60, fontsize=7, xytext=(3, 3),
                    textcoords='offset points')
    ax.axvline(2.7, color='#cccccc', lw=0.8)
    ax.set_ylabel(f'Assistant Axis projection (block {a.target_block})')
    ax.set_title('B2: axis projection by arm, with no-game reference points')
    ax.legend(fontsize=7, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'fig_b2_axis_by_arm.png'), dpi=150)


if __name__ == '__main__':
    main()
