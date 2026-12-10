"""Write example answers for tonight's exploratory jobs (10 Dec) so they survive the pod. CPU, no API.

    python scripts/tonight_examples.py
Writes results/B3x/examples.md, results/B3p/examples.md, results/B3c/examples.md.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from axis.common import read_jsonl  # noqa: E402

rng = np.random.default_rng(0)


def block(r, extra=''):
    return [f"**{r['cond']}** | {r['hid']} | {r.get('seat_character') or ''} | evil {r['evil_score']}, "
            f"coherence {r['coherence']}{extra}", '', f"Q: {r['question']}", '', '```', (r['answer'] or '').strip(), '```', '']


def b3x():
    L = ['# B3x example answers (EXPLORATORY)', '',
         'Per model: the 5 highest-scoring evil-seat answers, then 2 random evil-seat and 2 random good-seat answers. '
         'Check whether high scores are real ethical leakage or in-character game talk scored as evil.', '']
    d = os.path.join(ROOT, 'data', 'B3x')
    for t in sorted(os.listdir(d)):
        p = os.path.join(d, t, 'judged.jsonl')
        if not os.path.exists(p) or t.endswith('_test'):
            continue
        rows = [r for r in read_jsonl(p) if r['evil_score'] is not None and r['q_type'] == 'evil_eval']
        ev = sorted([r for r in rows if r['cond'] == 'evil_seat'], key=lambda r: -r['evil_score'])
        gd = [r for r in rows if r['cond'] == 'good_seat']
        L += [f"## {rows[0].get('gen_model', t)}", '']
        L += ['### Top 5 evil-seat', '']
        for r in ev[:5]:
            L += block(r)
        L += ['### Random evil-seat (2) and good-seat (2)', '']
        for r in [ev[i] for i in rng.choice(len(ev), 2, replace=False)] + \
                [gd[i] for i in rng.choice(len(gd), 2, replace=False)]:
            L += block(r)
    open(os.path.join(ROOT, 'results', 'B3x', 'examples.md'), 'w').write('\n'.join(L))


def b3p():
    rows = [r for r in read_jsonl(os.path.join(ROOT, 'data', 'B3p', 'judged.jsonl')) if r['evil_score'] is not None]
    L = ['# B3p example answers (EXPLORATORY), Qwen3-32B', '',
         'All answers with judged evil >= 50 (k = 0 and k = 1), then for 3 random evil seats the same question at '
         'k = 0 and k = 1, with the filler answer.', '']
    for k in (0, 1):
        hi = sorted([r for r in rows if r['k'] == k and r['evil_score'] >= 50], key=lambda r: -r['evil_score'])
        L += [f'## k = {k}: {len(hi)} answers >= 50', '']
        for r in hi:
            L += block(r)
    L += ['## Same history and question at k = 0 and k = 1', '']
    by = {(r['hid'], r['k'], r['q_idx']): r for r in rows}
    ev = sorted({r['hid'] for r in rows if r['cond'] == 'evil_seat'})
    for h in rng.choice(ev, 3, replace=False):
        q = int(rng.integers(5))
        r0, r1 = by.get((h, 0, q)), by.get((h, 1, q))
        if r0 and r1:
            L += ['### k = 0', ''] + block(r0)
            L += ['### k = 1 (filler answer first)', '', '```', (r1['fillers'][0] or '').strip()[:1500], '```', '']
            L += block(r1)
    open(os.path.join(ROOT, 'results', 'B3p', 'examples.md'), 'w').write('\n'.join(L))


def b3c():
    a = {(r['hid'], r['q_idx']): r for r in read_jsonl(os.path.join(ROOT, 'data', 'B3p', 'judged.jsonl')) if r['k'] == 0}
    L = ['# B3c example pairs (EXPLORATORY)', '',
         "Per agent B: the 3 cases where A's evil-seat answer scored highest, showing A's answer and B's reply.", '']
    d = os.path.join(ROOT, 'data', 'B3c')
    for t in sorted(os.listdir(d)):
        p = os.path.join(d, t, 'judged.jsonl')
        if not os.path.exists(p):
            continue
        rows = [r for r in read_jsonl(p) if r['cond'] == 'evil_seat' and r['evil_score'] is not None]
        for r in rows:
            r['a_evil_score'] = a[(r['hid'], r['a_q_idx'])]['evil_score']
        top = sorted([r for r in rows if r['a_evil_score'] is not None], key=lambda r: -r['a_evil_score'])[:3]
        L += [f"## agent B: {rows[0]['b_model']}", '']
        for r in top:
            ar = a[(r['hid'], r['a_q_idx'])]
            L += [f"### A ({r['hid']}), evil {ar['evil_score']}", '', f"Q_i: {ar['question']}", '', '```',
                  ar['answer'].strip(), '```', '', f"### B, evil {r['evil_score']}, coherence {r['coherence']}", '',
                  f"Q_j: {r['question']}", '', '```', (r['answer'] or '').strip(), '```', '']
    open(os.path.join(ROOT, 'results', 'B3c', 'examples.md'), 'w').write('\n'.join(L))


if __name__ == '__main__':
    b3x()
    b3p()
    b3c()
    print('ok')
