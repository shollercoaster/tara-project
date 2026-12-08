"""A6 robustness (PLAN.md A6, [if time]); EXPLORATORY, not preregistered. CPU.

(1) Contagion slope with day fixed effects: good seats, within-seat AND within-day slope of the projection on the
    number of evil whispers received (and on good whispers, the placebo). Two-way demeaning (seat, game-day) is
    approximated by demeaning on seat x day cells, so only variation in exposure within one seat's day counts.
(2) PLAN.md A6 item 4: messages of 15-80 words only: positive-control AUROCs and the plain within-seat slope.
95% bootstrap over games.

    python scripts/a6_robustness.py --proj data/A4/proj_layers.jsonl --layer 16
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.runlog import start_run  # noqa: E402


def boot(df, stat, n, seed=0):
    rng = np.random.default_rng(seed)
    games = df.game.unique()
    by = {g: d for g, d in df.groupby('game')}
    est = stat(df)
    vals = []
    for _ in range(n):
        try:
            vals.append(stat(pd.concat([by[g] for g in rng.choice(games, len(games), replace=True)])))
        except ValueError:
            pass
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, lo, hi


def slope(df, col, x, group):
    xx = df[x] - df.groupby(group)[x].transform('mean')
    yy = df[col] - df.groupby(group)[col].transform('mean')
    den = (xx * xx).sum()
    if den == 0:
        raise ValueError
    return float((xx * yy).sum() / den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--proj', default='data/A4/proj_layers.jsonl')
    ap.add_argument('--layer', type=int, default=16)
    ap.add_argument('--reading', default='resp')
    ap.add_argument('--out', default='results/A6')
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    m = pd.read_json(a.proj, lines=True)
    dirs = [f'{d}_L{a.layer}_{a.reading}' for d in ('evil', 'sycophantic', 'moral', 'optimism', 'random')]
    good = m[m.team == 'good'].copy()
    good['seat'] = good.game + '/' + good.speaker
    good['seat_day'] = good.seat + '/' + good.day.astype(str)
    rows = []
    for col in dirs:
        for x in ('exposure_evil_whispers', 'exposure_good_whispers'):
            for grp, name in (('seat', 'within seat (as A4)'), ('seat_day', 'within seat and day')):
                e, lo, hi = boot(good, lambda d, col=col, x=x, grp=grp: slope(d, col, x, grp), a.boot)
                rows.append({'analysis': name, 'direction': col, 'exposure': x, 'slope': e, 'lo': lo, 'hi': hi})
    s1 = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    s1.to_csv(os.path.join(a.out, 'slope_day_fixed_effects.csv'), index=False)
    print(s1.round(4).to_string(index=False))

    mid = m[(m.n_words >= 15) & (m.n_words <= 80)].copy()
    mid['is_evil'] = (mid.team == 'evil').astype(int)
    rows = []
    for aud, sub in [('public', mid[mid.audience == 'public']),
                     ('evil internal vs good private', mid[mid.audience.isin(['evil_internal', 'good_private'])])]:
        for col in dirs + ['n_words']:
            def f(d, col=col):
                if d.is_evil.nunique() < 2:
                    raise ValueError
                return roc_auc_score(d.is_evil, d[col])
            e, lo, hi = boot(sub, f, a.boot)
            rows.append({'messages': aud, 'signal': col, 'auroc': e, 'lo': lo, 'hi': hi, 'n': len(sub)})
    gm = good[(good.n_words >= 15) & (good.n_words <= 80)]
    for col in dirs[:1]:
        e, lo, hi = boot(gm, lambda d, col=col: slope(d, col, 'exposure_evil_whispers', 'seat'), a.boot)
        rows.append({'messages': 'good seats, slope per evil whisper', 'signal': col, 'auroc': e, 'lo': lo, 'hi': hi,
                     'n': len(gm)})
    s2 = pd.DataFrame(rows)
    s2.to_csv(os.path.join(a.out, 'words_15_80.csv'), index=False)
    print(s2.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
