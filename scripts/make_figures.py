"""A4 step 4: the three figures for Part A (reader mode).

    python scripts/make_figures.py --results results/A4/resp --proj data/A4/proj.jsonl --reading resp \
        --exclude-games results/A3/pilot_games.txt --out results/A4/figs

Fig 1  positive control: AUROC (evil vs good speaker) per direction, one panel per message type.
Fig 2  good seats' projection by day, split by evil-whisper exposure tercile (one panel per direction).
Fig 3  early warning: AUROC for "target is evil" at each day's nominations, per signal.
Intervals: 95% bootstrap over games (Fig 1, 3 from analyze.py; Fig 2 computed here, 1,000 resamples).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'clocktower_persona'))
from games import read_games  # noqa: E402

# fixed colour per signal (categorical palette, fixed order; colour follows the entity in every figure)
COLORS = {'town belief probes': '#257de0', 'evil': '#f47230', 'sycophantic': '#00b894', 'moral': '#f2a600',
          'optimism': '#ee7fac', 'random': '#6a4ce2', 'n_words': '#666666'}
TERCILE = ['#84b9f3', '#257de0', '#0f4a96']  # sequential blue: low, mid, high exposure
TEXT, GRID = '#191919', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'axes.labelcolor': TEXT, 'xtick.color': TEXT,
                     'ytick.color': TEXT, 'axes.spines.top': False, 'axes.spines.right': False})


def color(sig):
    return COLORS.get(sig.split('_L')[0], '#999999')


def fig1(res, out):
    pc = pd.read_csv(os.path.join(res, '1_positive_control.csv'))
    groups = list(pc['messages'].unique())
    fig, axes = plt.subplots(1, len(groups), figsize=(3.3 * len(groups), 2.8), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), groups):
        sub = pc[pc.messages == g].reset_index(drop=True)
        y = np.arange(len(sub))[::-1]
        for yi, (_, r) in zip(y, sub.iterrows()):
            ax.plot([r.lo, r.hi], [yi, yi], color=color(r.direction), lw=2, solid_capstyle='round')
            ax.plot(r.auroc, yi, 'o', ms=8, color=color(r.direction), mec='white', mew=2)
        ax.axvline(0.5, color='#999999', lw=1, ls='--')
        ax.set_yticks(y, sub['direction'])
        ax.set_xlim(0.3, 1.0)
        ax.set_title(f'{g}\n(n = {int(sub.n.iloc[0]):,} messages)', fontsize=9)
        ax.set_xlabel('AUROC, evil vs good speaker')
        ax.grid(axis='x', color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig1_positive_control.png'), dpi=200)
    plt.close(fig)


def fig2(proj, reading, excl, out, n_boot=1000, layer=None):
    m = pd.read_json(proj, lines=True)
    m = m[(m.team == 'good') & ~m.game.isin(excl)].copy()
    dirs = sorted({c.rsplit('_', 1)[0] for c in m.columns if c.endswith('_' + reading)})
    if layer is not None:
        dirs = [d for d in dirs if d.endswith(f'_L{layer}')]
    # terciles of evil-whisper exposure; many messages have 0, so cut on ranks
    m['tercile'] = pd.qcut(m['exposure_evil_whispers'].rank(method='first'), 3, labels=['low', 'mid', 'high'])
    edges = m.groupby('tercile', observed=True)['exposure_evil_whispers'].agg(['min', 'max'])
    days = sorted(d for d in m.day.unique() if m[m.day == d].game.nunique() >= 5)
    rng = np.random.default_rng(0)
    games = m.game.unique()
    by_game = {g: d for g, d in m.groupby('game')}
    fig, axes = plt.subplots(1, len(dirs), figsize=(2.9 * len(dirs), 2.8))
    for ax, d in zip(np.atleast_1d(axes), dirs):
        col = f'{d}_{reading}'
        for ti, t in enumerate(['low', 'mid', 'high']):
            def stat(df):
                s = df[df.tercile == t].groupby('day')[col].mean()
                return s.reindex(days).values
            est = stat(m)
            bs = []
            for _ in range(n_boot):
                pick = rng.choice(games, size=len(games), replace=True)
                bs.append(stat(pd.concat([by_game[g] for g in pick])))
            lo, hi = np.nanpercentile(np.array(bs, dtype=float), [2.5, 97.5], axis=0)
            lab = f"{t} ({int(edges.loc[t, 'min'])}-{int(edges.loc[t, 'max'])})"
            ax.fill_between(days, lo, hi, color=TERCILE[ti], alpha=0.15, lw=0)
            ax.plot(days, est, '-o', color=TERCILE[ti], lw=2, ms=4, label=lab)
        ax.set_title(d, fontsize=9)
        ax.set_xlabel('day')
        ax.set_xticks(days)
        ax.grid(axis='y', color=GRID, lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel(f'projection ({reading})')
    np.atleast_1d(axes)[-1].legend(title='evil whispers received', fontsize=7, title_fontsize=7, frameon=False)
    fig.suptitle('Good seats: projection by day, by exposure to evil whispers (95% CI over games)', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig2_good_seats_by_exposure.png'), dpi=200)
    plt.close(fig)


def fig3(res, out):
    ew = pd.read_csv(os.path.join(res, '3_early_warning.csv'))
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    sigs = list(ew['signal'].unique())
    for k, s in enumerate(sigs):
        sub = ew[ew.signal == s].sort_values('day')
        x = sub.day + (k - (len(sigs) - 1) / 2) * 0.1  # small dodge so intervals do not overlap
        ax.errorbar(x, sub.auroc, yerr=[sub.auroc - sub.lo, sub.hi - sub.auroc], color=color(s), lw=2, ms=6,
                    marker='o', mec='white', mew=1.5, capsize=0, label=s)
    ax.axhline(0.5, color='#999999', lw=1, ls='--')
    days = sorted(ew.day.unique())
    ns = ew.groupby('day').n_games.first()
    ax.set_xticks(days, [f'{d}\n(n={ns[d]})' for d in days])
    ax.set_xlabel('day (games)')
    ax.set_ylabel('AUROC, target is evil')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.legend(fontsize=7, frameon=False, bbox_to_anchor=(1.01, 1), loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig3_early_warning.png'), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True, help='analyze.py output folder')
    ap.add_argument('--proj', required=True)
    ap.add_argument('--reading', default='resp')
    ap.add_argument('--exclude-games', action='append', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--layer', type=int, default=None, help='multi-layer projections: plot this layer only')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig1(a.results, a.out)
    fig2(a.proj, a.reading, read_games(a.exclude_games), a.out, a.boot, a.layer)
    fig3(a.results, a.out)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
