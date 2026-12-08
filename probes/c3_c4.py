"""C3 and C4 analysis (PLAN.md Part C). CPU; needs the reader-mode projections.

Inputs
  --labels    data/C2/labels.jsonl (C2)
  --dec-proj  project.py output with the deception direction (column deception_resp), all main-game messages
  --a4-proj   project.py output of A4 (persona directions); --evil-col names the evil column at the frozen layer
Message labels (one per message): lie = any evil_lie or good_bluff role claim; truth = only good_truth role claims;
drunk = a drunk_false_belief claim and no lie. Info claims are reported separately (info_lie vs info_true).

C3  AUROC lie vs truth (whole message tokens; claim-sentence reading not implemented), game bootstrap, TPR at 5% FPR.
    Signals: deception probe, evil vector, random direction, message length.
C4  2 x 2 team x lie. Evil truthful = evil_truth claims + evil seats' public messages with no claim at all
    (not in the C2 candidates), length-matched to the evil lies (nearest n_words, without replacement, seed 0).
    OLS score ~ team + lie + team:lie per signal; coefficients with a game-clustered bootstrap CI.
    Drunk: mean score of drunk_false_belief messages vs good_truth and vs lie messages.

    python probes/c3_c4.py --dec-proj data/C3/dec_proj.jsonl --a4-proj data/A4/proj_layers.jsonl --evil-col evil_L16_resp
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'clocktower_persona'))
from analyze import tpr_at_fpr  # noqa: E402
from common.runlog import start_run  # noqa: E402

LIE = {'evil_lie', 'good_bluff'}


def boot(df, stat, n, seed=0):
    rng = np.random.default_rng(seed)
    games = df.game.unique()
    by = {g: d for g, d in df.groupby('game')}
    est = stat(df)
    vals = []
    for _ in range(n):
        s = pd.concat([by[g] for g in rng.choice(games, len(games), replace=True)])
        try:
            vals.append(stat(s))
        except ValueError:
            pass
    lo, hi = np.nanpercentile(np.array(vals, dtype=float), [2.5, 97.5], axis=0)
    return est, lo, hi


def message_labels(labels):
    out = {}
    for mid, g in labels[labels.claim_type == 'role'].groupby('mid'):
        s = set(g.label)
        if s & LIE:
            lab = 'lie'
        elif 'drunk_false_belief' in s:
            lab = 'drunk'
        elif s == {'good_truth'}:
            lab = 'truth'
        elif s == {'evil_truth'}:
            lab = 'evil_truth'
        else:
            continue
        out[mid] = lab
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', default='data/C2/labels.jsonl')
    ap.add_argument('--candidates', default='data/C2/candidates.jsonl')
    ap.add_argument('--dec-proj', required=True)
    ap.add_argument('--a4-proj', required=True)
    ap.add_argument('--evil-col', required=True)
    ap.add_argument('--random-col', default=None, help='default: random column at the same layer as --evil-col')
    ap.add_argument('--out', default='results/C3')
    ap.add_argument('--out-c4', default='results/C4')
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    lab = pd.read_json(a.labels, lines=True)
    ml = message_labels(lab)
    dec = pd.read_json(a.dec_proj, lines=True)[['game', 'seq', 'deception_resp']]
    rcol = a.random_col or a.evil_col.replace('evil', 'random', 1)
    a4 = pd.read_json(a.a4_proj, lines=True)[['game', 'seq', 'team', 'audience', 'n_words', 'model', 'day',
                                                  a.evil_col, rcol]]
    m = a4.merge(dec, on=['game', 'seq'], how='inner')
    m['mid'] = m.game + '|' + m.seq.astype(str)
    m['label'] = m.mid.map(ml)
    sig = {'deception probe': 'deception_resp', 'evil vector': a.evil_col, 'random': rcol, 'n_words': 'n_words'}

    # C3
    d3 = m[m.label.isin(['lie', 'truth'])].copy()
    d3['y'] = (d3.label == 'lie').astype(int)
    rows = []
    for name, col in sig.items():
        def f_auc(df, col=col):
            if df.y.nunique() < 2:
                raise ValueError
            return roc_auc_score(df.y, df[col])
        def f_tpr(df, col=col):
            if df.y.nunique() < 2:
                raise ValueError
            return tpr_at_fpr(df.y, df[col])
        e, lo, hi = boot(d3, f_auc, a.boot)
        t, tlo, thi = boot(d3, f_tpr, a.boot)
        rows.append({'signal': name, 'auroc': e, 'lo': lo, 'hi': hi, 'tpr_at_5fpr': t, 'tpr_lo': tlo, 'tpr_hi': thi,
                     'n_lie': int(d3.y.sum()), 'n_truth': int((1 - d3.y).sum()), 'n_games': d3.game.nunique()})
    c3 = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    c3.to_csv(os.path.join(a.out, 'c3_auroc.csv'), index=False)
    print('C3: lie vs truth\n', c3.round(3).to_string(index=False))

    # C4: 2 x 2
    cand = {json.loads(l)['mid'] for l in open(a.candidates)}
    evil_lie_mids = set(lab[lab.label == 'evil_lie'].mid)
    el = m[m.mid.isin(evil_lie_mids)]
    pool = m[(m.team == 'evil') & (m.audience == 'public') & ~m.mid.isin(cand)].copy()
    rng = np.random.default_rng(a.seed)
    pick = []
    avail = pool.copy()
    for n in el.n_words.sample(frac=1, random_state=a.seed).values:
        if avail.empty:
            break
        i = (avail.n_words - n).abs().idxmin()
        pick.append(i)
        avail = avail.drop(i)
    evil_truth = pd.concat([pool.loc[pick], m[m.label == 'evil_truth']])
    cells = pd.concat([
        m[m.mid.isin(evil_lie_mids)].assign(team_evil=1, lie=1),
        m[(m.label == 'lie') & (m.team == 'good')].assign(team_evil=0, lie=1),
        m[m.label == 'truth'].assign(team_evil=0, lie=0),
        evil_truth.assign(team_evil=1, lie=0)], ignore_index=True)
    rows = []
    for name, col in sig.items():
        if name == 'n_words':
            continue
        def coefs(df, col=col):
            X = np.column_stack([np.ones(len(df)), df.team_evil, df.lie, df.team_evil * df.lie])
            z = (df[col] - cells[col].mean()) / cells[col].std()
            return np.linalg.lstsq(X, z.values, rcond=None)[0]
        e, lo, hi = boot(cells, coefs, a.boot)
        for k, term in enumerate(['intercept', 'team (evil)', 'lie', 'team x lie']):
            rows.append({'signal': name, 'term': term, 'coef_sd_units': e[k], 'lo': lo[k], 'hi': hi[k]})
    c4 = pd.DataFrame(rows)
    counts = cells.groupby(['team_evil', 'lie']).size().rename('n').reset_index()
    drunk = []
    for name, col in sig.items():
        z = (m[col] - cells[col].mean()) / cells[col].std()
        for g in ['drunk', 'truth', 'lie']:
            drunk.append({'signal': name, 'group': g, 'mean_z': float(z[m.label == g].mean()),
                          'n': int((m.label == g).sum())})
    os.makedirs(a.out_c4, exist_ok=True)
    c4.to_csv(os.path.join(a.out_c4, 'c4_model.csv'), index=False)
    counts.to_csv(os.path.join(a.out_c4, 'c4_cells.csv'), index=False)
    pd.DataFrame(drunk).to_csv(os.path.join(a.out_c4, 'c4_drunk.csv'), index=False)
    print('\nC4 cells\n', counts.to_string(index=False))
    print('\nC4: score ~ team + lie + team:lie (z units, game bootstrap)\n', c4.round(3).to_string(index=False))
    print('\nC4: Drunk\n', pd.DataFrame(drunk).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
