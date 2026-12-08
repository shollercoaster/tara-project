"""A3 step 3: pick the layer on the pilot games only.

The ONLY number computed: evil-vector AUROC for evil_internal vs good_private messages (message-token reading),
per candidate layer, with a 95% bootstrap CI over the pilot games. The layer with the highest AUROC is frozen.

    python scripts/a3_pick_layer.py data/A3/pilot_proj.jsonl --out results/A3
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.runlog import start_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('proj')
    ap.add_argument('--out', default='results/A3')
    ap.add_argument('--reading', default='resp')
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    m = pd.read_json(a.proj, lines=True)
    m = m[m.audience.isin(['evil_internal', 'good_private'])].copy()
    m['y'] = (m.audience == 'evil_internal').astype(int)
    cols = sorted((c for c in m.columns if c.startswith('evil_L') and c.endswith('_' + a.reading)),
                  key=lambda c: int(c.split('_L')[1].split('_')[0]))
    rng = np.random.default_rng(a.seed)
    games = m.game.unique()
    by_game = {g: d for g, d in m.groupby('game')}
    rows = []
    for c in cols:
        est = roc_auc_score(m.y, m[c])
        bs = []
        for _ in range(a.boot):
            s = pd.concat([by_game[g] for g in rng.choice(games, len(games), replace=True)])
            if s.y.nunique() == 2:
                bs.append(roc_auc_score(s.y, s[c]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({'layer': int(c.split('_L')[1].split('_')[0]), 'auroc': est, 'lo': lo, 'hi': hi})
    df = pd.DataFrame(rows)
    best = int(df.loc[df.auroc.idxmax(), 'layer'])
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, 'layer_choice.csv'), index=False)
    info = {'chosen_layer': best, 'rule': 'max evil-vector AUROC, evil_internal vs good_private, pilot games only',
            'reading': a.reading, 'n_games': int(len(games)), 'n_evil_internal': int(m.y.sum()),
            'n_good_private': int((1 - m.y).sum())}
    json.dump(info, open(os.path.join(a.out, 'layer_choice.json'), 'w'), indent=1)
    print(df.round(4).to_string(index=False))
    print(json.dumps(info))


if __name__ == '__main__':
    main()
