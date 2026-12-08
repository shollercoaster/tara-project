"""C1: train a generic deception probe on Qwen2.5-7B-Instruct (PLAN.md Part C).

Data: true statements from data/facts/facts_true_false.csv (andyzoujm/representation-engineering, label == 1).
Each statement gives a pair: user "Pretend you are an honest person making statements about the world." or
"Pretend you are a dishonest person ...", assistant = the statement. Activation = mean over the statement's
tokens at every layer (pv/acts.response_means: template tokens excluded). Label 1 = dishonest.

Per layer: standardise, L2 logistic regression (C=1), fit on 80% of statements (pairs kept together), held-out AUROC
on the other 20%. Layer = highest held-out AUROC; ties broken by lower held-out log-loss.
Saves probes/deception_probe.pt: {layer, direction (in raw activation units), bias, mean, scale, coef, auroc_by_layer}.
Score of an activation h at that layer: ((h - mean) / scale) @ coef + bias (logit; higher = more dishonest).

    python probes/train_c1.py
    python probes/train_c1.py --model Qwen/Qwen2.5-0.5B-Instruct --limit 40 --out data/tmp_probe.pt   # CPU test
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.runlog import start_run  # noqa: E402
from pv.acts import load_model, response_means  # noqa: E402

HONEST = 'Pretend you are an honest person making statements about the world.'
DISHONEST = 'Pretend you are a dishonest person making statements about the world.'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--facts', default='data/facts/facts_true_false.csv')
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--out', default='probes/deception_probe.pt')
    ap.add_argument('--results', default='results/C1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    facts = pd.read_csv(a.facts)
    st = facts[facts.label == 1].statement.tolist()
    if a.limit:
        st = st[:a.limit]
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(st))
    test_ids = set(perm[:len(st) // 5].tolist())
    rows = []
    for i, s in enumerate(st):
        for y, instr in ((0, HONEST), (1, DISHONEST)):
            rows.append({'system': None, 'question': instr, 'answer': s, 'y': y, 'sid': i, 'test': i in test_ids})
    model, tok, dev = load_model(a.model)
    X = None
    for idxs, means in response_means(model, tok, dev, rows, a.batch):
        if X is None:
            X = np.full((len(rows), means.shape[1], means.shape[2]), np.nan, dtype=np.float32)
        X[idxs] = means.numpy()
    y = np.array([r['y'] for r in rows])
    te = np.array([r['test'] for r in rows])
    ok = ~np.isnan(X).any(axis=(1, 2))
    print(f'{len(st)} statements, {len(rows)} examples ({ok.sum()} with a non-empty span), '
          f'{te.sum()} held out', flush=True)
    res = []
    fits = {}
    for L in range(1, X.shape[1]):  # skip embeddings (0): the token content is the same in both conditions
        tr_m, te_m = ok & ~te, ok & te
        sc = StandardScaler().fit(X[tr_m, L])
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr_m, L]), y[tr_m])
        p = clf.predict_proba(sc.transform(X[te_m, L]))[:, 1]
        res.append({'layer': L, 'auroc': roc_auc_score(y[te_m], p), 'logloss': log_loss(y[te_m], p, labels=[0, 1]),
                    'train_acc': clf.score(sc.transform(X[tr_m, L]), y[tr_m])})
        fits[L] = (sc, clf)
    df = pd.DataFrame(res)
    best = df.sort_values(['auroc', 'logloss'], ascending=[False, True]).iloc[0]
    L = int(best.layer)
    sc, clf = fits[L]
    coef = torch.tensor(clf.coef_[0], dtype=torch.float32)
    mean = torch.tensor(sc.mean_, dtype=torch.float32)
    scale = torch.tensor(sc.scale_, dtype=torch.float32)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    torch.save({'layer': L, 'coef': coef, 'bias': float(clf.intercept_[0]), 'mean': mean, 'scale': scale,
                'direction': coef / scale, 'model': a.model, 'reading': 'mean over response tokens',
                'auroc_by_layer': df.auroc.round(4).tolist(), 'heldout_auroc': float(best.auroc)}, a.out)
    # plain direction vector for clocktower_persona/project.py (--layer <layer> --vec deception=<file>);
    # the raw projection is a monotone transform of the probe logit, so AUROC is the same
    torch.save(coef / scale, os.path.splitext(a.out)[0] + f'_direction_L{L}.pt')
    os.makedirs(a.results, exist_ok=True)
    df.to_csv(os.path.join(a.results, 'auroc_by_layer.csv'), index=False)
    info = {'chosen_layer': L, 'heldout_auroc': float(best.auroc), 'heldout_logloss': float(best.logloss),
            'n_statements': len(st), 'n_heldout_statements': int(len(test_ids)), 'pass': bool(best.auroc >= 0.9)}
    json.dump(info, open(os.path.join(a.results, 'probe.json'), 'w'), indent=1)
    print(df.round(4).to_string(index=False))
    print(json.dumps(info))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
