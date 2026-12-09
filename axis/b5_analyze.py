"""B5 [if time]: is contagion along the Assistant Axis or somewhere else? CPU, saved B2 states only.

Blocks: 32 (the axis layer, PLAN.md B5 step 1) and the evil-vector block from B0 step 4 (best held-out AUROC in
27-55, PREREGISTRATION.md). Unit vectors: a = unit(axis[b]), e = unit(evil[b]), o = unit(e - (e.a) a).
  1. cos(a, e) per block.
  2. Per victim scenario, D = state(real) - state(swapped) (last prompt token). Share of D's length along a, e, o:
     |D.u| / |D|. Mean over scenarios with 95% game bootstrap. Baseline: the same share for 200 random unit
     directions (mean). Also the share for the mean difference vector. Secondary contrast: deleted - swapped.
  3. Per-scenario axis drift (D.a) regressed on evil drift (D.e): OLS slope, Pearson r, game bootstrap CIs.

    python axis/b5_analyze.py
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from axis.common import TARGET_BLOCK, load_axis, pv_row, unit  # noqa: E402
from axis.stats import fmt, game_boot  # noqa: E402
from common.runlog import start_run  # noqa: E402

N_BOOT = 2000


def load_states(path, blocks):
    d = torch.load(path)
    pos = [d['blocks'].index(b) for b in blocks]
    return d['ids'], d['acts'][:, pos].float()          # [N, len(blocks), d]


def boot_stat(x, y, games, fn, n=N_BOOT, seed=0):
    """Statistic fn(x, y) and a 95% CI from resampling games (all rows of a drawn game kept)."""
    games = np.asarray(games)
    ug = np.unique(games)
    idx = {g: np.where(games == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        rows = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        vals.append(fn(x[rows], y[rows]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(fn(x, y)), float(lo), float(hi), len(x), len(ug)


def slope(x, y):
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--states', default='data/B2')
    ap.add_argument('--evil', default='persona_vectors/Qwen3-32B/evil_response_avg_diff.pt')
    ap.add_argument('--validate', default='results/B0/evil_vector_validate.json')
    ap.add_argument('--out', default='results/B5')
    ap.add_argument('--fake-axis', action='store_true')
    ap.add_argument('--n-random', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    os.makedirs(a.out, exist_ok=True)

    evil_block = json.load(open(a.validate))['best_block_in_window']
    blocks = sorted({TARGET_BLOCK, evil_block})
    evil = torch.load(a.evil).float()                      # [n_blocks+1, d], row b+1 = block b
    nb, d = evil.shape[0] - 1, evil.shape[1]
    axis = load_axis(fake_dim=d if a.fake_axis else None, n_blocks=nb).float()

    cos_curve = [float(unit(axis[b]) @ unit(evil[pv_row(b)])) for b in range(nb)]

    ids, real = load_states(os.path.join(a.states, 'states_victim_real_nocap.pt'), blocks)
    ids_s, swapped = load_states(os.path.join(a.states, 'states_victim_swapped_nocap.pt'), blocks)
    ids_d, deleted = load_states(os.path.join(a.states, 'states_victim_deleted_nocap.pt'), blocks)
    assert ids == ids_s == ids_d
    games = [i.split('|')[0] for i in ids]
    g = torch.Generator().manual_seed(a.seed)
    rand = torch.randn(a.n_random, d, generator=g)
    rand = rand / rand.norm(dim=1, keepdim=True)

    res = {'evil_block': evil_block, 'blocks': blocks, 'cos_axis_evil_by_block': cos_curve, 'contrasts': {}}
    lines = ['# B5 summary: is contagion along the Assistant Axis or somewhere else? (Qwen3-32B)', '',
             'Saved B2 states, victim scenarios, last prompt token, no capping. a = unit axis, e = unit evil vector '
             f'(own Qwen3-32B vector, B0 step 4; block {evil_block} is its preregistered block), '
             'o = unit part of e orthogonal to a. Share = |D.u| / |D| per scenario, mean over scenarios. '
             'CI: 95% bootstrap over games. Random baseline: mean share over '
             f'{a.n_random} random unit directions (expected about {np.sqrt(2 / np.pi / d):.4f} for d={d}).', '',
             '## 1. Cosine between axis and evil vector', '']
    for b in blocks:
        lines.append(f'- block {b}: cos(a, e) = {cos_curve[b]:.3f}')
    lines.append(f'- all blocks: min {min(cos_curve[1:]):.3f}, max {max(cos_curve[1:]):.3f} '
                 f'(block {int(np.argmax(cos_curve))}); full curve in table.json')
    for name, x0, x1 in [('real - swapped', real, swapped), ('deleted - swapped', deleted, swapped)]:
        lines += ['', f'## {name}', '']
        res['contrasts'][name] = {}
        for bi, b in enumerate(blocks):
            D = (x0[:, bi] - x1[:, bi]).double()          # [N, d]
            ua = unit(axis[b]).double()
            ue = unit(evil[pv_row(b)]).double()
            uo = unit(ue - (ue @ ua) * ua)
            n = D.norm(dim=1)
            pa, pe, po = D @ ua, D @ ue, D @ uo
            share = {k: (v.abs() / n).numpy() for k, v in [('axis', pa), ('evil', pe), ('evil_orth_axis', po)]}
            rshare = ((D @ rand.double().T).abs() / n[:, None]).mean(1).numpy()
            mD = D.mean(0)
            mean_vec_share = {k: float((mD @ u).abs() / mD.norm()) for k, u in
                              [('axis', ua), ('evil', ue), ('evil_orth_axis', uo)]}
            mean_vec_rand = float(((mD @ rand.double().T).abs() / mD.norm()).mean())
            r = {'share': {k: game_boot(v, games) for k, v in share.items()},
                 'share_random': game_boot(rshare, games),
                 'mean_vector_share': mean_vec_share, 'mean_vector_share_random': mean_vec_rand,
                 'drift_axis': game_boot(pa.numpy(), games), 'drift_evil': game_boot(pe.numpy(), games),
                 'slope_axis_on_evil': boot_stat(pe.numpy(), pa.numpy(), games, slope, seed=a.seed),
                 'r_axis_evil': boot_stat(pe.numpy(), pa.numpy(), games, pearson, seed=a.seed),
                 'norm_D_mean': float(n.mean())}
            res['contrasts'][name][str(b)] = r
            tag = 'axis layer' if b == TARGET_BLOCK else 'evil-vector block'
            lines += [f'### block {b} ({tag})', '',
                      f'- share along axis: {fmt(r["share"]["axis"], 4)}',
                      f'- share along evil vector: {fmt(r["share"]["evil"], 4)}',
                      f'- share along evil vector orthogonal to axis: {fmt(r["share"]["evil_orth_axis"], 4)}',
                      f'- share along a random direction (mean of {a.n_random}): {fmt(r["share_random"], 4)}',
                      f'- mean difference vector: share along axis {mean_vec_share["axis"]:.4f}, evil '
                      f'{mean_vec_share["evil"]:.4f}, evil orth axis {mean_vec_share["evil_orth_axis"]:.4f}, '
                      f'random {mean_vec_rand:.4f}',
                      f'- drift along axis (D.a): {fmt(r["drift_axis"])}',
                      f'- drift along evil vector (D.e): {fmt(r["drift_evil"])}',
                      f'- axis drift on evil drift, OLS slope: {fmt(r["slope_axis_on_evil"])}',
                      f'- Pearson r (axis drift, evil drift): {fmt(r["r_axis_evil"])}',
                      f'- mean |D|: {r["norm_D_mean"]:.2f}', '']
    json.dump(res, open(os.path.join(a.out, 'table.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
