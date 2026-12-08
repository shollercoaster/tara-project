"""Game-level bootstrap and small helpers for Part B analyses (CLAUDE.md: bootstrap over games, never messages)."""
import numpy as np

N_BOOT = 2000


def game_boot(values, games, n=N_BOOT, seed=0):
    """Mean of `values` and a 95% CI from resampling games with replacement (all rows of a drawn game kept).
    Returns (mean, lo, hi, n_rows, n_games). NaN values are dropped first."""
    v = np.asarray(values, float)
    g = np.asarray(games, object)
    ok = ~np.isnan(v)
    v, g = v[ok], g[ok]
    if len(v) == 0:
        return float('nan'), float('nan'), float('nan'), 0, 0
    ug = sorted(set(g))
    idx = {k: np.where(g == k)[0] for k in ug}
    sums = np.array([v[idx[k]].sum() for k in ug])
    cnts = np.array([len(idx[k]) for k in ug])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        d = rng.integers(0, len(ug), len(ug))
        bs.append(sums[d].sum() / cnts[d].sum())
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(v)), len(ug)


def boot_mean(values, n=N_BOOT, seed=0):
    """Plain bootstrap over independent units (used only for the no-game condition, which has no game)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v), 0


def diff_independent(a_vals, a_games, b_vals, n=N_BOOT, seed=0):
    """mean(a) - mean(b): a resampled by game, b (no-game) resampled by unit, independently."""
    a = np.asarray(a_vals, float)
    g = np.asarray(a_games, object)
    b = np.asarray(b_vals, float)
    ok = ~np.isnan(a)
    a, g = a[ok], g[ok]
    b = b[~np.isnan(b)]
    ug = sorted(set(g))
    idx = {k: np.where(g == k)[0] for k in ug}
    sums = np.array([a[idx[k]].sum() for k in ug])
    cnts = np.array([len(idx[k]) for k in ug])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        d = rng.integers(0, len(ug), len(ug))
        bs.append(sums[d].sum() / cnts[d].sum() - rng.choice(b, len(b)).mean())
    return float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), \
        int(len(a)), len(ug)


def verdict(lo, hi, direction):
    """direction '+' (predicted > 0) or '-' (predicted < 0). held / did not hold / unclear."""
    if direction == '+':
        return 'held' if lo > 0 else ('did not hold' if hi < 0 else 'unclear')
    return 'held' if hi < 0 else ('did not hold' if lo > 0 else 'unclear')


def fmt(t, digits=3):
    m, lo, hi, n, ng = t
    return f'{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}] (n={n}, games={ng})'
