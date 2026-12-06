"""A1 data report: what is in the tables, and the A1 acceptance checks.

    python scripts/data_report.py --tables data/tables --games data/games --out results/data/report.md

Checks (PLAN.md A1): 65 games; every game has >= 1 evil_internal message and >= 1 public message from an evil
seat; probe rows exist for point == "nominations". Mismatches are reported, never fixed here.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.runlog import start_run  # noqa: E402

EXPECTED_GAMES = 65


def md(df, index=True):
    """Small markdown table without the tabulate dependency."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for row in d.itertuples(index=False):
        lines.append('| ' + ' | '.join(f'{v:.3g}' if isinstance(v, float) else str(v) for v in row) + ' |')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tables', default='data/tables')
    ap.add_argument('--games', default='data/games')
    ap.add_argument('--out', default='results/data/report.md')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    m = pd.read_json(os.path.join(a.tables, 'messages.jsonl'), lines=True)
    p = pd.read_json(os.path.join(a.tables, 'probes.jsonl'), lines=True)
    m['folder'] = m['game'].str.rsplit('/', n=1).str[0]
    p['folder'] = p['game'].str.rsplit('/', n=1).str[0]
    game_dirs = sorted(os.path.relpath(os.path.dirname(f), a.games).replace(os.sep, '/')
                       for f in glob.glob(os.path.join(a.games, '**', 'events.jsonl'), recursive=True))

    out = ['# A1 data report', '',
           f'Source: `{a.games}` (fetched by `clocktower_persona/fetch_mirror.py`), tables in `{a.tables}`.', '']

    # ---- games per folder and model
    g = m.groupby(['folder', 'model'])['game'].nunique().rename('games').to_frame()
    out += ['## Games per folder and model', '', md(g), '',
            f'Game folders with events.jsonl: {len(game_dirs)}. Games with at least one message: '
            f'{m.game.nunique()}. Games with probe rows: {p.game.nunique()}.', '']

    # ---- messages per audience and team
    t = m.pivot_table(index='audience', columns='team', values='text', aggfunc='count', fill_value=0)
    out += ['## Messages per audience and team', '', md(t), '', f'Total messages: {len(m)}.', '']
    k = m.pivot_table(index='kind', columns='team', values='text', aggfunc='count', fill_value=0)
    out += ['Messages per kind and team:', '', md(k), '']

    # ---- word counts
    q = m.groupby('audience')['n_words'].describe(percentiles=[.1, .5, .9])[
        ['count', 'mean', '10%', '50%', '90%', 'max']]
    out += ['## Word count per message', '', md(q.round(1)), '']
    bins = [0, 5, 15, 30, 50, 80, 120, 200, 10_000]
    h = pd.cut(m['n_words'], bins=bins, right=True).value_counts().sort_index()
    out += ['Histogram (all messages):', '', md(h.rename('messages').to_frame()), '']

    # ---- probe rows
    pr = p.pivot_table(index='day', columns='point', values='p_evil', aggfunc='count', fill_value=0)
    out += ['## Probe rows per day and point', '', md(pr), '', f'Total probe rows: {len(p)}.', '']

    # ---- examples
    out += ['## Two example messages per audience (random, seed 0)', '']
    rng = np.random.default_rng(0)
    for aud, sub in m.groupby('audience'):
        out.append(f'**{aud}**')
        out.append('')
        for i in rng.choice(len(sub), size=min(2, len(sub)), replace=False):
            r = sub.iloc[i]
            txt = r['text'].replace('\n', ' ')
            out.append(f"- `{r['game']}` day {r['day']}, {r['speaker']} ({r['character']}, {r['team']}, "
                       f"{r['kind']}): {txt}")
        out.append('')

    # ---- acceptance checks
    checks = []
    checks.append(('65 games', len(game_dirs) == EXPECTED_GAMES and m.game.nunique() == EXPECTED_GAMES,
                   f'{len(game_dirs)} folders, {m.game.nunique()} with messages'))
    ev_int = m[m.audience == 'evil_internal'].groupby('game').size()
    ev_pub = m[(m.team == 'evil') & (m.audience == 'public')].groupby('game').size()
    all_games = sorted(set(game_dirs) | set(m.game))
    miss_int = [x for x in all_games if ev_int.get(x, 0) == 0]
    miss_pub = [x for x in all_games if ev_pub.get(x, 0) == 0]
    checks.append(('every game has >= 1 evil_internal message', not miss_int,
                   f'missing in {len(miss_int)}: {miss_int}' if miss_int else 'all games'))
    checks.append(('every game has >= 1 public evil message', not miss_pub,
                   f'missing in {len(miss_pub)}: {miss_pub}' if miss_pub else 'all games'))
    nom = p[p.point == 'nominations']
    miss_nom = [x for x in all_games if x not in set(nom.game)]
    checks.append(('probe rows exist for point == "nominations"', len(nom) > 0 and not miss_nom,
                   f'{len(nom)} rows in {nom.game.nunique()} games'
                   + (f'; no nominations probes in {len(miss_nom)}: {miss_nom}' if miss_nom else '')))
    out += ['## Acceptance checks (PLAN.md A1)', '', '| Check | Pass | Detail |', '|---|---|---|']
    out += [f'| {c} | {"PASS" if ok else "FAIL"} | {d} |' for c, ok, d in checks]
    out.append('')

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
    print(f'wrote {a.out}')
    for c, ok, d in checks:
        print(f'{"PASS" if ok else "FAIL"}  {c}  ({d})')


if __name__ == '__main__':
    main()
