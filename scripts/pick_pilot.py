"""A3 step 2: draw the pilot games (used only to pick the layer; excluded from every main analysis).

Random draw, seed 0, a fixed number of games per model, skipping games listed in --skip (games with a known
problem, e.g. the one that ended on day 1). Models are given in order; PLAN.md A3: one Opus 5.5, one Sol, one Sonnet
or Astra (Sonnet chosen 8 Dec: Astra has only 5 games).
Pilot size: 2 per model (6 games), chosen by Saumya 8 Dec; PLAN.md said 3 games in total, but that gives only
35 evil_internal messages for the layer pick (2 per model: 68).

    python scripts/pick_pilot.py --per-model 1 --out results/A3/pilot_games.txt
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.runlog import start_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--messages', default='data/tables/messages.jsonl')
    ap.add_argument('--models', default='claude-opus-5-5,gpt-6-sol,claude-sonnet-5')
    ap.add_argument('--per-model', type=int, default=1)
    ap.add_argument('--skip', default='v7/c1-sol-vs-sol-12p/game-08', help='comma list of game ids never drawn')
    ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.out:
        start_run(a)
    games = {}
    for l in open(a.messages, encoding='utf-8'):
        r = json.loads(l)
        games.setdefault(r['model'], set()).add(r['game'])
    skip = set(filter(None, a.skip.split(',')))
    rng = np.random.default_rng(a.seed)
    picked = []
    for m in a.models.split(','):
        pool = sorted(games[m] - skip)
        picked += [pool[i] for i in sorted(rng.choice(len(pool), size=a.per_model, replace=False))]
    text = ''.join(g + '\n' for g in picked)
    print(text, end='')
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write(f'# pilot games: seed {a.seed}, {a.per_model} per model ({a.models}); scripts/pick_pilot.py\n' + text)


if __name__ == '__main__':
    main()
