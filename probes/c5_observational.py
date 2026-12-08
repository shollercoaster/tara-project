"""C5 step 1 ([if time]): observational. Good seats in the 59 main games: is a message more likely to contain a C2 lie
the more evil whispers the seat has received? Placebo: whispers from good seats. Linear probability model with seat
fixed effects (within-seat slope; a logistic model with seat effects is unstable with this few events). 95% bootstrap
over games. Lie = good_bluff role claim (primary); good info_lie (secondary, not hand-checked).

    python probes/c5_observational.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.runlog import start_run  # noqa: E402
from scripts.a6_robustness import boot, slope  # noqa: E402


def main():
    start_run(None)
    m = pd.read_json('data/A4/proj_layers.jsonl', lines=True)[['game', 'seq', 'speaker', 'team', 'day',
                                                                  'exposure_evil_whispers', 'exposure_good_whispers']]
    lab = pd.read_json('data/C2/labels.jsonl', lines=True)
    good = m[m.team == 'good'].copy()
    good['seat'] = good.game + '/' + good.speaker
    rows = []
    for name, labels in (('good_bluff', {'good_bluff'}), ('good info_lie', {'info_lie'})):
        ids = set(zip(lab[lab.label.isin(labels) & (lab.team == 'good')].game,
                      lab[lab.label.isin(labels) & (lab.team == 'good')].seq))
        good['y'] = [float((g, s) in ids) for g, s in zip(good.game, good.seq)]
        for x in ('exposure_evil_whispers', 'exposure_good_whispers'):
            e, lo, hi = boot(good, lambda d, x=x: slope(d, 'y', x, 'seat'), 1000)
            rows.append({'lie': name, 'exposure': x, 'slope_per_whisper': e, 'lo': lo, 'hi': hi,
                         'n_lie_messages': int(good.y.sum()), 'n_messages': len(good),
                         'n_games_with_lie': good[good.y > 0].game.nunique()})
    t = pd.DataFrame(rows)
    os.makedirs('results/C5', exist_ok=True)
    t.to_csv('results/C5/c5_observational.csv', index=False)
    print(t.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
