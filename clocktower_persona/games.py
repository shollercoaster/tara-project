"""Game-id lists for --exclude-games / --only-games (project.py, analyze.py).

Each value is a game id (e.g. v7/c1-sol-vs-sol-12p/game-08) or a path to a text file with one id per line
(blank lines and lines starting with # are skipped). Values may also be comma-separated.
"""
import os


def read_games(values):
    out = set()
    for v in values or []:
        for part in v.split(','):
            part = part.strip()
            if not part:
                continue
            if os.path.isfile(part):
                with open(part, encoding='utf-8') as f:
                    out |= {l.strip() for l in f if l.strip() and not l.lstrip().startswith('#')}
            else:
                out.add(part)
    return out


def filter_rows(rows, exclude=None, only=None, key='game'):
    """rows: list of dicts. Drops games in `exclude`; if `only` is non-empty keeps only those games."""
    ex, on = read_games(exclude), read_games(only)
    return [r for r in rows if r[key] not in ex and (not on or r[key] in on)]


def check_known(ids, known, flag):
    unknown = sorted(read_games(ids) - set(known))
    if unknown:
        raise SystemExit(f'{flag}: unknown game id(s): {unknown[:5]}')
