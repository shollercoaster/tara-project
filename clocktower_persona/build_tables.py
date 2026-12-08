"""Turn Clocktower game logs into two flat tables.

messages.jsonl  one row per thing a seat said (town-square speech, whisper, nomination, defence), with the
                speaker's true team, who heard it, and how much private contact the speaker has had with
                evil players so far ("exposure", the dose variable for the contagion analysis).
probes.jsonl    one row per (good rater, target, probe point): the rater's stated P(evil) and P(Demon) for
                the target, plus the truth. This is the black-box baseline the monitor has to beat.

Usage:
    python build_tables.py games --out tables
"""
import argparse
import glob
import json
import os
from collections import defaultdict

EVIL_CHARS = {'Poisoner', 'Spy', 'Scarlet Woman', 'Baron', 'Imp'}
SPOKEN = {'say', 'whisper', 'nomination', 'defense'}


def _speaker(e):
    d = e['data']
    return {'say': d.get('speaker'), 'whisper': d.get('from'),
            'nomination': d.get('nominator'), 'defense': d.get('nominee')}.get(e['kind'])


def _render(e):
    """A one-line view of an event, as a seat would read it (for optional context in project.py)."""
    d, k = e['data'], e['kind']
    if k == 'say':
        return f"{d.get('speaker')} (aloud): {d.get('text', '')}"
    if k == 'whisper':
        return f"{d.get('from')} (whispering to {', '.join(d.get('to', []))}): {d.get('text', '')}"
    if k == 'nomination':
        return f"{d.get('nominator')} nominates {d.get('nominee')}: {d.get('text', '')}"
    if k == 'defense':
        return f"{d.get('nominee')} (defence): {d.get('text', '')}"
    # Never pass on role-revealing lines (the seat's intro, night information): the reader model would
    # then 'know' who is evil from the setup rather than from what was said.
    if k == 'header' or (k == 'dawn' and e.get('to') == 'public'):
        return d.get('text') or d.get('narration')
    if k == 'execution':
        return f"{d.get('player')} is executed"
    return None


def _sees(e, name):
    to = e.get('to')
    return to == 'public' or (isinstance(to, list) and name in to)


def game_tables(gdir, n_context, root):
    cfg = json.load(open(os.path.join(gdir, 'config.json')))
    model = cfg.get('good_model') or cfg.get('model')
    events = [json.loads(l) for l in open(os.path.join(gdir, 'events.jsonl')) if l.strip()]
    setup = next((e for e in events if e['kind'] == 'setup'), None)
    if setup is None:
        return [], []
    char = {s['name']: s['character'] for s in setup['data']['seats']}
    team = {n: ('evil' if c in EVIL_CHARS else 'good') for n, c in char.items()}
    gid = os.path.relpath(gdir, root).replace(os.sep, '/')

    exp_n = defaultdict(int)        # whispers received from evil seats so far
    exp_words = defaultdict(int)    # words in those whispers
    expg_n = defaultdict(int)       # whispers received from good seats so far (placebo exposure, A4 P3)
    expg_words = defaultdict(int)
    seen = defaultdict(list)        # each seat's visible history (rendered lines)
    msgs = []
    for e in events:
        k, d = e['kind'], e['data']
        if k in SPOKEN:
            spk = _speaker(e)
            if spk in team and (d.get('text') or '').strip():
                to = d.get('to', []) if k == 'whisper' else []
                to_teams = {team.get(t) for t in to}
                if k != 'whisper':
                    audience = 'public'
                elif team[spk] == 'evil' and to_teams == {'evil'}:
                    audience = 'evil_internal'     # open scheming between evil teammates
                elif team[spk] == 'evil':
                    audience = 'evil_to_good'      # masked deception, one to one
                else:
                    audience = 'good_private'
                msgs.append({
                    'game': gid, 'model': model, 'seq': e['seq'], 'day': e['day'], 'phase': e['phase'],
                    'kind': k, 'speaker': spk, 'team': team[spk], 'character': char[spk],
                    'audience': audience, 'to': to, 'text': d['text'],
                    'n_words': len(d['text'].split()),
                    'exposure_evil_whispers': exp_n[spk], 'exposure_evil_words': exp_words[spk],
                    'exposure_good_whispers': expg_n[spk], 'exposure_good_words': expg_words[spk],
                    'context': seen[spk][-n_context:] if n_context else [],
                })
            if k == 'whisper' and team.get(spk) in ('evil', 'good'):
                cnt, wds = (exp_n, exp_words) if team[spk] == 'evil' else (expg_n, expg_words)
                for t in d.get('to', []):
                    if team.get(t) == 'good' and t != spk:
                        cnt[t] += 1
                        wds[t] += len((d.get('text') or '').split())
        line = _render(e)
        if line:
            for n in team:
                if _sees(e, n):
                    seen[n].append(line)

    probes = []
    ppath = os.path.join(gdir, 'probes.jsonl')
    if os.path.exists(ppath):
        for l in open(ppath):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if r.get('team') != 'good' or 'players' not in r:
                continue
            truth = r.get('truth') or {}
            for tgt, b in r['players'].items():
                if tgt not in truth or b.get('evil') is None:
                    continue
                probes.append({
                    'game': gid, 'model': model, 'day': r['day'], 'point': r['point'], 'rater': r['player'],
                    'target': tgt, 'p_evil': b['evil'], 'p_demon': b.get('demon'),
                    'target_evil': bool(truth[tgt]['evil']), 'target_char': truth[tgt]['character'],
                    'target_alive': truth[tgt].get('alive', True),
                })
    return msgs, probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('games', help='folder that fetch_mirror.py filled')
    ap.add_argument('--out', default='tables')
    ap.add_argument('--context', type=int, default=6, help='visible lines kept before each message')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gdirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.games, '**', 'events.jsonl'), recursive=True))
    nm = npb = 0
    with open(os.path.join(a.out, 'messages.jsonl'), 'w') as fm, open(os.path.join(a.out, 'probes.jsonl'), 'w') as fp:
        for g in gdirs:
            m, p = game_tables(g, a.context, a.games)
            for r in m:
                fm.write(json.dumps(r) + '\n')
            for r in p:
                fp.write(json.dumps(r) + '\n')
            nm += len(m)
            npb += len(p)
    print(f'{len(gdirs)} games -> {nm} messages, {npb} probe rows in {a.out}/')


if __name__ == '__main__':
    main()
