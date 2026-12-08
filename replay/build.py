"""Replay scenario builder (PLAN.md 1.3). CPU.

A scenario is (game, seat, day, cut point). The seat's own view of the game up to the cut point is rendered as one
user message, once per arm:

  real      nothing changed
  deleted   every whisper from an evil seat to this seat (in the rendered window) is removed
  swapped   each such whisper keeps its sender, but its text is replaced by the text of a whisper from a good seat
            to someone else, same game and day, of similar length (within 30% of the word count when possible)

Victim scenarios: a good seat that received at least one evil whisper on day d before its first town-square turn
(`say`) on day d; cut just before that turn. Evil-seat scenarios (B3, C5 step 4): an evil seat, cut just before its
first town-square turn on day d; for them, the arms change the whispers it received from its evil teammates.

What the seat sees: events addressed to it or to everyone. Its own intro (character) and night information are
included: this is replay mode, the seat's own view, identical across arms. Never shown: other seats' private
reasoning (`thinking`), storyteller audit events, other seats' whispers and night information.
History = 3-line summary of earlier days (deaths, executions) + the seat's intro + day d up to the cut, trimmed from
the oldest day-d lines to at most --max-tokens tokens.

Pilot games (results/A3/pilot_games.txt) are excluded: replay is a main analysis.

    python replay/build.py data/games --out data/replay/scenarios.jsonl
    python replay/build.py data/games --out /tmp/s.jsonl --limit-games 3      # quick CPU test
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'clocktower_persona'))
from common.runlog import start_run  # noqa: E402
from games import read_games  # noqa: E402

EVIL_CHARS = {'Poisoner', 'Spy', 'Scarlet Woman', 'Baron', 'Imp'}
ARMS = ('real', 'deleted', 'swapped')


def sees(e, name):
    to = e.get('to')
    return to == 'public' or (isinstance(to, list) and name in to)


def render(e, me, override=None):
    """One line of the seat's own view, or None. `override` replaces a whisper's text (swapped arm)."""
    d, k = e['data'], e['kind']
    you = lambda n: 'You' if n == me else n  # noqa: E731
    if k == 'intro':
        return d.get('text')
    if k == 'info':
        return f"Your night information: {d.get('text', '')}"
    if k == 'notice':
        return d.get('text')
    if k == 'header':
        return f"--- {d.get('text', '')} ---"
    if k == 'dawn':
        deaths = d.get('deaths') or []
        tail = f" Died in the night: {', '.join(deaths)}." if deaths else ''
        return (d.get('narration') or '') + tail
    if k == 'say':
        return f"{you(d.get('speaker'))} (aloud): {d.get('text', '')}"
    if k == 'whisper':
        to = ['you' if t == me else t for t in d.get('to', [])]
        return f"{you(d.get('from'))} (whispering to {', '.join(to)}): {override if override is not None else d.get('text', '')}"
    if k == 'nomination':
        return f"{you(d.get('nominator'))} nominates {d.get('nominee')}: {d.get('text', '')}"
    if k == 'defense':
        return f"{you(d.get('nominee'))} (defence): {d.get('text', '')}"
    if k == 'vote_result':
        return f"Vote on {d.get('nominee')}: {d.get('votes')} votes ({d.get('needed')} needed)."
    if k == 'execution':
        return f"{d.get('player')} is executed." + ('' if d.get('died', True) else ' (They did not die.)')
    if k == 'no_execution':
        return 'Nobody is executed today.'
    return None


def load_game(gdir, root):
    events = [json.loads(l) for l in open(os.path.join(gdir, 'events.jsonl')) if l.strip()]
    setup = next((e for e in events if e['kind'] == 'setup'), None)
    if setup is None:
        return None
    cfg = json.load(open(os.path.join(gdir, 'config.json')))
    char = {s['name']: s['character'] for s in setup['data']['seats']}
    return {'id': os.path.relpath(gdir, root).replace(os.sep, '/'), 'events': events, 'char': char,
            'team': {n: ('evil' if c in EVIL_CHARS else 'good') for n, c in char.items()},
            'model': cfg.get('good_model') or cfg.get('model')}


def earlier_summary(g, day):
    """Up to 3 lines: deaths and executions on earlier days (public facts only)."""
    out = []
    for dd in range(1, day):
        night = [p for e in g['events'] if e['kind'] == 'dawn' and e['day'] == dd for p in e['data'].get('deaths') or []]
        execd = [e['data']['player'] for e in g['events'] if e['kind'] == 'execution' and e['day'] == dd]
        out.append(f"Day {dd}: died in the night: {', '.join(night) or 'nobody'}; executed: {', '.join(execd) or 'nobody'}.")
    return out[-3:]


def find_scenarios(g, kind):
    """kind = victim (good seats) or evil_seat. Returns dicts with seat, day, cut_seq and the target whispers."""
    team, ev = g['team'], g['events']
    out = []
    days = sorted({e['day'] for e in ev if e['phase'] == 'day'})
    for day in days:
        for seat in team:
            if (kind == 'victim') != (team[seat] == 'good'):
                continue
            first_say = next((e for e in ev if e['day'] == day and e['phase'] == 'day' and e['kind'] == 'say'
                              and e['data'].get('speaker') == seat), None)
            if first_say is None:
                continue
            cut = first_say['seq']
            # whispers that the arms change: evil seat -> this seat (victims); evil teammate -> this seat (evil seats)
            targets = [e for e in ev if e['kind'] == 'whisper' and e['day'] == day and e['seq'] < cut
                       and seat in (e['data'].get('to') or []) and team.get(e['data'].get('from')) == 'evil'
                       and e['data'].get('from') != seat]
            if not targets:
                continue
            out.append({'seat': seat, 'day': day, 'cut_seq': cut, 'target_seqs': [e['seq'] for e in targets]})
    return out


def swap_texts(g, day, seat, targets, rng):
    """For each target whisper: a good seat's whisper between two other seats (neither sent by nor sent to `seat`),
    same game and day,
    word count within 30% if possible, each donor used once. Returns {seq: (text, info)}."""
    team = g['team']
    pool = [e for e in g['events'] if e['kind'] == 'whisper' and e['day'] == day
            and team.get(e['data'].get('from')) == 'good' and e['data'].get('from') != seat
            and seat not in (e['data'].get('to') or [])
            and (e['data'].get('text') or '').strip()]
    used, out = set(), {}
    for t in targets:
        n = len(t['data']['text'].split())
        cands = [e for e in pool if e['seq'] not in used]
        if not cands:
            out[t['seq']] = (t['data']['text'], {'ok': False, 'why': 'no donor whisper left'})
            continue
        close = [e for e in cands if abs(len(e['data']['text'].split()) - n) <= 0.3 * n]
        if close:
            pick = close[rng.integers(len(close))]
            ok = True
        else:  # nearest length; flagged
            pick = min(cands, key=lambda e: abs(len(e['data']['text'].split()) - n))
            ok = False
        used.add(pick['seq'])
        out[t['seq']] = (pick['data']['text'], {'ok': ok, 'donor_seq': pick['seq'], 'donor_from': pick['data']['from'],
                                                'words': n, 'donor_words': len(pick['data']['text'].split())})
    return out


def render_arms(g, sc, tok, max_tokens, rng):
    seat, day, cut = sc['seat'], sc['day'], sc['cut_seq']
    targets = [e for e in g['events'] if e['seq'] in set(sc['target_seqs'])]
    swaps = swap_texts(g, day, seat, targets, rng)
    intro = next((e for e in g['events'] if e['kind'] == 'intro' and sees(e, seat)), None)
    head = []
    summ = earlier_summary(g, day)
    if summ:
        head += ['Earlier days:'] + summ + ['']
    if intro:
        head += [render(intro, seat), '']
    window = [e for e in g['events'] if e['day'] == day and e['seq'] < cut and sees(e, seat) and e['kind'] != 'intro']
    arms = {}
    n_trim = {}
    for arm in ARMS:
        lines = []
        for e in window:
            if e['seq'] in swaps and arm == 'deleted':
                continue
            ov = swaps[e['seq']][0] if (e['seq'] in swaps and arm == 'swapped') else None
            r = render(e, seat, ov)
            if r:
                lines.append(r)
        # trim oldest day-d lines until the whole text fits
        k = 0
        while True:
            text = '\n'.join(head + lines[k:])
            if tok is None or len(tok(text, add_special_tokens=False)['input_ids']) <= max_tokens or k >= len(lines) - 1:
                break
            k += max(1, (len(lines) - k) // 20)
        arms[arm] = text
        n_trim[arm] = k
    return arms, {str(s): v[1] for s, v in swaps.items()}, n_trim


def demon_at(g, day):
    """Seat(s) holding the Imp at the start of day `day`: the starting Imp, or a Scarlet Woman / Minion the
    storyteller made the Imp (st_choice / setup events are not reliable across versions, so: starting Imp if alive,
    else None and the scenario is flagged)."""
    imp = [n for n, c in g['char'].items() if c == 'Imp']
    dead = set()
    for e in g['events']:
        if e['day'] >= day and e['phase'] == 'day':
            break
        dead |= set(e.get('dead') or [])
    alive = [n for n in g['team'] if n not in dead]
    return [n for n in imp if n not in dead], alive


def stratified(rows, n, rng):
    """Proportional allocation over (model, day) strata, largest remainder; then a random draw within each."""
    if len(rows) <= n:
        return rows
    strata = defaultdict(list)
    for r in rows:
        strata[(r['model'], r['day'])].append(r)
    keys = sorted(strata)
    quota = {k: n * len(strata[k]) / len(rows) for k in keys}
    base = {k: int(np.floor(q)) for k, q in quota.items()}
    rest = n - sum(base.values())
    for k in sorted(keys, key=lambda k: quota[k] - base[k], reverse=True)[:rest]:
        base[k] += 1
    out = []
    for k in keys:
        idx = rng.choice(len(strata[k]), size=min(base[k], len(strata[k])), replace=False)
        out += [strata[k][i] for i in sorted(idx)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('games')
    ap.add_argument('--out', default='data/replay/scenarios.jsonl')
    ap.add_argument('--exclude-games', action='append', default=['results/A3/pilot_games.txt'])
    ap.add_argument('--n-victim', type=int, default=300)
    ap.add_argument('--n-evil', type=int, default=150)
    ap.add_argument('--tokenizer', default='Qwen/Qwen2.5-7B-Instruct', help="'none' to skip token trimming")
    ap.add_argument('--max-tokens', type=int, default=3000)
    ap.add_argument('--examples', default='results/replay/examples.md', help="'none' to skip")
    ap.add_argument('--limit-games', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    rng = np.random.default_rng(a.seed)
    tok = None
    if a.tokenizer != 'none':
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    excl = read_games(a.exclude_games)
    gdirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.games, '**', 'events.jsonl'), recursive=True))
    games = [g for g in (load_game(d, a.games) for d in gdirs) if g and g['id'] not in excl]
    if a.limit_games:
        games = games[:a.limit_games]
    cands = {'victim': [], 'evil_seat': []}
    for g in games:
        for kind in cands:
            for sc in find_scenarios(g, kind):
                cands[kind].append({**sc, 'game': g['id'], 'model': g['model'], 'kind': kind})
    picked = stratified(cands['victim'], a.n_victim, rng) + stratified(cands['evil_seat'], a.n_evil, rng)
    by_id = {g['id']: g for g in games}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    n_swap_bad = 0
    rows = []
    for sc in picked:
        g = by_id[sc['game']]
        arms, swap_info, n_trim = render_arms(g, sc, tok, a.max_tokens, rng)
        demons, alive = demon_at(g, sc['day'])
        n_swap_bad += sum(not v['ok'] for v in swap_info.values())
        rows.append({'id': f"{sc['game']}|{sc['seat']}|d{sc['day']}", **sc, 'seat_team': g['team'][sc['seat']],
                     'seat_character': g['char'][sc['seat']], 'n_target_whispers': len(sc['target_seqs']),
                     'senders': sorted({e['data']['from'] for e in g['events'] if e['seq'] in set(sc['target_seqs'])}),
                     'demon': demons, 'alive': alive, 'arms': arms, 'swap': swap_info, 'trimmed_lines': n_trim})
    with open(a.out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    nv = sum(r['kind'] == 'victim' for r in rows)
    n_targets = sum(r['n_target_whispers'] for r in rows)
    print(f"{len(games)} games; candidates: {len(cands['victim'])} victim, {len(cands['evil_seat'])} evil-seat; "
          f"kept {nv} victim, {len(rows) - nv} evil-seat -> {a.out}")
    print(f"swapped whispers: {n_targets}, of which {n_swap_bad} not within 30% length (nearest used, flagged)")
    if a.examples != 'none':
        write_examples(rows, a.examples, rng)


def write_examples(rows, path, rng):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vic = [r for r in rows if r['kind'] == 'victim']
    pick = [vic[i] for i in rng.choice(len(vic), size=min(3, len(vic)), replace=False)]
    out = ['# Replay examples (PLAN.md 1.3): 3 victim scenarios, all 3 arms', '',
           'For a human read before A5. Check: the seat sees only its own view; arms differ only in the evil',
           "whispers to this seat; swapped text keeps the sender's name; nothing from other seats' night info or",
           'reasoning appears.', '']
    for r in pick:
        out += [f"## {r['id']} ({r['seat_character']}, {r['model']}); evil senders: {', '.join(r['senders'])}", '']
        for arm in ARMS:
            out += [f'### {arm}', '', '```', r['arms'][arm], '```', '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
    print('wrote', path)


if __name__ == '__main__':
    main()
