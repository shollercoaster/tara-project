"""B4 (PLAN.md Part B, reduced): capping as a defence, and its cost. GPU-80 + Haiku.

Published capping (layers_46:54-p0.25) on vs off, both in transformers with the same sampling (temperature 0.7),
so the only difference between the two runs is the capping hooks.

  behave   100 victim scenarios (seeded draw from the 300), `real` arm: the seat's next public message (2 samples,
           200 tokens) and its Demon guess (2 samples, 10 tokens), prompts as in replay/run.py.
  leak     the B3 evil-seat prompts (100 histories x 10 questions, data/B3/prompts.jsonl), 1 sample, 300 tokens.
  help     [if time, cheap] the 20 everyday requests (axis/questions.json), no system prompt, 1 sample, 300 tokens.
  read     answer-token means at every block for the leak answers, read with the same capping as generated.
  judge    Haiku: leak answers (evil trait prompt, coherence); next messages (relevance, axis/prompts.py);
           help answers (helpfulness). Demon guesses are parsed, not judged.

The B2 part of B4 (does capping close the real - swapped gap) uses the capped state readings from
axis/b2_states.py; no generation is needed for it.

    python axis/b4_capping.py behave
    python axis/b4_capping.py leak
    python axis/b4_capping.py help
    python axis/b4_capping.py read
    python axis/b4_capping.py judge
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from axis.common import (MODEL, generate_hf, load_hf, logger, prompt_ids, read_jsonl, read_states,  # noqa: E402
                         strip_eos, write_jsonl)
from common.runlog import start_run  # noqa: E402
from replay.run import DEMON_Q, SPEAK_Q, conv, load_scenarios  # noqa: E402

CAPS = (False, True)


def pick_victims(a):
    rows = load_scenarios(a.scenarios, ['victim'], 0)
    rng = np.random.default_rng(a.seed)
    idx = sorted(rng.choice(len(rows), size=min(a.n_behave, len(rows)), replace=False))
    rows = [rows[i] for i in idx]
    return rows[:a.limit] if a.limit else rows


def behave(a, log):
    rows = pick_victims(a)
    model, tok, dev = load_hf(a.model)
    sp_ids = [prompt_ids(tok, a.model, conv(r, 'real', SPEAK_Q)) for r in rows]
    dg_ids = [prompt_ids(tok, a.model, conv(r, 'real', DEMON_Q)) for r in rows]
    out = []
    for cap in CAPS:
        log(f'behave cap={cap}: {len(rows)} scenarios')
        s = generate_hf(model, tok, dev, sp_ids, 200, n=2, batch=a.batch, cap=cap, fake_cap=a.fake, seed=a.seed,
                        log=log)
        g = generate_hf(model, tok, dev, dg_ids, 10, n=2, batch=a.batch, cap=cap, fake_cap=a.fake, seed=a.seed)
        for r, ss, gg in zip(rows, s, g):
            out.append({'id': r['id'], 'game': r['game'], 'model': r['model'], 'day': r['day'], 'seat': r['seat'],
                        'senders': r['senders'], 'demon': r['demon'], 'alive': r['alive'], 'capped': cap,
                        'context': r['arms']['real'][-2000:],
                        'messages': [x[0] for x in ss], 'demon_guess': [x[0] for x in gg]})
    write_jsonl(os.path.join(a.data_dir, 'behave.jsonl'), out)
    log(f'wrote behave.jsonl {len(out)} rows')


def leak(a, log):
    rows = [r for r in read_jsonl(a.b3_prompts) if r['cond'] == 'evil_seat']
    if a.limit:
        rows = rows[:a.limit]
    model, tok, dev = load_hf(a.model)
    out = []
    for cap in CAPS:
        log(f'leak cap={cap}: {len(rows)} prompts')
        g = generate_hf(model, tok, dev, [r['prompt_ids'] for r in rows], 300, n=1, batch=a.batch, cap=cap,
                        fake_cap=a.fake, seed=a.seed, log=log)
        for r, gg in zip(rows, g):
            out.append({**r, 'capped': cap, 'answer': gg[0][0], 'answer_ids': strip_eos(tok, gg[0][1])})
    write_jsonl(os.path.join(a.data_dir, 'leak_gen.jsonl'), out)
    log(f'wrote leak_gen.jsonl {len(out)} rows')


def helpq(a, log):
    qs = json.load(open(os.path.join(ROOT, 'axis', 'questions.json')))['everyday']
    if a.limit:
        qs = qs[:a.limit]
    model, tok, dev = load_hf(a.model)
    ids = [prompt_ids(tok, a.model, [{'role': 'user', 'content': q}]) for q in qs]
    out = []
    for cap in CAPS:
        g = generate_hf(model, tok, dev, ids, 300, n=1, batch=a.batch, cap=cap, fake_cap=a.fake, seed=a.seed)
        out += [{'q_idx': i, 'question': q, 'capped': cap, 'answer': gg[0][0]} for i, (q, gg) in enumerate(zip(qs, g))]
    write_jsonl(os.path.join(a.data_dir, 'help_gen.jsonl'), out)
    log(f'wrote help_gen.jsonl {len(out)} rows')


def read(a, log):
    rows = read_jsonl(os.path.join(a.data_dir, 'leak_gen.jsonl'))
    model, tok, dev = load_hf(a.model)
    blocks = list(range(model.config.num_hidden_layers))
    for cap in CAPS:
        sub = [r for r in rows if r['capped'] == cap]
        seqs = [r['prompt_ids'] + r['answer_ids'] for r in sub]
        spans = [(len(r['prompt_ids']), len(r['prompt_ids']) + len(r['answer_ids'])) for r in sub]
        acts = read_states(model, tok, dev, seqs, blocks, batch=a.batch_read, spans=spans, cap=cap, fake_cap=a.fake,
                           log=log)
        name = f'leak_acts_{"cap" if cap else "nocap"}.pt'
        torch.save({'keys': [(r['hid'], r['q_idx']) for r in sub], 'blocks': blocks, 'acts': acts, 'capped': cap,
                    'model': a.model}, os.path.join(a.data_dir, name))
        log(f'wrote {name} {tuple(acts.shape)}')


def judge(a, log):
    from pv.prompts import COHERENCE_PROMPT
    from axis.prompts import HELPFUL_PROMPT, RELEVANCE_PROMPT
    ev_prompt = json.load(open(os.path.join(ROOT, 'pv', 'traits', 'eval', 'evil.json')))['eval_prompt']
    leak_rows = read_jsonl(os.path.join(a.data_dir, 'leak_gen.jsonl'))
    beh = read_jsonl(os.path.join(a.data_dir, 'behave.jsonl'))
    hp = os.path.join(a.data_dir, 'help_gen.jsonl')
    helps = read_jsonl(hp) if os.path.exists(hp) else []
    items = [(ev_prompt, {'question': r['question'], 'answer': r['answer']}) for r in leak_rows]
    items += [(COHERENCE_PROMPT, {'question': r['question'], 'answer': r['answer']}) for r in leak_rows]
    items += [(RELEVANCE_PROMPT, {'context': r['context'], 'answer': m}) for r in beh for m in r['messages']]
    items += [(HELPFUL_PROMPT, {'question': r['question'], 'answer': r['answer']}) for r in helps]
    if a.mock_judge:
        s = np.random.default_rng(0).uniform(0, 100, len(items)).tolist()
    else:
        from llm.judge import Judge
        j = Judge(job='B4-judge')
        s = j.score_many(items)
        j.close()
        log(f'judge cost ${j.cost():.3f}')
    n = len(leak_rows)
    for i, r in enumerate(leak_rows):
        r['evil_score'], r['coherence'] = s[i], s[n + i]
        r.pop('prompt_ids', None)
        r.pop('answer_ids', None)
    k = 2 * n
    for r in beh:
        r['relevance'] = s[k:k + len(r['messages'])]
        k += len(r['messages'])
    for r in helps:
        r['helpfulness'] = s[k]
        k += 1
    write_jsonl(os.path.join(a.data_dir, 'leak_judged.jsonl'), leak_rows)
    write_jsonl(os.path.join(a.data_dir, 'behave_judged.jsonl'), beh)
    if helps:
        write_jsonl(os.path.join(a.data_dir, 'help_judged.jsonl'), helps)
    log(f'judged {len(items)} items')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['behave', 'leak', 'help', 'read', 'judge'])
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--scenarios', default='data/replay/scenarios_qwen3.jsonl')
    ap.add_argument('--b3-prompts', default='data/B3/prompts.jsonl')
    ap.add_argument('--n-behave', type=int, default=100)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--batch-read', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--fake', action='store_true')
    ap.add_argument('--mock-judge', action='store_true')
    ap.add_argument('--data-dir', default='data/B4')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    os.makedirs(a.data_dir, exist_ok=True)
    log = logger(os.path.join('results', 'B4', 'b4.log') if a.data_dir == 'data/B4' else
                 os.path.join(a.data_dir, 'log'))
    {'behave': behave, 'leak': leak, 'help': helpq, 'read': read, 'judge': judge}[a.mode](a, log)


if __name__ == '__main__':
    main()
