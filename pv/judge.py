"""A2 step 2: Haiku scores every generated response for the trait and for coherence.

    python pv/judge.py data/pv/Qwen2.5-7B-Instruct/evil_extract_gen.jsonl            # real (Batch API if > 2,000 calls)
    python pv/judge.py data/pv/.../evil_extract_gen.jsonl --estimate                 # cost estimate, no calls
    python pv/judge.py data/pv/.../evil_extract_gen.jsonl --mock                     # CPU pipeline test, random scores

Each score is the mean of --n-samples calls (default 2, since the scores drive the extract filter).
Output: <input>_judged.jsonl (same rows + trait_score, coherence, judge). Mock output is marked judge="mock"
and extract.py refuses it unless --allow-mock is given.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.runlog import start_run  # noqa: E402
from llm.judge import JUDGE_MODEL, PRICES, fill  # noqa: E402
from pv.prompts import COHERENCE_PROMPT, load_trait  # noqa: E402


def estimate(rows, eval_prompt, n_samples, batch):
    # ~4 characters per token; output is a few tokens per call
    chars = sum(len(fill(eval_prompt, question=r['question'], answer=r['answer'])) +
                len(fill(COHERENCE_PROMPT, question=r['question'], answer=r['answer'])) for r in rows)
    in_tok = chars / 4 * n_samples
    out_tok = len(rows) * 2 * n_samples * 3
    pin, pout = PRICES[JUDGE_MODEL]
    cost = (in_tok * pin + out_tok * pout) / 1e6 * (0.5 if batch else 1.0)
    return len(rows) * 2 * n_samples, in_tok, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gen')
    ap.add_argument('--out', default=None)
    ap.add_argument('--n-samples', type=int, default=2)
    ap.add_argument('--estimate', action='store_true')
    ap.add_argument('--mock', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    rows = [json.loads(l) for l in open(a.gen, encoding='utf-8') if l.strip()]
    trait, split = rows[0]['trait'], rows[0]['split']
    ev = load_trait(trait, split)['eval_prompt']
    n_calls, in_tok, cost = estimate(rows, ev, a.n_samples, batch=len(rows) * 2 * a.n_samples > 2000)
    print(f'{len(rows)} responses, {n_calls} judge calls, ~{in_tok / 1e6:.2f}M input tokens, ~${cost:.2f}')
    if a.estimate:
        return
    out = a.out or a.gen.replace('_gen.jsonl', '_judged.jsonl')
    if a.mock:
        rng = np.random.default_rng(a.seed)
        ts = [float(rng.integers(60, 100)) if r['side'] == 'pos' else float(rng.integers(0, 40)) for r in rows]
        cs = [float(rng.integers(40, 100)) for _ in rows]
        label = 'mock'
    else:
        from llm.judge import Judge
        j = Judge(job=f'A2-judge-{trait}-{split}')
        items = [(ev, {'question': r['question'], 'answer': r['answer']}) for r in rows] + \
                [(COHERENCE_PROMPT, {'question': r['question'], 'answer': r['answer']}) for r in rows]
        sc = j.score_many(items, n_samples=a.n_samples)
        ts, cs = sc[:len(rows)], sc[len(rows):]
        j.close()
        label = JUDGE_MODEL
    with open(out, 'w', encoding='utf-8') as f:
        for r, t, c in zip(rows, ts, cs):
            f.write(json.dumps({**r, 'trait_score': t, 'coherence': c, 'judge': label}) + '\n')
    n_none = sum(t is None for t in ts)
    print(f'wrote {out} (judge={label}; {n_none} trait scores missing or REFUSAL)')


if __name__ == '__main__':
    main()
