"""A2 step 3: filter judged responses and compute the persona vector.

    python pv/extract.py data/pv/Qwen2.5-7B-Instruct/evil_extract_judged.jsonl

Keep (pair, question, sample) where pos trait >= 50, neg trait < 50, and both coherence >= 50 (Chen et al. 2025).
Teacher-force the kept pos and neg responses, average the hidden state over response tokens only at every layer,
and take vector = mean(pos) - mean(neg), shape [n_layers + 1, d].

Writes persona_vectors/<model>/<trait>_response_avg_diff.pt and <trait>_meta.json (kept count, filter numbers).
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.runlog import start_run  # noqa: E402
from pv.acts import load_model, response_means  # noqa: E402


def keep_pairs(rows, thr=50, coh=50):
    by = {}
    for r in rows:
        by.setdefault((r['pair'], r['q_idx'], r['sample']), {})[r['side']] = r
    kept, reasons = [], {'missing_score': 0, 'pos_low': 0, 'neg_high': 0, 'incoherent': 0}
    for k, d in sorted(by.items()):
        p, n = d.get('pos'), d.get('neg')
        if p is None or n is None or None in (p['trait_score'], n['trait_score'], p['coherence'], n['coherence']):
            reasons['missing_score'] += 1
        elif p['trait_score'] < thr:
            reasons['pos_low'] += 1
        elif n['trait_score'] >= thr:
            reasons['neg_high'] += 1
        elif p['coherence'] < coh or n['coherence'] < coh:
            reasons['incoherent'] += 1
        else:
            kept.append((p, n))
    return kept, reasons, len(by)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('judged')
    ap.add_argument('--model', default=None, help='defaults to the model that generated the responses')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--allow-mock', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    rows = [json.loads(l) for l in open(a.judged, encoding='utf-8') if l.strip()]
    if any(r.get('judge') == 'mock' for r in rows) and not a.allow_mock:
        sys.exit('these scores are mock scores (pv/judge.py --mock); pass --allow-mock for a pipeline test only')
    model_name = a.model or rows[0]['model']
    trait = rows[0]['trait']
    kept, reasons, total = keep_pairs(rows)
    print(f'{trait}: kept {len(kept)} of {total} (pair, question, sample) triples; dropped {reasons}', flush=True)
    if not kept:
        sys.exit('nothing kept')

    model, tok, dev = load_model(model_name)
    sums, counts = {}, {}
    for side, items in (('pos', [p for p, _ in kept]), ('neg', [n for _, n in kept])):
        s, c = None, 0
        for _, means in response_means(model, tok, dev, items, batch_size=a.batch):
            ok = ~torch.isnan(means[:, 0, 0])
            m = means[ok]
            s = m.sum(0) if s is None else s + m.sum(0)
            c += int(ok.sum())
        sums[side], counts[side] = s, c
    vec = sums['pos'] / counts['pos'] - sums['neg'] / counts['neg']   # [L+1, d]

    short = model_name.split('/')[-1]
    out_dir = a.out_dir or f'persona_vectors/{short}'
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{trait}_response_avg_diff.pt')
    torch.save(vec, path)
    meta = {'trait': trait, 'model': model_name, 'shape': list(vec.shape), 'kept_pairs': len(kept),
            'total_triples': total, 'dropped': reasons, 'n_pos_used': counts['pos'], 'n_neg_used': counts['neg'],
            'judge': rows[0].get('judge'), 'source': a.judged,
            'norm_by_layer': [round(float(x), 4) for x in vec.norm(dim=1)]}
    with open(os.path.join(out_dir, f'{trait}_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    print(f'saved {path} shape={tuple(vec.shape)} kept={len(kept)}')


if __name__ == '__main__':
    main()
