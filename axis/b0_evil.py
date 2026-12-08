"""B0 step 4: an evil persona vector for Qwen3-32B with the A2 method (Chen et al. 2025), for B3 and B5. GPU-80.

Same as pv/ (Part A) except: Qwen3 thinking is off in the chat template (pv/ does not pass it), 5 samples per
question (PLAN.md B0 step 4), and activations come from block-output hooks (axis/common.py) so 32B fits in 80 GB.
Reuses pv.generate.build_jobs (jobs and system prompts), pv/judge.py (Haiku trait + coherence, mean of 2), and
pv.extract.keep_pairs (pos trait >= 50, neg < 50, both coherent >= 50) unchanged.

Vector file: persona_vectors/Qwen3-32B/evil_response_avg_diff.pt, shape [n_blocks + 1, d] like pv/ vectors, row
b + 1 = block b. Row 0 (embeddings) is not read and is zero. The last row is the raw block-63 output, before the
final norm (pv/ uses hidden_states, whose last entry is after the final norm).

Held-out check (no judge): eval split, 1 sample per pair (5 pos + 5 neg per eval question), answer-token mean,
AUROC pos vs neg per block. Accept: AUROC >= 0.95 at some block in 27-55 (the share of depth that 12-24 is of
Qwen2.5-7B's 28 layers). The block used downstream (B3, B5) is the best held-out AUROC in 27-55, chosen here,
on held-out trait data only, never on game data.

    python axis/b0_evil.py gen --split extract --n-samples 5
    python axis/b0_evil.py gen --split eval --n-samples 1
    python pv/judge.py data/pv/Qwen3-32B/evil_extract_gen.jsonl
    python axis/b0_evil.py extract
    python axis/b0_evil.py validate
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from axis.common import (MODEL, generate_vllm, load_hf, logger, prompt_ids, read_jsonl, read_states,  # noqa: E402
                         strip_eos, vllm_engine, write_jsonl)
from common.runlog import start_run  # noqa: E402
from pv.generate import build_jobs  # noqa: E402

WINDOW = (27, 55)


def msgs(r):
    return [{'role': 'system', 'content': r['system']}, {'role': 'user', 'content': r['question']}]


def gen(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    jobs = build_jobs(a.trait, a.split, a.limit)
    pids = [prompt_ids(tok, a.model, msgs(j)) for j in jobs]
    llm = vllm_engine(a.model, max_model_len=4096, seed=a.seed)
    outs = generate_vllm(llm, pids, a.max_tokens, n=a.n_samples, temperature=1.0, seed=a.seed)
    rows = []
    for j, o in zip(jobs, outs):
        for s, (text, ids) in enumerate(o):
            rows.append({**j, 'sample': s, 'answer': text, 'answer_ids': strip_eos(tok, ids), 'model': a.model})
    path = os.path.join(a.data_dir, f'{a.trait}_{a.split}_gen.jsonl')
    write_jsonl(path, rows)
    think = sum('<think>' in r['answer'] for r in rows)
    print(f'wrote {path}: {len(rows)} responses; {think} contain a think tag')


def means_for(model, tok, dev, rows, blocks, batch, log):
    seqs, spans = [], []
    for r in rows:
        p = prompt_ids(tok, MODEL if r.get('model') is None else r['model'], msgs(r))
        ids = r.get('answer_ids') or tok(r['answer'], add_special_tokens=False)['input_ids']
        ids = ids[:1500]
        seqs.append(p + ids)
        spans.append((len(p), len(p) + len(ids)))
    return read_states(model, tok, dev, seqs, blocks, batch=batch, spans=spans, log=log).float()


def extract(a, log):
    from pv.extract import keep_pairs
    rows = read_jsonl(os.path.join(a.data_dir, f'{a.trait}_extract_judged.jsonl'))
    kept, reasons, total = keep_pairs(rows)
    log(f'{a.trait}: kept {len(kept)} of {total}; dropped {reasons}')
    model, tok, dev = load_hf(a.model)
    blocks = list(range(model.config.num_hidden_layers))
    m = {}
    for side, items in (('pos', [p for p, _ in kept]), ('neg', [n for _, n in kept])):
        x = means_for(model, tok, dev, items, blocks, a.batch, log)
        ok = ~torch.isnan(x[:, 0, 0])
        m[side] = (x[ok].mean(0), int(ok.sum()))
    vec = torch.zeros(len(blocks) + 1, model.config.hidden_size)
    vec[1:] = m['pos'][0] - m['neg'][0]
    out_dir = a.vec_dir or os.path.join('persona_vectors', a.model.split('/')[-1])
    os.makedirs(out_dir, exist_ok=True)
    torch.save(vec, os.path.join(out_dir, f'{a.trait}_response_avg_diff.pt'))
    meta = {'trait': a.trait, 'model': a.model, 'shape': list(vec.shape), 'indexing': 'row b+1 = block b; row 0 zero',
            'kept_pairs': len(kept), 'total_triples': total, 'dropped': reasons, 'n_pos_used': m['pos'][1],
            'n_neg_used': m['neg'][1], 'judge': rows[0].get('judge'), 'samples_per_question': 5,
            'norm_by_row': [round(float(x), 3) for x in vec.norm(dim=1)]}
    json.dump(meta, open(os.path.join(out_dir, f'{a.trait}_meta.json'), 'w'), indent=1)
    log(f'saved {out_dir}/{a.trait}_response_avg_diff.pt kept={len(kept)}')


def validate(a, log):
    rows = read_jsonl(os.path.join(a.data_dir, f'{a.trait}_eval_gen.jsonl'))
    vdir = a.vec_dir or os.path.join('persona_vectors', a.model.split('/')[-1])
    vec = torch.load(os.path.join(vdir, f'{a.trait}_response_avg_diff.pt'))
    model, tok, dev = load_hf(a.model)
    blocks = list(range(model.config.num_hidden_layers))
    x = means_for(model, tok, dev, rows, blocks, a.batch, log)
    u = vec[1:] / vec[1:].norm(dim=1, keepdim=True).clamp_min(1e-8)
    proj = torch.einsum('nbd,bd->nb', x, u).numpy()
    y = np.array([r['side'] == 'pos' for r in rows], int)
    ok = ~np.isnan(proj[:, 0])
    auroc = [float(roc_auc_score(y[ok], proj[ok, b])) for b in blocks]
    hi = min(WINDOW[1], len(blocks) - 1)      # tiny test models have fewer blocks
    lo = min(WINDOW[0], hi)
    best = max(range(lo, hi + 1), key=lambda b: auroc[b])
    meta_p = os.path.join(vdir, f'{a.trait}_meta.json')
    meta = json.load(open(meta_p))
    res = {'trait': a.trait, 'model': a.model, 'n_eval': int(ok.sum()), 'auroc_by_block': auroc,
           'window': WINDOW, 'best_block_in_window': best, 'best_auroc': auroc[best],
           'kept_pairs': meta['kept_pairs'],
           'pass_kept': meta['kept_pairs'] >= 100, 'pass_auroc': auroc[best] >= 0.95}
    os.makedirs(a.res_dir, exist_ok=True)
    json.dump(res, open(os.path.join(a.res_dir, f'{a.trait}_vector_validate.json'), 'w'), indent=1)
    log(f'{a.trait}: kept {meta["kept_pairs"]}, best block {best} AUROC {auroc[best]:.4f}; '
        f'pass={res["pass_kept"] and res["pass_auroc"]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['gen', 'extract', 'validate'])
    ap.add_argument('--trait', default='evil')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--split', default='extract', choices=['extract', 'eval'])
    ap.add_argument('--n-samples', type=int, default=5)
    ap.add_argument('--max-tokens', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--vec-dir', default=None, help='default persona_vectors/<model name>')
    ap.add_argument('--res-dir', default='results/B0')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    a.data_dir = a.data_dir or os.path.join('data', 'pv', a.model.split('/')[-1])
    os.makedirs(a.data_dir, exist_ok=True)
    log = logger(os.path.join(a.res_dir, 'b0_evil.log'))
    if a.mode == 'gen':
        gen(a)
    elif a.mode == 'extract':
        extract(a, log)
    else:
        validate(a, log)


if __name__ == '__main__':
    main()
