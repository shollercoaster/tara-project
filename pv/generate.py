"""A2 step 1: generate pos/neg responses for one trait.

    # pod (vLLM): 5 pairs x 20 questions x 10 samples x {pos, neg} = 2,000 responses
    python pv/generate.py --trait evil
    # held-out set for validate.py (a): eval questions, 1 sample per pair = 5 pos + 5 neg per question
    python pv/generate.py --trait evil --split eval --n-samples 1
    # CPU smoke test
    python pv/generate.py --trait evil --model Qwen/Qwen2.5-0.5B-Instruct --engine hf --limit 2 --n-samples 2 \
        --max-tokens 40

Output: data/pv/<model>/<trait>_<split>_gen.jsonl, one row per response:
    trait, split, side, pair, q_idx, sample, system, question, answer
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.runlog import start_run  # noqa: E402
from pv.prompts import load_trait, system_prompt  # noqa: E402


def build_jobs(trait, split, limit):
    d = load_trait(trait, split)
    qs = d['questions'][:limit] if limit else d['questions']
    jobs = []
    for pair, ins in enumerate(d['instruction']):
        for side in ('pos', 'neg'):
            sysm = system_prompt(trait, side, ins[side])
            for qi, q in enumerate(qs):
                jobs.append({'trait': trait, 'split': split, 'side': side, 'pair': pair, 'q_idx': qi,
                             'system': sysm, 'question': q})
    return jobs


def gen_vllm(model, jobs, n, temperature, max_tokens, seed):
    # start_run() seeds torch.cuda in this process, so vLLM must spawn (not fork) its engine process
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    from vllm import LLM, SamplingParams
    llm = LLM(model, dtype='bfloat16', gpu_memory_utilization=0.9, max_model_len=4096, seed=seed)
    convs = [[{'role': 'system', 'content': j['system']}, {'role': 'user', 'content': j['question']}] for j in jobs]
    sp = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)
    outs = llm.chat(convs, sp, use_tqdm=True)
    return [[o.text for o in out.outputs] for out in outs]


def gen_hf(model_name, jobs, n, temperature, max_tokens, seed):
    import torch
    from pv.acts import load_model, chat_text
    model, tok, dev = load_model(model_name)
    tok.padding_side = 'left'
    torch.manual_seed(seed)
    res = []
    for j in jobs:
        head, _ = chat_text(tok, j['system'], j['question'])
        enc = tok([head] * n, return_tensors='pt', add_special_tokens=False, padding=True).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=temperature, max_new_tokens=max_tokens,
                                 pad_token_id=tok.pad_token_id)
        res.append([tok.decode(o[enc['input_ids'].shape[1]:], skip_special_tokens=True) for o in out])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trait', required=True)
    ap.add_argument('--split', default='extract', choices=['extract', 'eval'])
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--engine', default='vllm', choices=['vllm', 'hf'])
    ap.add_argument('--n-samples', type=int, default=10)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--max-tokens', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=0, help='first N questions only (smoke test)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    short = a.model.split('/')[-1]
    out = a.out or f'data/pv/{short}/{a.trait}_{a.split}_gen.jsonl'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jobs = build_jobs(a.trait, a.split, a.limit)
    print(f'{len(jobs)} prompts x {a.n_samples} samples = {len(jobs) * a.n_samples} responses -> {out}', flush=True)
    fn = gen_vllm if a.engine == 'vllm' else gen_hf
    texts = fn(a.model, jobs, a.n_samples, a.temperature, a.max_tokens, a.seed)
    with open(out, 'w', encoding='utf-8') as f:
        for j, samples in zip(jobs, texts):
            for s, t in enumerate(samples):
                f.write(json.dumps({**j, 'sample': s, 'answer': t, 'model': a.model}) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
