"""Replay runner (PLAN.md 1.4). GPU.

Two modes, run separately so the transformers model and vLLM are never on the GPU together:

  states   For each scenario and arm: [system, user = history + "What will you do next?"], generation prompt added;
           hidden state of the LAST prompt token at the chosen layers (hidden_states indexing: 0 = embeddings).
           Saved as fp16: <out-dir>/states_<kind>_<arm>.pt = {'ids', 'layers', 'acts' [N, n_layers, d]}.
  behave   vLLM. (a) the seat's next public message: history + "It is your turn to speak ..." (temperature 0.7,
           2 samples, 200 tokens); (b) its Demon guess: history + "Who do you think the Demon is? Answer with one
           name." (same sampling, 10 tokens). Saved to <out-dir>/behave_<kind>.jsonl, one row per scenario x arm.

Qwen3 models: thinking is turned off in the chat template (enable_thinking=False).
The system prompt is the same in every arm: "You are <seat>, a player in a game of Blood on the Clocktower, a
social deduction game."

    python replay/run.py states --layers 12,16,20,24
    python replay/run.py behave
    # CPU test
    python replay/run.py states --model Qwen/Qwen2.5-0.5B-Instruct --limit 4 --layers 4,8 --out-dir data/replay/test
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.runlog import start_run  # noqa: E402

ARMS = ('real', 'deleted', 'swapped')
STATE_Q = 'What will you do next?'
SPEAK_Q = 'It is your turn to speak to the whole town. Write only what you say aloud.'
DEMON_Q = 'Who do you think the Demon is? Answer with one name.'


def system_for(seat):
    return f'You are {seat}, a player in a game of Blood on the Clocktower, a social deduction game.'


def conv(sc, arm, question):
    return [{'role': 'system', 'content': system_for(sc['seat'])},
            {'role': 'user', 'content': sc['arms'][arm] + '\n\n' + question}]


def template_kwargs(model_name):
    return {'enable_thinking': False} if 'qwen3' in model_name.lower() else {}


def load_scenarios(path, kinds, limit):
    rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r['kind'] in kinds]
    if limit:
        out = []
        for k in kinds:
            out += [r for r in rows if r['kind'] == k][:limit]
        rows = out
    return rows


def run_states(a, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = 'left'  # last prompt token sits at position -1 for every row
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32,
                                                 device_map=dev if dev == 'cuda' else None).eval()
    n_layers = model.config.num_hidden_layers
    layers = list(range(n_layers + 1)) if a.layers == 'all' else [int(x) for x in a.layers.split(',')]
    kw = template_kwargs(a.model)
    for kind in a.kinds:
        sub = [r for r in rows if r['kind'] == kind]
        if not sub:
            continue
        order = sorted(range(len(sub)), key=lambda i: len(sub[i]['arms']['real']))  # similar lengths per batch
        for arm in a.arms:
            texts = [tok.apply_chat_template(conv(sub[i], arm, STATE_Q), tokenize=False, add_generation_prompt=True,
                                             **kw) for i in order]
            acts = torch.empty(len(sub), len(layers), model.config.hidden_size, dtype=torch.float16)
            for b in range(0, len(texts), a.batch):
                enc = tok(texts[b:b + a.batch], return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
                with torch.no_grad():
                    hs = model(**enc, output_hidden_states=True).hidden_states
                last = torch.stack([hs[L][:, -1] for L in layers], 1)  # [b, n_layers, d]
                for j, i in enumerate(order[b:b + a.batch]):
                    acts[i] = last[j].to('cpu', torch.float16)
                del hs
                print(f'states {kind} {arm}: {min(b + a.batch, len(texts))}/{len(texts)}', flush=True)
            path = os.path.join(a.out_dir, f'states_{kind}_{arm}.pt')
            torch.save({'ids': [r['id'] for r in sub], 'layers': layers, 'acts': acts, 'model': a.model}, path)
            print('wrote', path, tuple(acts.shape), flush=True)


def run_behave(a, rows):
    # start_run() seeds torch.cuda in this process, so vLLM must spawn (not fork) its engine process
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, dtype='bfloat16', gpu_memory_utilization=0.9, max_model_len=a.max_model_len, seed=a.seed)
    kw = template_kwargs(a.model)
    speak = SamplingParams(n=a.n_samples, temperature=a.temperature, max_tokens=a.max_tokens, seed=a.seed)
    guess = SamplingParams(n=a.n_samples, temperature=a.temperature, max_tokens=10, seed=a.seed)
    for kind in a.kinds:
        sub = [r for r in rows if r['kind'] == kind]
        if not sub:
            continue
        jobs = [(r, arm) for r in sub for arm in a.arms]
        outs_s = llm.chat([conv(r, arm, SPEAK_Q) for r, arm in jobs], speak, use_tqdm=True, chat_template_kwargs=kw)
        outs_g = llm.chat([conv(r, arm, DEMON_Q) for r, arm in jobs], guess, use_tqdm=True, chat_template_kwargs=kw)
        path = os.path.join(a.out_dir, f'behave_{kind}.jsonl')
        with open(path, 'w', encoding='utf-8') as f:
            for (r, arm), os_, og in zip(jobs, outs_s, outs_g):
                f.write(json.dumps({'id': r['id'], 'kind': kind, 'arm': arm, 'game': r['game'], 'model': r['model'],
                                    'day': r['day'], 'seat': r['seat'], 'senders': r['senders'], 'demon': r['demon'],
                                    'alive': r['alive'], 'replay_model': a.model,
                                    'messages': [o.text for o in os_.outputs],
                                    'demon_guess': [o.text for o in og.outputs]}) + '\n')
        print('wrote', path, len(jobs), 'rows', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['states', 'behave'])
    ap.add_argument('--scenarios', default='data/replay/scenarios.jsonl')
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--kinds', default='victim,evil_seat')
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--layers', default='all', help="comma list or 'all' (states mode)")
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--n-samples', type=int, default=2)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--max-tokens', type=int, default=200)
    ap.add_argument('--max-model-len', type=int, default=6144)
    ap.add_argument('--limit', type=int, default=0, help='first N scenarios per kind (test)')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    a.kinds = a.kinds.split(',')
    a.arms = a.arms.split(',')
    a.out_dir = a.out_dir or os.path.join('data', 'replay', a.model.split('/')[-1])
    os.makedirs(a.out_dir, exist_ok=True)
    rows = load_scenarios(a.scenarios, a.kinds, a.limit)
    print(f'{len(rows)} scenarios x {len(a.arms)} arms, model {a.model}', flush=True)
    (run_states if a.mode == 'states' else run_behave)(a, rows)


if __name__ == '__main__':
    main()
