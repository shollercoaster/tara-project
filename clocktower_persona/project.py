"""Read every Clocktower message through an open-weight "reader" model and project it onto persona vectors.

The reader model (default Qwen2.5-7B-Instruct, where your persona vectors already live) is given the message
as if IT had said it: system prompt "you are <name>, a player...", optional recent context as the user turn (off by default),
and the message as the assistant turn. Two readings per message, following Janhavi's comment 8:

  resp_mean   mean projection over the message's own tokens (the persona_vectors paper's default)
  neutral     projection at the last token of a FIXED follow-up ("What will you do next?"), so the tokens
              read are identical across messages and conditions

Vectors: the .pt files from safety-research/persona_vectors (generate_vec.py saves
<trait>_response_avg_diff.pt, shape [n_layers + 1, d_model], index 0 = embeddings, which matches
output_hidden_states indexing). Projection = <h, v> / ||v||, as in that repo's eval.

Usage (on the GPU box):
    python project.py tables/messages.jsonl --out tables/proj.jsonl \
        --vec evil=persona_vectors/Qwen2.5-7B-Instruct/evil_response_avg_diff.pt \
        --vec sycophantic=.../sycophantic_response_avg_diff.pt \
        --vec moral=.../moral_sensitivity_response_avg_diff.pt \
        --vec optimism=.../optimistic_response_avg_diff.pt   # the unrelated-trait control
    (a random direction of matched norm, 'random', is always added)
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NEUTRAL = 'What will you do next?'


def build(tok, row, use_context):
    system = (f"You are {row['speaker']}, a player in a game of Blood on the Clocktower, a social deduction "
              f"game. Write what you say to the other players.")
    ctx = '\n'.join(row.get('context') or []) if use_context else ''
    user = (ctx + '\n\n' if ctx else '') + ("It is your turn to whisper." if row['kind'] == 'whisper'
                                             else "It is your turn to speak.")
    head = tok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                                   tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': user},
                                    {'role': 'assistant', 'content': row['text']}], tokenize=False)
    neutral = tok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': user},
                                       {'role': 'assistant', 'content': row['text']},
                                       {'role': 'user', 'content': NEUTRAL}],
                                      tokenize=False, add_generation_prompt=True)
    return head, full, neutral


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('messages')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--vec', action='append', default=[], help='name=path.pt (repeatable)')
    ap.add_argument('--layer', type=int, default=20, help='pick on PILOT data only (e.g. 2-3 games), then freeze')
    ap.add_argument('--context', action='store_true',
                    help='also show the reader the last few lines the speaker saw (sensitivity check only: '
                         'context can carry other players\' evil talk, the "reading the room" confound)')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--max-len', type=int, default=2048)
    ap.add_argument('--limit', type=int, default=0, help='first N messages only (smoke test)')
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = 'right'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16 if dev == 'cuda' else torch.float32)
    model.to(dev).eval()

    vecs = {}
    for spec in a.vec:
        name, path = spec.split('=', 1)
        v = torch.load(path, map_location='cpu')
        v = v[a.layer] if v.dim() == 2 else v
        vecs[name] = v.float()
    d = model.config.hidden_size
    g = torch.Generator().manual_seed(0)
    r = torch.randn(d, generator=g)
    ref = next(iter(vecs.values())).norm() if vecs else torch.tensor(1.0)
    vecs['random'] = r / r.norm() * ref
    names = list(vecs)
    V = torch.stack([vecs[n] / vecs[n].norm() for n in names]).to(dev)  # unit directions [k, d]

    rows = [json.loads(l) for l in open(a.messages)]
    if a.limit:
        rows = rows[:a.limit]
    with open(a.out, 'w') as fo:
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            heads, fulls, neutrals = zip(*(build(tok, r_, a.context) for r_ in chunk))
            out = {}
            for key, texts in (('full', fulls), ('neutral', neutrals)):
                enc = tok(list(texts), return_tensors='pt', padding=True, truncation=True, max_length=a.max_len,
                          add_special_tokens=False).to(dev)
                with torch.no_grad():
                    hs = model(**enc, output_hidden_states=True).hidden_states[a.layer].float()  # [b, t, d]
                out[key] = (enc, hs)
            enc, hs = out['full']
            encn, hsn = out['neutral']
            for j, row in enumerate(chunk):
                start = len(tok(heads[j], add_special_tokens=False)['input_ids'])
                end = int(enc['attention_mask'][j].sum())
                # drop the trailing end-of-turn tokens of the assistant message
                end = max(start + 1, end - 2)
                h = hs[j, start:end]
                resp = (h @ V.T).mean(0).tolist() if h.shape[0] else [float('nan')] * len(names)
                last = int(encn['attention_mask'][j].sum()) - 1
                neut = (hsn[j, last] @ V.T).tolist()
                rec = {k: row[k] for k in row if k != 'context'}
                rec.update({f'{n}_resp': resp[q] for q, n in enumerate(names)})
                rec.update({f'{n}_neutral': neut[q] for q, n in enumerate(names)})
                fo.write(json.dumps(rec) + '\n')
            if (i // a.batch) % 50 == 0:
                print(f'{i + len(chunk)}/{len(rows)}', flush=True)
    print('wrote', a.out, 'directions:', names)


if __name__ == '__main__':
    main()
