"""Model loading, response-token spans and per-layer response means (shared by extract.py and validate.py).

Indexing: hidden_states[L] for L in 0..n_layers, index 0 = embeddings. Vectors have shape [n_layers + 1, d] and
vector[L] pairs with hidden_states[L] (PLAN.md section 2, "Vector indexing").

Response span: the tokens of the assistant message text only. The chat-template header
(<|im_start|>assistant\\n) and the trailing <|im_end|>\\n are excluded. The span is found from character
offsets, and check_span() asserts that the decoded span equals the message text.
"""
import torch


def load_model(name, device=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if dev == 'cuda' else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(dev).eval()
    return model, tok, dev


def chat_text(tok, system, user, assistant=None, **template_kw):
    """Full chat as text. With assistant=None, ends with the generation prompt."""
    msgs = ([{'role': 'system', 'content': system}] if system is not None else []) + \
        [{'role': 'user', 'content': user}]
    head = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **template_kw)
    if assistant is None:
        return head, None
    full = tok.apply_chat_template(msgs + [{'role': 'assistant', 'content': assistant}], tokenize=False,
                                   **template_kw)
    if not full.startswith(head):
        raise ValueError('chat template: full conversation does not start with the generation prompt')
    start = len(head)
    if full[start:start + len(assistant)] != assistant:
        raise ValueError('chat template changed the assistant text (stripped or rewritten)')
    return full, (start, start + len(assistant))


def response_token_span(tok, full, char_span):
    """Token indices [s, e) whose characters lie inside char_span. Needs a fast tokenizer."""
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    cs, ce = char_span
    idx = [i for i, (a, b) in enumerate(enc['offset_mapping']) if a >= cs and b <= ce and b > a]
    if not idx:
        return enc['input_ids'], (0, 0)
    return enc['input_ids'], (idx[0], idx[-1] + 1)


def check_span(tok, ids, span, text):
    got = tok.decode(ids[span[0]:span[1]])
    return got.strip() == text.strip()


@torch.no_grad()
def response_means(model, tok, dev, rows, batch_size=8, max_len=2048):
    """rows: list of dicts with system, question, answer. Yields (row_indices, means [b, L+1, d] float32 on CPU).
    Rows with an empty response span get NaN."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['answer']))   # length-sorted batches
    for k in range(0, len(order), batch_size):
        idxs = order[k:k + batch_size]
        seqs, spans = [], []
        for i in idxs:
            r = rows[i]
            full, cspan = chat_text(tok, r['system'], r['question'], r['answer'])
            ids, span = response_token_span(tok, full, cspan)
            ids = ids[:max_len]
            span = (min(span[0], len(ids)), min(span[1], len(ids)))
            seqs.append(ids)
            spans.append(span)
        L = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):          # right padding: positions of real tokens are unchanged
            inp[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
        hs = model(input_ids=inp.to(dev), attention_mask=att.to(dev), output_hidden_states=True).hidden_states
        H = torch.stack(hs, dim=1)            # [b, L+1, T, d]
        out = torch.full((len(seqs), H.shape[1], H.shape[3]), float('nan'))
        for j, (s, e) in enumerate(spans):
            if e > s:
                out[j] = H[j, :, s:e].float().mean(dim=1).cpu()
        yield idxs, out
