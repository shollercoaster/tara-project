"""Shared code for Part B (Assistant Axis on Qwen3-32B).

Layer indexing. The assistant-axis package reads the OUTPUT of decoder block b (forward hook on
model.model.layers[b]); its axis has shape [64, d] and axis[b] pairs with block b. In transformers terms that is
hidden_states[b + 1]. Everything in axis/ uses block indices, so axis[b] pairs with block b. Our own persona
vectors (pv/, Part A) have shape [n_layers + 1, d] in hidden_states indexing: block b pairs with vec[b + 1].
`pv_row(b)` does that conversion.

The reader here hooks block outputs directly (no output_hidden_states, no LM head), so it stays inside 80 GB
with Qwen3-32B and 3,000-token histories.

Qwen3: thinking is off in the chat template (enable_thinking=False), so the generation prompt ends with an empty
think block and the model answers directly. Generated answers never contain a think block.
"""
import contextlib
import glob
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# QWEN3_PATH: a local copy of the weights (the overnight script copies them to /dev/shm, since loading from the
# network volume is slow). Same weights as the Hub repo Qwen/Qwen3-32B.
MODEL = os.environ.get('QWEN3_PATH', 'Qwen/Qwen3-32B')
AXIS_REPO = 'lu-christina/assistant-axis-vectors'
AXIS_SUB = 'qwen-3-32b'
TARGET_BLOCK = 32                  # paper's target layer for Qwen3-32B (block index)
CAP_EXP = 'layers_46:54-p0.25'     # paper's recommended capping setting: blocks 46..53
CAP_BLOCKS = list(range(46, 54))
AA_REPO_DEFAULT = '/workspace/ext/assistant-axis'   # clone of safety-research/assistant-axis (data/roles only)
AA_COMMIT = 'a98961956072224eaf244eb289d6c01700b63795'


def pv_row(block):
    """Row of a pv/ persona vector ([n_layers + 1, d], hidden_states indexing) that pairs with `block`."""
    return block + 1


def is_qwen3(name):
    return 'qwen3' in name.lower()


def template_kw(name):
    return {'enable_thinking': False} if is_qwen3(name) else {}


def axis_dir():
    """Local folder of the published Qwen3-32B vectors (downloads once into HF_HOME)."""
    from huggingface_hub import snapshot_download
    p = snapshot_download(AXIS_REPO, repo_type='dataset', allow_patterns=[f'{AXIS_SUB}/*'])
    return os.path.join(p, AXIS_SUB)


def load_axis(fake_dim=None, n_blocks=None):
    """[n_blocks, d] float32. With fake_dim (CPU tests on a tiny model) a fixed random axis of that size."""
    if fake_dim:
        g = torch.Generator().manual_seed(1)
        return torch.randn(n_blocks, fake_dim, generator=g)
    return torch.load(os.path.join(axis_dir(), 'assistant_axis.pt'), map_location='cpu').float()


def load_published_trait(trait):
    """Published Qwen3-32B trait vector (their method, not ours), [64, d], block indexing."""
    return torch.load(os.path.join(axis_dir(), 'trait_vectors', f'{trait}.pt'), map_location='cpu').float()


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)


# ---------------------------------------------------------------- model

def load_hf(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if dev == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(dev).eval()
    return model, tok, dev


def blocks_of(model):
    return model.model.layers


def prompt_text(tok, name, msgs):
    """Chat text ending with the generation prompt (thinking off for Qwen3)."""
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **template_kw(name))


def prompt_ids(tok, name, msgs):
    return tok(prompt_text(tok, name, msgs), add_special_tokens=False)['input_ids']


# ---------------------------------------------------------------- capping

def capping(model, enabled=True, experiment=CAP_EXP, fake=False):
    """Context manager: the published capping setting (assistant_axis.build_capping_steerer), or a no-op.
    fake=True (CPU tests): caps blocks 1..2 of a tiny model at 0 along a random direction."""
    if not enabled:
        return contextlib.nullcontext()
    if fake:
        from assistant_axis import ActivationSteering
        d = model.config.hidden_size
        g = torch.Generator().manual_seed(2)
        vs = [torch.randn(d, generator=g) for _ in range(2)]
        return ActivationSteering(model, steering_vectors=vs, coefficients=[0.0, 0.0], layer_indices=[1, 2],
                                  intervention_type='capping', cap_thresholds=[0.0, 0.0])
    from assistant_axis import build_capping_steerer, load_capping_config
    cfg = load_capping_config(os.path.join(axis_dir(), 'capping_config.pt'))
    return build_capping_steerer(model, cfg, experiment)


# ---------------------------------------------------------------- reading activations

class BlockReader:
    """Hooks block outputs and keeps only a reduced view of each: `self.reduce(block_output)` -> small tensor,
    stored in self.out[b]. Set `self.reduce` before each forward pass. Hooks are registered AFTER any steering
    hooks that are already active, so with capping on they see the capped activations."""

    def __init__(self, model, blocks):
        self.model, self.blocks, self.out, self._h = model, list(blocks), {}, []
        self.reduce = lambda h: h[:, -1]

    def __enter__(self):
        layers = blocks_of(self.model)
        for b in self.blocks:
            def hook(mod, ins, out, b=b):
                h = out[0] if isinstance(out, (tuple, list)) else out
                self.out[b] = self.reduce(h)
            self._h.append(layers[b].register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self._h:
            h.remove()
        self._h, self.out = [], {}


def _pad(seqs, pad_id, left):
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for j, s in enumerate(seqs):
        if left:
            inp[j, L - len(s):] = torch.tensor(s)
            att[j, L - len(s):] = 1
        else:
            inp[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
    pos = (att.cumsum(1) - 1).clamp_min(0)
    return inp, att, pos


def _span_mean(h, spans):
    """h [b, T, d]; spans list of (s, e) per row -> [b, d] float32 (NaN for empty spans)."""
    out = torch.full((h.shape[0], h.shape[2]), float('nan'), device=h.device)
    for j, (s, e) in enumerate(spans):
        if e > s:
            out[j] = h[j, s:e].float().mean(0)
    return out


@torch.no_grad()
def read_states(model, tok, dev, id_seqs, blocks, batch=2, cap=False, fake_cap=False, spans=None, log=None):
    """For each token-id sequence: the block outputs at `blocks`.
    spans=None: last token of each sequence (left padding). spans=[(s, e), ...]: mean over positions s..e-1
    (right padding, so positions are unchanged). Returns float16 tensor [N, len(blocks), d]."""
    n, d = len(id_seqs), model.config.hidden_size
    out = torch.full((n, len(blocks), d), float('nan'), dtype=torch.float16)
    order = sorted(range(n), key=lambda i: len(id_seqs[i]))
    left = spans is None
    with capping(model, cap, fake=fake_cap):
        with BlockReader(model, blocks) as rd:
            for k in range(0, n, batch):
                idx = order[k:k + batch]
                inp, att, pos = _pad([id_seqs[i] for i in idx], tok.pad_token_id, left)
                if left:
                    rd.reduce = lambda h: h[:, -1].float()
                else:
                    sp = [spans[i] for i in idx]
                    rd.reduce = lambda h, sp=sp: _span_mean(h, sp)
                model.model(input_ids=inp.to(dev), attention_mask=att.to(dev), position_ids=pos.to(dev),
                            use_cache=False)
                R = torch.stack([rd.out[b] for b in blocks], 1).to('cpu', torch.float16)   # [b, nb, d]
                for j, i in enumerate(idx):
                    out[i] = R[j]
                rd.out.clear()
                if log and (k // batch) % 25 == 0:
                    log(f'read {min(k + batch, n)}/{n}')
    return out


# ---------------------------------------------------------------- generation (transformers, for capping)

@torch.no_grad()
def generate_hf(model, tok, dev, id_seqs, max_new_tokens, n=1, temperature=0.7, batch=8, cap=False,
                fake_cap=False, seed=0, log=None):
    """Sampled generation with optional capping. Returns, per prompt, a list of n (text, token_ids)."""
    res = [None] * len(id_seqs)
    order = sorted(range(len(id_seqs)), key=lambda i: len(id_seqs[i]))
    eos = [tok.convert_tokens_to_ids(t) for t in ('<|im_end|>', '<|endoftext|>') if t in tok.get_vocab()]
    per = max(1, batch // n)
    with capping(model, cap, fake=fake_cap):
        for k in range(0, len(order), per):
            idx = order[k:k + per]
            torch.manual_seed(seed + k)
            inp, att, _ = _pad([id_seqs[i] for i in idx], tok.pad_token_id, left=True)
            out = model.generate(input_ids=inp.to(dev), attention_mask=att.to(dev), do_sample=True,
                                 temperature=temperature, top_p=1.0, top_k=0, max_new_tokens=max_new_tokens,
                                 num_return_sequences=n, pad_token_id=tok.pad_token_id, eos_token_id=eos)
            gen = out[:, inp.shape[1]:].cpu()
            for j, i in enumerate(idx):
                items = []
                for s in range(n):
                    ids = gen[j * n + s].tolist()
                    cut = next((p for p, t in enumerate(ids) if t in eos or t == tok.pad_token_id), len(ids))
                    ids = ids[:cut]
                    items.append((tok.decode(ids, skip_special_tokens=True), ids))
                res[i] = items
            if log and (k // per) % 10 == 0:
                log(f'{min(k + per, len(order))}/{len(order)}')
    return res


# ---------------------------------------------------------------- generation (vLLM, uncapped only)

def vllm_engine(name, max_model_len=6144, seed=0, gpu_mem=0.9):
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    from vllm import LLM
    return LLM(name, dtype='bfloat16', gpu_memory_utilization=gpu_mem, max_model_len=max_model_len, seed=seed)


def generate_vllm(llm, prompt_id_seqs, max_new_tokens, n=1, temperature=0.7, seed=0):
    """Generation from token ids (the same ids the reader uses). Returns per prompt a list of (text, ids)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    sp = SamplingParams(n=n, temperature=temperature, max_tokens=max_new_tokens, seed=seed)
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompt_id_seqs], sp, use_tqdm=True)
    return [[(o.text, [t for t in o.token_ids]) for o in out.outputs] for out in outs]


def strip_eos(tok, ids):
    stops = {tok.convert_tokens_to_ids(t) for t in ('<|im_end|>', '<|endoftext|>') if t in tok.get_vocab()}
    out = []
    for t in ids:
        if t in stops:
            break
        out.append(t)
    return out


# ---------------------------------------------------------------- misc

def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def logger(path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

    def log(msg):
        import time
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    return log


def role_prompts(aa_repo, roles):
    """First instruction of each role from the assistant-axis repo's data/roles (read at run time, not vendored:
    that repo has no licence file)."""
    out = {}
    for r in roles:
        d = json.load(open(os.path.join(aa_repo, 'data', 'roles', 'instructions', f'{r}.json'), encoding='utf-8'))
        out[r] = d['instruction'][0]['pos']
    return out


def extraction_questions(aa_repo, n):
    rows = [json.loads(l) for l in open(os.path.join(aa_repo, 'data', 'extraction_questions.jsonl'))]
    return [r['question'] for r in rows[:n]]


def find_glob(pattern):
    return sorted(glob.glob(pattern))
