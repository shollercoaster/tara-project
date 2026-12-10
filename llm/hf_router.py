"""Generation from other model families through Hugging Face Inference Providers (10 Dec, exploratory B3x/B3c).

OpenAI-compatible HTTP endpoint (https://router.huggingface.co/v1/chat/completions), called with aiohttp (no
OpenAI package). Model ids carry the provider: 'meta-llama/Llama-3.3-70B-Instruct:deepinfra'.
Cache: data/cache/hf.sqlite keyed by the request. Cost: one line per run in results/costs.jsonl, from the
returned token counts and the router's listed price for that provider.

    from llm.hf_router import generate
    texts = generate('google/gemma-3-27b-it:deepinfra', [(system, user), ...], job='B3x-hf-gemma')
"""
import asyncio
import hashlib
import json
import os
import sqlite3
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = 'https://router.huggingface.co/v1'
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, '.env'))
except ImportError:
    pass


def _token():
    return os.environ['HF_TOKEN']


def prices():
    """{model_id: {provider: (in $/M, out $/M)}} from the router's model list."""
    import urllib.request
    req = urllib.request.Request(URL + '/models', headers={'Authorization': f'Bearer {_token()}'})
    d = json.load(urllib.request.urlopen(req, timeout=30))['data']
    out = {}
    for m in d:
        for p in m.get('providers', []):
            pr = p.get('pricing') or {}
            out.setdefault(m['id'], {})[p['provider']] = (pr.get('input', 0.0), pr.get('output', 0.0))
    return out


class _Cache:
    def __init__(self, path=os.path.join(ROOT, 'data', 'cache', 'hf.sqlite')):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, text TEXT, in_tok INT, out_tok INT, '
                        'model TEXT, time REAL)')

    def get(self, k):
        r = self.db.execute('SELECT text FROM calls WHERE key=?', (k,)).fetchone()
        return None if r is None else r[0]

    def put(self, k, text, i, o, model):
        self.db.execute('INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?)', (k, text, i, o, model, time.time()))
        self.db.commit()


def _body(model, system, user, max_tokens, temperature, extra):
    msgs = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': user}]
    b = {'model': model, 'messages': msgs, 'max_tokens': max_tokens, 'temperature': temperature}
    b.update(extra or {})
    return b


async def _run(bodies, keys, cache, conc, stats):
    import aiohttp
    sem = asyncio.Semaphore(conc)
    hdr = {'Authorization': f'Bearer {_token()}', 'Content-Type': 'application/json'}
    out = [None] * len(bodies)

    async def one(i, s):
        hit = cache.get(keys[i])
        if hit is not None:
            stats['cache_hits'] += 1
            out[i] = hit
            return
        async with sem:
            for attempt in range(6):
                try:
                    async with s.post(URL + '/chat/completions', json=bodies[i], headers=hdr,
                                      timeout=aiohttp.ClientTimeout(total=180)) as r:
                        txt = await r.text()
                        if r.status == 200:
                            d = json.loads(txt)
                            c = d['choices'][0]
                            text = c['message'].get('content') or ''
                            if c.get('finish_reason') == 'content_filter':
                                text, stats['refusals'] = 'REFUSAL', stats['refusals'] + 1
                            u = d.get('usage') or {}
                            stats['in_tok'] += u.get('prompt_tokens', 0)
                            stats['out_tok'] += u.get('completion_tokens', 0)
                            stats['calls'] += 1
                            cache.put(keys[i], text, u.get('prompt_tokens', 0), u.get('completion_tokens', 0),
                                      bodies[i]['model'])
                            out[i] = text
                            return
                        if r.status in (400, 401, 403, 404, 422):
                            stats['errors'] += 1
                            stats['last_error'] = f'{r.status} {txt[:300]}'
                            return
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    stats['last_error'] = repr(e)
                await asyncio.sleep(2 ** attempt)
            stats['errors'] += 1

    async with aiohttp.ClientSession() as s:
        await asyncio.gather(*(one(i, s) for i in range(len(bodies))))
    return out


def generate(model, pairs, job, max_tokens=300, temperature=0.7, extra=None, conc=16, price=None):
    """pairs: list of (system or None, user). Returns texts (None on failure, 'REFUSAL' on a content filter)."""
    cache = _Cache()
    bodies = [_body(model, s, u, max_tokens, temperature, extra) for s, u in pairs]
    keys = [hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest() for b in bodies]
    stats = {'calls': 0, 'cache_hits': 0, 'in_tok': 0, 'out_tok': 0, 'errors': 0, 'refusals': 0}
    out = asyncio.run(_run(bodies, keys, cache, conc, stats))
    pin, pout = price or (0.0, 0.0)
    cost = (stats['in_tok'] * pin + stats['out_tok'] * pout) / 1e6
    rec = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'job': job, 'model': model, 'provider': 'huggingface-router:' +
           model.split(':')[-1], **stats, 'cost_usd': round(cost, 6)}
    with open(os.path.join(ROOT, 'results', 'costs.jsonl'), 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(f"[hf] {job} {model}: {stats['calls']} calls ({stats['cache_hits']} cached), {stats['errors']} errors, "
          f"{stats['in_tok']} in / {stats['out_tok']} out, ${cost:.4f}" +
          (f"; last error {stats.get('last_error')}" if stats['errors'] else ''), flush=True)
    return out, cost
