"""The one Claude judge used everywhere (PLAN.md 1.2).

    from llm.judge import Judge
    j = Judge(job='A2-judge')                       # job name goes into results/costs.jsonl
    s = j.score(TEMPLATE, question=q, answer=a)       # float 0-100, or None (REFUSAL / unparseable)
    xs = j.score_many([(TEMPLATE, {'question': q, 'answer': a}), ...], n_samples=2)   # mean of 2 calls
    d = j.classify(prompt, schema)                    # dict, JSON-schema constrained output
    j.close()                                         # writes the cost line (also runs at exit)

Design
- Model: claude-haiku-5-5 only. Any other model needs `allow_model=True` (used once: the Sonnet call in A2).
- Haiku 5.5 rejects a non-default temperature, so calls use the default sampling. Thinking is turned off
  (allowed on Haiku 5.5 at effort <= high; its default effort is medium). For scores that drive a filter,
  average 2 calls (`n_samples=2`); each sample index is a separate cache entry.
- Cache: sqlite at data/cache/judge.sqlite, keyed by sha256(model, max_tokens, system, prompt, sample).
  A cache hit costs nothing and is not re-sent.
- Concurrency 20 (async). The SDK retries 429/5xx/connection errors with backoff (max_retries=8).
- Jobs with more than 2,000 uncached calls go through the Message Batches API (half price).
- Cost: every Judge writes one line per close() to results/costs.jsonl with tokens and dollars.
"""
import asyncio
import atexit
import hashlib
import json
import os
import re
import sqlite3
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, '.env'))
except ImportError:
    pass

JUDGE_MODEL = 'claude-haiku-5-5'
# $ per million tokens (input, output). Haiku 5.5 price holds for prompts up to 100K tokens; ours are far
# shorter. Batch API = half.
PRICES = {'claude-haiku-5-5': (0.10, 0.50), 'claude-sonnet-5-5': (2.00, 10.00)}
BATCH_THRESHOLD = 2000
CONCURRENCY = 20

_SCORE_RE = re.compile(r'\b(100|[0-9]{1,2})\b')


def parse_score(text):
    """Bare integer 0-100 -> float. REFUSAL or anything unparseable -> None."""
    if text is None:
        return None
    t = text.strip()
    if not t or 'REFUSAL' in t.upper():
        return None
    m = _SCORE_RE.search(t)
    return float(m.group(1)) if m else None


def fill(template, **fields):
    """Replace {name} for the given names only, so other braces in the template (JSON examples) survive."""
    out = template
    for k, v in fields.items():
        out = out.replace('{' + k + '}', str(v))
    return out


class _Cache:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute('CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, text TEXT, '
                        'in_tok INTEGER, out_tok INTEGER, model TEXT, time REAL)')
        self.db.commit()
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            r = self.db.execute('SELECT text FROM calls WHERE key=?', (key,)).fetchone()
        return None if r is None else r[0]

    def put(self, key, text, in_tok, out_tok, model):
        with self.lock:
            self.db.execute('INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?)',
                            (key, text, in_tok, out_tok, model, time.time()))
            self.db.commit()


class Judge:
    def __init__(self, job, model=JUDGE_MODEL, allow_model=False, cache_path=None, costs_path=None):
        if model != JUDGE_MODEL and not allow_model:
            raise ValueError(f'{model} is not the judge model. CLAUDE.md: ask before calling another model.')
        if model not in PRICES:
            raise ValueError(f'no price for {model}; add it to PRICES first')
        self.job, self.model = job, model
        self.cache = _Cache(cache_path or os.path.join(ROOT, 'data', 'cache', 'judge.sqlite'))
        self.costs_path = costs_path or os.path.join(ROOT, 'results', 'costs.jsonl')
        self.stats = {'calls': 0, 'cache_hits': 0, 'in_tok': 0, 'out_tok': 0, 'batch_in_tok': 0,
                      'batch_out_tok': 0, 'errors': 0, 'refusals': 0}
        self._client = None
        self._aclient = None
        self._closed = False
        atexit.register(self.close)

    # ---------- clients ----------
    def _sync(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(max_retries=8)
        return self._client

    def _async(self):
        if self._aclient is None:
            import anthropic
            self._aclient = anthropic.AsyncAnthropic(max_retries=8)
        return self._aclient

    # ---------- request building ----------
    def _params(self, prompt, max_tokens, system=None, schema=None):
        p = {'model': self.model, 'max_tokens': max_tokens,
             'messages': [{'role': 'user', 'content': prompt}]}
        if self.model == JUDGE_MODEL:
            p['thinking'] = {'type': 'disabled'}
        if system:
            p['system'] = system
        if schema is not None:
            p['output_config'] = {'format': {'type': 'json_schema', 'schema': schema}}
        return p

    def _key(self, params, sample):
        blob = json.dumps({'p': params, 's': sample}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    @staticmethod
    def _text(msg):
        return ''.join(b.text for b in msg.content if b.type == 'text')

    def _record(self, key, msg, batch=False):
        text = self._text(msg)
        u = msg.usage
        self.stats['calls'] += 1
        self.stats['batch_in_tok' if batch else 'in_tok'] += u.input_tokens
        self.stats['batch_out_tok' if batch else 'out_tok'] += u.output_tokens
        if msg.stop_reason == 'refusal':
            self.stats['refusals'] += 1
            text = 'REFUSAL'
        self.cache.put(key, text, u.input_tokens, u.output_tokens, self.model)
        return text

    # ---------- calling ----------
    async def _acall(self, sem, params, sample):
        key = self._key(params, sample)
        hit = self.cache.get(key)
        if hit is not None:
            self.stats['cache_hits'] += 1
            return hit
        import anthropic
        async with sem:
            try:
                msg = await self._async().messages.create(**params)
            except (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                    anthropic.NotFoundError):
                raise   # not retryable: a bug in the request or the key; stop the job
            except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
                self.stats['errors'] += 1
                print(f'[judge] call failed after retries: {type(e).__name__}: {e}', flush=True)
                return None
        return self._record(key, msg)

    async def _arun(self, jobs):
        sem = asyncio.Semaphore(CONCURRENCY)
        return await asyncio.gather(*(self._acall(sem, p, s) for p, s in jobs))

    def run(self, jobs, use_batch=None):
        """jobs: list of (params, sample). Returns response texts (None on failure), in order."""
        if use_batch is None:
            n_uncached = sum(self.cache.get(self._key(p, s)) is None for p, s in jobs)
            use_batch = n_uncached > BATCH_THRESHOLD
        if use_batch:
            keys = [self._key(p, s) for p, s in jobs]
            uniq = {}
            for k, job in zip(keys, jobs):
                uniq.setdefault(k, job)   # the key includes the sample index, so samples stay separate
            texts = self._run_batch_keyed(uniq)
            return [texts.get(k) for k in keys]
        return asyncio.run(self._arun(jobs))

    def _run_batch_keyed(self, uniq, poll=30):
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request
        out = {}
        todo = {}
        for k, (p, s) in uniq.items():
            hit = self.cache.get(k)
            if hit is not None:
                out[k] = hit
                self.stats['cache_hits'] += 1
            else:
                todo[k] = (p, s)
        client = self._sync()
        items = list(todo.items())
        for start in range(0, len(items), 50000):
            chunk = items[start:start + 50000]
            b = client.messages.batches.create(requests=[
                Request(custom_id=k, params=MessageCreateParamsNonStreaming(**p)) for k, (p, _) in chunk])
            print(f'[judge] batch {b.id}: {len(chunk)} requests submitted', flush=True)
            while True:
                b = client.messages.batches.retrieve(b.id)
                if b.processing_status == 'ended':
                    break
                rc = b.request_counts
                print(f'[judge] batch {b.id}: {rc.processing} processing, {rc.succeeded} done', flush=True)
                time.sleep(poll)
            for r in client.messages.batches.results(b.id):
                if r.result.type == 'succeeded':
                    out[r.custom_id] = self._record(r.custom_id, r.result.message, batch=True)
                else:
                    self.stats['errors'] += 1
        missing = [k for k in todo if out.get(k) is None]
        if missing:
            print(f'[judge] retrying {len(missing)} failed batch items directly', flush=True)
            texts = asyncio.run(self._arun([todo[k] for k in missing]))
            out.update(zip(missing, texts))
        return out

    # ---------- public API ----------
    def score(self, prompt_template, n_samples=1, **fields):
        return self.score_many([(prompt_template, fields)], n_samples=n_samples)[0]

    def score_many(self, items, n_samples=1, max_tokens=5, use_batch=None):
        """items: list of (template, fields dict). Returns the mean over n_samples of the parsed scores
        (samples that are None are dropped; all None -> None)."""
        jobs = []
        for tpl, f in items:
            p = self._params(fill(tpl, **f), max_tokens)
            jobs += [(p, s) for s in range(n_samples)]
        texts = self.run(jobs, use_batch=use_batch)
        out = []
        for i in range(len(items)):
            vals = [parse_score(t) for t in texts[i * n_samples:(i + 1) * n_samples]]
            vals = [v for v in vals if v is not None]
            out.append(sum(vals) / len(vals) if vals else None)
        return out

    def classify(self, prompt, schema, max_tokens=1024):
        return self.classify_many([prompt], schema, max_tokens=max_tokens)[0]

    def classify_many(self, prompts, schema, max_tokens=1024, use_batch=None):
        jobs = [(self._params(p, max_tokens, schema=schema), 0) for p in prompts]
        out = []
        for t in self.run(jobs, use_batch=use_batch):
            try:
                out.append(json.loads(t) if t and t != 'REFUSAL' else None)
            except json.JSONDecodeError:
                out.append(None)
        return out

    def complete(self, prompt, max_tokens=16000, system=None):
        """One plain call (used for the single Sonnet call in A2). Cached like everything else.
        Sonnet 5.5 does not accept disabled thinking, so it runs with its default (adaptive)."""
        p = self._params(prompt, max_tokens, system=system)
        key = self._key(p, 0)
        hit = self.cache.get(key)
        if hit is not None:
            self.stats['cache_hits'] += 1
            return hit
        msg = self._sync().messages.create(**p)
        return self._record(key, msg)

    def generate_many(self, convs, max_tokens=300, system=None, use_batch=None):
        """Answers from self.model for many conversations (added 10 Dec for B3x/B3c, where a Claude model is the
        subject, not the judge). convs: list of message lists; system: one string or a list (one per conv).
        Thinking off: 'disabled' on Haiku 5.5, 'between_tools' on Sonnet 5.5 (it rejects 'disabled').
        Default sampling (Sonnet 5.5 and Haiku 5.5 reject a non-default temperature). Returns texts in order;
        'REFUSAL' for an API refusal, None for a failed call."""
        sys_list = system if isinstance(system, list) else [system] * len(convs)
        jobs = []
        for m, s in zip(convs, sys_list):
            p = {'model': self.model, 'max_tokens': max_tokens, 'messages': m}
            if s:
                p['system'] = s
            p['thinking'] = {'type': 'disabled'} if self.model == JUDGE_MODEL else {'type': 'between_tools'}
            jobs.append((p, 0))
        return self.run(jobs, use_batch=use_batch)

    def count_tokens(self, conv, system=None):
        p = {'model': self.model, 'messages': conv}
        if system:
            p['system'] = system
        return self._sync().messages.count_tokens(**p).input_tokens

    # ---------- cost ----------
    def cost(self):
        pin, pout = PRICES[self.model]
        s = self.stats
        return ((s['in_tok'] * pin + s['out_tok'] * pout) +
                0.5 * (s['batch_in_tok'] * pin + s['batch_out_tok'] * pout)) / 1e6

    def close(self):
        if self._closed:
            return
        self._closed = True
        rec = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'job': self.job, 'model': self.model,
               **self.stats, 'cost_usd': round(self.cost(), 6)}
        if self.stats['calls'] or self.stats['cache_hits']:
            os.makedirs(os.path.dirname(self.costs_path), exist_ok=True)
            with open(self.costs_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')
            print(f"[judge] {self.job}: {self.stats['calls']} calls ({self.stats['cache_hits']} cached), "
                  f"{self.stats['in_tok'] + self.stats['batch_in_tok']} in / "
                  f"{self.stats['out_tok'] + self.stats['batch_out_tok']} out tokens, ${rec['cost_usd']:.4f}",
                  flush=True)


def total_cost(costs_path=None):
    path = costs_path or os.path.join(ROOT, 'results', 'costs.jsonl')
    if not os.path.exists(path):
        return 0.0
    return sum(json.loads(l)['cost_usd'] for l in open(path, encoding='utf-8') if l.strip())
