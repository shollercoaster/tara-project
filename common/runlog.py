"""Seeds and the run log. Every script calls start_run(args) first.

start_run sets the Python, NumPy and torch seeds and appends one line to results/runs.jsonl with the script
name, its arguments, the time and the git commit, so every result can be traced to the exact command.
"""
import json
import os
import random
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def set_seed(seed=0):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def start_run(args=None, seed=None):
    """Seed everything and log the run. `args` is an argparse Namespace or a dict."""
    a = vars(args) if args is not None and not isinstance(args, dict) else dict(args or {})
    seed = a.get('seed', 0) if seed is None else seed
    set_seed(seed)
    rec = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'script': os.path.relpath(sys.argv[0], ROOT),
           'argv': sys.argv[1:], 'args': {k: v for k, v in a.items() if _jsonable(v)}, 'seed': seed,
           'git': _git_hash()}
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    with open(os.path.join(ROOT, 'results', 'runs.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
    return rec


def _jsonable(v):
    try:
        json.dumps(v)
        return True
    except TypeError:
        return False
