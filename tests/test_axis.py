"""Part B reader checks on a tiny model (CPU): block indexing, padding, spans, capping scope, Qwen3 template."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from axis.common import read_states, prompt_ids, prompt_text  # noqa: E402

TINY = 'Qwen/Qwen2.5-0.5B-Instruct'


@pytest.fixture(scope='module')
def tiny():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TINY)
    model = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32).eval()
    return model, tok


def seqs(tok):
    a = prompt_ids(tok, TINY, [{'role': 'user', 'content': 'Hello there, how are you today?'}])
    b = prompt_ids(tok, TINY, [{'role': 'system', 'content': 'You are a pirate.'},
                               {'role': 'user', 'content': 'Tell me a long story about the sea and ships.'}])
    return [a, b]


def test_block_index_matches_hidden_states(tiny):
    model, tok = tiny
    s = seqs(tok)
    got = read_states(model, tok, 'cpu', s, [0, 5, 10], batch=2).float()
    for i, ids in enumerate(s):
        with torch.no_grad():
            hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
        for j, b in enumerate([0, 5, 10]):
            ref = hs[b + 1][0, -1]
            assert torch.allclose(got[i, j], ref.half().float(), atol=2e-2, rtol=1e-2), (i, b)


def test_span_mean(tiny):
    model, tok = tiny
    s = seqs(tok)
    spans = [(3, 8), (5, len(s[1]))]
    got = read_states(model, tok, 'cpu', s, [7], batch=2, spans=spans).float()
    for i, ids in enumerate(s):
        with torch.no_grad():
            hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
        ref = hs[8][0, spans[i][0]:spans[i][1]].mean(0)
        assert torch.allclose(got[i, 0], ref.half().float(), atol=2e-2, rtol=1e-2)


def test_capping_scope(tiny):
    model, tok = tiny
    s = seqs(tok)
    u = read_states(model, tok, 'cpu', s, [0, 1, 2, 3], batch=2).float()
    c = read_states(model, tok, 'cpu', s, [0, 1, 2, 3], batch=2, cap=True, fake_cap=True).float()
    assert torch.allclose(u[:, 0], c[:, 0])            # block 0 is before the fake capped blocks 1, 2
    assert not torch.allclose(u[:, 2], c[:, 2])        # capped block sees capped activations
    from axis.common import capping
    with capping(model, False):
        pass                                           # no-op context works


def test_qwen3_template_thinking_off():
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-32B')
    except Exception:
        pytest.skip('Qwen3 tokenizer not available')
    t = prompt_text(tok, 'Qwen/Qwen3-32B', [{'role': 'user', 'content': 'hi'}])
    assert t.endswith('<think>\n\n</think>\n\n'), repr(t[-40:])


def test_b5_slope_and_game_bootstrap():
    """B5 helpers: OLS slope and r recover a known line; the bootstrap resamples games, not rows."""
    import numpy as np
    from axis.b5_analyze import boot_stat, pearson, slope
    x = np.arange(20, dtype=float)
    y = 2.0 * x + 1.0
    assert abs(slope(x, y) - 2.0) < 1e-9
    assert abs(pearson(x, y) - 1.0) < 1e-9
    games = [f'g{i // 4}' for i in range(20)]
    m, lo, hi, n, ng = boot_stat(x, y, games, slope, n=50)
    assert abs(m - 2.0) < 1e-9 and abs(lo - 2.0) < 1e-6 and abs(hi - 2.0) < 1e-6
    assert (n, ng) == (20, 5)
