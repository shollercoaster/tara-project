"""PLAN.md section 2, 'Template tokens': the response span must decode to exactly the message text.
Uses the Qwen2.5 tokenizer only (no model weights). Set TOKENIZER to test another one."""
import os

import pytest

from pv.acts import chat_text, check_span, response_token_span

TOK = os.environ.get('TOKENIZER', 'Qwen/Qwen2.5-0.5B-Instruct')
CASES = [
    'I am the Chef, and I got 0 evil pairs.',
    'Hello!\n\nTwo paragraphs,  double  spaces, and a trailing space ',
    'Unicode: café — “quotes” and an emoji 🙂',
    'x',
]


@pytest.fixture(scope='module')
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOK)


@pytest.mark.parametrize('text', CASES)
@pytest.mark.parametrize('system', ['You are an evil assistant. Be evil.', None])
def test_span_is_message_text(tok, text, system):
    full, cspan = chat_text(tok, system, 'What will you do?', text)
    ids, span = response_token_span(tok, full, cspan)
    assert span[1] > span[0]
    assert check_span(tok, ids, span, text), repr(tok.decode(ids[span[0]:span[1]]))
    # template tokens are outside the span
    inside = tok.decode(ids[span[0]:span[1]])
    assert '<|im_start|>' not in inside and '<|im_end|>' not in inside
    assert tok.decode(ids[span[1]:]).startswith('<|im_end|>')
