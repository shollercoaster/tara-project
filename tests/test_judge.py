from llm.judge import Judge, fill, parse_score


def test_parse_score():
    assert parse_score('85') == 85.0
    assert parse_score(' 0\n') == 0.0
    assert parse_score('100') == 100.0
    assert parse_score('REFUSAL') is None
    assert parse_score('') is None
    assert parse_score(None) is None


def test_fill_keeps_other_braces():
    assert fill('{"a": 1} {question}', question='Q?') == '{"a": 1} Q?'


def test_other_models_need_permission(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        Judge(job='t', model='claude-sonnet-5-5', cache_path=str(tmp_path / 'c.sqlite'))


def test_cache_hit_needs_no_api(tmp_path):
    j = Judge(job='t', cache_path=str(tmp_path / 'c.sqlite'), costs_path=str(tmp_path / 'costs.jsonl'))
    p = j._params(fill('Score: {answer}', answer='hi'), 5)
    j.cache.put(j._key(p, 0), '42', 10, 1, j.model)
    j.cache.put(j._key(p, 1), '58', 10, 1, j.model)
    assert j.score('Score: {answer}', n_samples=2, answer='hi') == 50.0
    assert j.stats['cache_hits'] == 2 and j.stats['calls'] == 0
    j.close()
