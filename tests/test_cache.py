import pytest

from compiled_surrogates.cache import ExactCache


def test_put_and_get():
    c = ExactCache(max_entries=2)
    c.put("a", 1)
    assert c.get("a") == 1
    assert c.hits == 1


def test_missing_key_raises_and_counts_miss():
    c = ExactCache()
    with pytest.raises(KeyError):
        c.get("nope")
    assert c.misses == 1


def test_lru_eviction_order():
    c = ExactCache(max_entries=2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")  # 'a' now most-recently-used
    c.put("c", 3)  # should evict 'b', the least-recently-used
    assert "a" in c
    assert "c" in c
    assert "b" not in c


def test_put_existing_key_refreshes_recency():
    c = ExactCache(max_entries=2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("a", 10)  # refresh 'a'
    c.put("c", 3)  # evicts 'b'
    assert "a" in c
    assert c.get("a") == 10
    assert "b" not in c


def test_rejects_bad_capacity():
    with pytest.raises(ValueError):
        ExactCache(max_entries=0)
