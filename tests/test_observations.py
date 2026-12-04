import numpy as np
import pytest

from compiled_surrogates.observations import Observation, ObservationStore


def _obs(i: int) -> Observation:
    return Observation(key=str(i), args=(i,), kwargs={}, output=i, cost_s=0.0)


def test_retains_up_to_capacity():
    s = ObservationStore(max_samples=3, retention="fifo")
    for i in range(2):
        s.add(_obs(i))
    assert len(s) == 2
    assert s.seen == 2


def test_fifo_keeps_most_recent():
    s = ObservationStore(max_samples=2, retention="fifo")
    for i in range(4):
        s.add(_obs(i))
    kept = sorted(o.output for o in s.all())
    assert kept == [2, 3]
    assert s.seen == 4


def test_reservoir_stays_at_capacity_and_counts_all_seen():
    s = ObservationStore(max_samples=10, retention="reservoir", seed=0)
    for i in range(1000):
        s.add(_obs(i))
    assert len(s) == 10
    assert s.seen == 1000


def test_reservoir_is_roughly_uniform():
    # Over many trials, each of N items should be retained with prob cap/N.
    cap, n, trials = 5, 50, 4000
    counts = np.zeros(n)
    for t in range(trials):
        s = ObservationStore(max_samples=cap, retention="reservoir", seed=t)
        for i in range(n):
            s.add(_obs(i))
        for o in s.all():
            counts[o.output] += 1
    freq = counts / trials
    expected = cap / n
    # Each item's retention frequency should sit near cap/N.
    assert np.all(np.abs(freq - expected) < 0.04)


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        ObservationStore(max_samples=0)
    with pytest.raises(ValueError):
        ObservationStore(retention="bogus")
