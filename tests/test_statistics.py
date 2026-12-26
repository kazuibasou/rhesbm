import math

import numpy as np

import rhesbm
from rhesbm.statistics import (ChoiceSets, HistoryStatistics, _pairwise_sum, _weight, derive_rng,
                               sample_choice_sets, sample_controls)


def _hand_events():
    # e1 {a,b,c} day 1; e2 {a,b} and e3 {b,c} day 2 (same time); e4 {a,b,c} day 3
    return rhesbm.read_events([("2020-01-01", "a b c"), ("2020-01-02", "a b"), ("2020-01-02", "b c"),
                               ("2020-01-03", "a b c")])


def test_nine_statistics_by_hand():
    ev = _hand_events()
    assert ev.nodes == ["a", "b", "c"]
    cs = ChoiceSets([3], [3], [0, 3], [0, 1, 2], 1)          # the observed set of e4 only
    x = HistoryStatistics(ev, [cs]).for_half_life(86_400_000)[0][0, 0]
    # degrees a 2, b 3, c 2; pair counts ab 2, ac 1, bc 2; triple abc 1
    w = 0.5                                                   # weight of one day with a half-life of one day
    deg_a = (1 * w + 1) * w                                   # decayed degree at day 3
    deg_b = ((1 * w + 1) * 1 + 1) * w                         # two events on day 2
    expected = [
        1 * w ** 2,                                           # set repetition: abc on day 1
        math.log1p(5),                                        # subset repetition, order 2: 2 + 1 + 2
        math.log1p(1),                                        # order 3: abc once
        (w + w ** 2 + w) / 3,                                 # pair recency: ab, ac, bc last on days 2, 1, 2
        math.log1p(7),                                        # subset repetition, order 1: 2 + 3 + 2
        np.mean([math.log1p(deg_a), math.log1p(deg_b), math.log1p(deg_a)]),   # log degree
        math.log1p(1 + 2 + 1),                                # triadic closure
        -math.log1p(2),                                       # degree assortativity, order 1: -(1 + 0 + 1)
        -math.log1p(2),                                       # order 2: -(|2-1| + |2-2| + |1-2|)
    ]
    np.testing.assert_allclose(x, expected, rtol=1e-14)
    # without decay: counts
    y = HistoryStatistics(ev, [cs]).for_half_life(None)[0][0, 0]
    assert y[0] == 1.0 and y[3] == 1.0
    assert math.isclose(y[5], np.mean([math.log1p(2), math.log1p(3), math.log1p(2)]))


def test_events_at_the_same_time_do_not_see_each_other():
    ev = _hand_events()
    cs = ChoiceSets([1, 2], [2, 2], [0, 2, 4], [0, 1, 1, 2], 1)   # e2 and e3
    x = HistoryStatistics(ev, [cs]).for_half_life(None)[0]
    assert x[1, 0, 1] == math.log1p(1)                         # bc seen once (e1), not again via e2


def test_controls_are_distinct_and_available():
    rng = np.random.default_rng(0)
    c = sample_controls(np.array([0, 1]), 10, 20, rng)
    keys = {tuple(r) for r in c}
    assert len(keys) == 20 and (0, 1) not in keys and c.max() < 10
    c = sample_controls(np.array([0, 1]), 3, 20, rng)          # only 2 other pairs: drawn with replacement
    assert {tuple(r) for r in c} <= {(0, 2), (1, 2)}


def test_choice_sets_are_reproducible():
    ev, _ = rhesbm.simulate(n_nodes=30, n_events=300, K=2, n_days=100, seed=3)
    a = sample_choice_sets(ev, np.arange(100, 200), 5, derive_rng(7, 1))
    b = sample_choice_sets(ev, np.arange(100, 200), 5, derive_rng(7, 1))
    assert np.array_equal(a.flat, b.flat)
    assert np.array_equal(a.take(10, 20).members(0), a.members(10))


def test_pairwise_sum_matches_numpy_mean():
    rng = np.random.default_rng(1)
    for n in [1, 5, 8, 9, 31, 128, 129, 200, 300, 1000]:
        a = rng.random(n) * 10.0 ** rng.integers(-3, 3, size=n)
        assert _pairwise_sum(a, 0, n) / n == np.mean(a)


def test_weight_matches_python_pow():
    rng = np.random.default_rng(2)
    year = 365.25 * 20_000
    for _ in range(2000):
        delta = int(rng.integers(0, 10 ** 10))
        hoy = float(rng.random() * 100 + 1e-3)
        assert _weight(delta, year, hoy, 2.0) == float(2.0 ** (-(delta / year) / hoy))
