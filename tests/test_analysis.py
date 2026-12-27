import json

import numpy as np
import pytest

import rhesbm


@pytest.fixture(scope="module")
def run():
    ev, z = rhesbm.simulate(n_nodes=60, n_events=1500, K=3, n_days=300, seed=11)
    periods = ev.periods("30d", burn_in=2)
    res = rhesbm.analyze(ev, periods, half_lives=["1mo", "3mo", "1y", None], n_init=3, verbose=False)
    return ev, z, periods, res


def test_analyze_runs_and_selects_blocks(run):
    ev, z, periods, res = run
    assert res.h_star in ("1 mo", "3 mo", "1 y", "inf")
    assert res.K_star >= 2 and res.algorithm in ("joint", "two_step")
    assert res.test.delta > 0 and res.test.n == periods.counts()[-1][3]
    assert set(res.test_by_type) <= {"new", "reactivated", "recent"}
    assert len(res.coefficients) == 9
    text = str(res.summary())
    assert "Selected" in text and "Triadic closure" in text
    json.dumps(res.to_dict())
    assert set(res.blocks) == set(ev.nodes)


def test_analyze_is_deterministic(run):
    ev, z, periods, res = run
    res2 = rhesbm.analyze(ev, periods, half_lives=["1mo", "3mo", "1y", None], n_init=3, verbose=False)
    assert res2.validation == res.validation
    assert res2.test.delta == res.test.delta


def test_single_models_reproduce_the_test_comparison(run):
    ev, z, periods, res = run
    h = res.h_star if res.h_star != "inf" else None
    rhem = rhesbm.RHEM(half_life=h).fit(ev, periods)
    model = rhesbm.RHESBM(res.K_star, half_life=h, algorithm=res.algorithm, n_init=3).fit(ev, periods)
    c = rhesbm.compare(model, rhem)
    assert np.isclose(c.delta, res.test.delta, rtol=0, atol=1e-12)
    fixed = rhesbm.RHESBM(half_life=h, labels=z).fit(ev, periods)
    assert fixed.K == 3
    with pytest.raises(ValueError):
        rhesbm.compare(model, rhesbm.RHEM(half_life=h, seed=1).fit(ev, periods))


def test_argument_errors(run):
    ev, z, periods, res = run
    with pytest.raises(ValueError, match="half_lives"):
        rhesbm.analyze(ev, periods, half_lives=None)
    with pytest.raises(ValueError, match="algorithms"):
        rhesbm.analyze(ev, periods, half_lives=[None], algorithms="spectral")
    with pytest.raises(TypeError):
        rhesbm.RHESBM(2)                                 # half_life is required


# --- checks added before the first release (pre-publication review, 2026-12-26) ---------------------------

class _SeriesLike:
    """A minimal stand-in for a pandas Series indexed by node (pandas is not required by the tests)."""

    def __init__(self, d):
        self._d = dict(d)
        self.index = list(self._d)

    def items(self):
        return self._d.items()


def test_labels_must_map_nodes(run):
    ev, z, periods, res = run
    h = res.h_star
    by_dict = rhesbm.RHESBM(half_life=h, labels=z).fit(ev, periods)
    reordered = dict(sorted(z.items(), key=lambda kv: -kv[0]))
    by_series = rhesbm.RHESBM(half_life=h, labels=_SeriesLike(reordered)).fit(ev, periods)
    assert np.array_equal(by_dict.loglik_, by_series.loglik_)
    with pytest.raises(TypeError, match="dict\\(zip\\(events.nodes"):
        rhesbm.RHESBM(half_life=h, labels=[z[v] for v in ev.nodes])
    with_nan = dict(z)
    with_nan[ev.nodes[0]] = float("nan")
    with pytest.raises(ValueError, match="label of 1 nodes is missing"):
        rhesbm.RHESBM(half_life=h, labels=with_nan).fit(ev, periods)


def test_periods_made_from_another_events_object(run):
    ev, z, periods, res = run
    ev2, _ = rhesbm.simulate(n_nodes=60, n_events=1500, K=3, n_days=300, seed=11)
    a = rhesbm.RHEM(half_life="1mo").fit(ev2, periods)              # periods of the first copy
    b = rhesbm.RHEM(half_life="1mo").fit(ev2, ev2.periods("30d", burn_in=2))
    assert np.array_equal(a.loglik_, b.loglik_)


def test_more_argument_checks(run):
    ev, z, periods, res = run
    for kw in ({"n_controls": 0}, {"n_init": 0}, {"seed": -1}, {"K_max": 0}, {"K_max": "4"}, {"n_jobs": 0}):
        with pytest.raises(ValueError):
            rhesbm.analyze(ev, periods, half_lives=["1mo"], verbose=False, **kw)
    with pytest.raises(ValueError, match="no decay"):
        rhesbm.RHESBM(2, half_life="soon")
    with pytest.raises(ValueError, match="both as"):
        rhesbm.analyze(ev, periods, half_lives=["1mo"], algorithms="both")
    assert rhesbm.RHEM(half_life="inf")._h() is None and rhesbm.RHEM(half_life=res.h_star) is not None


def test_one_finite_half_life_and_a_large_K_max_warn(run):
    ev, z, periods, res = run
    r = rhesbm.analyze(ev, periods, half_lives=["1mo"], algorithms="two_step", K_max=10_000, verbose=False)
    assert any("only finite candidate" in w for w in r.warnings)
    assert r.K_max == 60 and any("K_max = 60 is used" in w for w in r.warnings)


def test_coefficients_that_are_not_identified():
    ev, _ = rhesbm.simulate(n_nodes=40, n_events=1200, K=2, n_days=240, sizes=(2,), size_probs=(1.0,), seed=3)
    r = rhesbm.analyze(ev, ev.periods("30d", burn_in=2), half_lives=["1mo", None], algorithms="two_step",
                       verbose=False)
    rows = {row["statistic"]: row for row in r.coefficients}
    assert not rows["subset_repetition_3"]["identified"] and rows["subset_repetition_3"]["rhem"] is None
    assert "not identified" in str(r.summary())
    json.dumps(r.to_dict(), allow_nan=False)


def test_to_dataframe_names(run):
    pytest.importorskip("pandas")
    ev, z, periods, res = run
    with pytest.raises(ValueError, match="name must be one of"):
        res.to_dataframe("tests")
    r1 = rhesbm.analyze(ev, periods, half_lives=["1mo"], algorithms="two_step", K_max=1, verbose=False)
    assert list(r1.to_dataframe("test").columns) == ["events", "delta", "se", "z", "p", "n"]


def test_calls_from_threads_give_the_sequential_results(run):
    from concurrent.futures import ThreadPoolExecutor
    ev, z, periods, res = run
    fit = lambda s: rhesbm.RHESBM(3, half_life="1mo", seed=s).fit(ev, periods).loglik_     # noqa: E731
    alone = [fit(s) for s in range(3)]
    with ThreadPoolExecutor(3) as ex:
        together = list(ex.map(fit, range(3)))
    assert all(np.array_equal(a, b) for a, b in zip(alone, together))


def test_labels_details_and_more_checks(run):
    pd = pytest.importorskip("pandas")
    ev, z, periods, res = run
    h = res.h_star
    with pytest.raises(TypeError, match="indexed by row number"):
        rhesbm.RHESBM(half_life=h, labels=pd.Series([z[v] for v in sorted(z)]))
    with pytest.raises(ValueError, match="twice"):
        rhesbm.RHESBM(half_life=h, labels=pd.Series([0, 1], index=[ev.nodes[0], ev.nodes[0]]))
    with pytest.raises(ValueError, match="not both"):
        rhesbm.RHESBM(3, half_life=h, labels=z)
    with pytest.raises(TypeError, match="single value"):
        rhesbm.RHESBM(half_life=h, labels={v: [z[v]] for v in z}).fit(ev, periods)
    with pytest.raises(ValueError, match="n_jobs must be a whole number"):
        rhesbm.analyze(ev, periods, half_lives=["1mo"], n_jobs=None)
    with pytest.raises(ValueError, match="algorithms"):
        rhesbm.analyze(ev, periods, half_lives=["1mo"], algorithms=None)
    with pytest.raises(TypeError, match="list of event sizes"):
        rhesbm.simulate(sizes=3)
    assert rhesbm.RHEM(half_life=h).fit(ev, periods).warnings_ == []


# --- checks added after the review of 2026-12-27 -----------------------------------------------------------------

def test_labels_from_pandas(run):
    pd = pytest.importorskip("pandas")
    ev, z, periods, res = run
    table = pd.DataFrame({"id": sorted(z), "block": [z[v] for v in sorted(z)]})
    by_dict = rhesbm.RHESBM(half_life="1mo", labels=z).fit(ev, periods)
    by_table = rhesbm.RHESBM(half_life="1mo", labels=table.set_index("id")["block"]).fit(ev, periods)
    assert np.array_equal(by_dict.loglik_, by_table.loglik_)
    for row_numbers in (table["block"], table.iloc[1:]["block"]):
        with pytest.raises(TypeError, match="indexed by row number"):
            rhesbm.RHESBM(half_life="1mo", labels=row_numbers)


def test_blocks_table_with_node_table_columns_named_node_and_block():
    pd = pytest.importorskip("pandas")
    ev0, z = rhesbm.simulate(n_nodes=40, n_events=1200, K=2, n_days=240, seed=3)
    rows = [(str(ev0.times[i]), ev0.event(i)[1]) for i in range(len(ev0))]
    table = pd.DataFrame({"id": list(range(40)), "block": [f"T{z[v]}" for v in range(40)],
                          "node": [f"name{v}" for v in range(40)], "attr_node": [f"other{v}" for v in range(40)],
                          "region": [v % 3 for v in range(40)]})
    ev = rhesbm.read_events(rows, nodes=table)
    r = rhesbm.analyze(ev, ev.periods("30d", burn_in=2), half_lives=["1mo"], algorithms="two_step", K_max=3,
                       verbose=False)
    df = r.to_dataframe("blocks")
    assert list(df.columns) == ["node", "block", "attr_block", "attr_attr_node", "attr_node", "region"]
    assert list(df["attr_attr_node"]) == [f"name{v}" for v in df["node"]]
    assert list(df["attr_node"]) == [f"other{v}" for v in df["node"]]
    assert list(df["region"]) == [v % 3 for v in df["node"]]
    assert df["block"].isin(range(-1, 3)).all()


def test_K_cannot_exceed_the_nodes(run):
    ev, z, periods, res = run
    with pytest.raises(ValueError, match="nodes available at the start of the test period"):
        rhesbm.RHESBM(len(ev.nodes) + 1, half_life="1mo").fit(ev, periods)


def test_required_half_life_in_the_signature():
    import inspect
    assert repr(inspect.signature(rhesbm.RHESBM).parameters["half_life"].default) == "<required>"


def test_simulate_size_probabilities():
    ev, _ = rhesbm.simulate(n_nodes=30, n_events=200, K=2, n_days=50, sizes=(2, 3, 4), size_probs=(0.33333,) * 3,
                            seed=1)
    assert len(ev) == 200
    with pytest.raises(ValueError, match="sizes is empty"):
        rhesbm.simulate(sizes=(), size_probs=())
