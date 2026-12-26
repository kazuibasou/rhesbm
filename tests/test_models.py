import numpy as np
import pytest

import rhesbm
from rhesbm.models import (Design, _hessian, _icm_sweep, _lse_rows, _loglik_rows, _nll_grad, fit_from_labels,
                           matrix_from_b, newton, ridge_vector, spectral_labels)
from rhesbm.statistics import HistoryStatistics, derive_rng, sample_choice_sets


@pytest.fixture(scope="module")
def small():
    ev, z = rhesbm.simulate(n_nodes=40, n_events=600, K=3, n_days=200, seed=5)
    cs = sample_choice_sets(ev, np.arange(200, 600), 6, derive_rng(1, 1))
    st = HistoryStatistics(ev, [cs]).for_half_life(30 * 86_400_000)[0]
    return ev, np.array([z[v] for v in ev.nodes]), cs, st


def test_sparse_features_equal_the_composition_formula(small):
    ev, z, cs, st = small
    K = 3
    d = Design(cs, st, z, K)
    B = matrix_from_b(np.arange(6.0) / 7 - 0.3, K)
    b = B[np.triu_indices(K)]
    S = d.scores(np.concatenate([b, np.zeros(9)]))
    for k in range(0, len(cs), 37):
        for j, nodes in enumerate(cs.members(k)):
            c = np.bincount(z[nodes], minlength=K).astype(float)
            s = len(nodes)
            assert np.isclose(S[k, j], (c @ B @ c - c @ np.diag(B)) / (s * (s - 1)), rtol=1e-13)


def test_gradient_and_hessian_by_finite_differences(small):
    ev, z, cs, st = small
    d = Design(cs, st, z, 3)
    ridge = ridge_vector(3, 9)
    coef = np.random.default_rng(0).normal(scale=0.1, size=d.D)
    g = np.empty(d.D)
    f0 = _nll_grad(d.fptr, d.fidx, d.fval, d.stats, coef, d.P, ridge, g)
    H = np.empty((d.D, d.D))
    _hessian(d.fptr, d.fidx, d.fval, d.stats, coef, d.P, ridge, H, np.empty((1, 1)), False)
    eps = 1e-6
    for p in range(d.D):
        e = np.zeros(d.D)
        e[p] = eps
        g1, g2 = np.empty(d.D), np.empty(d.D)
        f1 = _nll_grad(d.fptr, d.fidx, d.fval, d.stats, coef + e, d.P, ridge, g1)
        f2 = _nll_grad(d.fptr, d.fidx, d.fval, d.stats, coef - e, d.P, ridge, g2)
        assert np.isclose((f1 - f2) / (2 * eps), g[p], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose((g1 - g2) / (2 * eps), H[:, p], rtol=1e-4, atol=1e-5)
    assert np.allclose(H, H.T)
    del f0


def test_newton_converges(small):
    ev, z, cs, st = small
    d = Design(cs, st, z, 3)
    coef, nll, it, stop = newton(d, ridge_vector(3, 9))
    assert stop == "decrement"
    # the block coefficients average to zero at the maximum (normal prior on b)
    assert abs(coef[:6].mean()) < 1e-6


def test_icm_never_lowers_the_objective(small):
    ev, z, cs, st = small
    zz = derive_rng(0, 0).integers(0, 3, size=ev.n_nodes)
    d = Design(cs, st, zz, 3)
    coef, *_ = newton(d, ridge_vector(3, 9))
    S = d.scores(coef)
    before = _loglik_rows(S)
    L, Pm = np.empty(len(cs)), np.empty_like(S)
    _lse_rows(S, L, Pm)
    nptr, set_of, member_of = cs.node_index(ev.n_nodes)
    order = np.flatnonzero(np.diff(nptr) > 0).astype(np.int64)
    dirty = np.ones(ev.n_nodes, dtype=np.bool_)
    changed = _icm_sweep(zz, S, L, Pm, matrix_from_b(coef[:6], 3), cs.ptr, cs.flat, cs.sizes, cs.J, nptr, set_of,
                         member_of, order, dirty, 1e-9)
    after = _loglik_rows(S)
    assert changed > 0 and after > before
    # the scores kept by the sweep equal the scores recomputed from the new labels
    S2 = Design(cs, st, zz, 3).scores(coef)
    np.testing.assert_allclose(S, S2, atol=1e-10)


def test_joint_estimation_recovers_blocks(small):
    from sklearn.metrics import adjusted_rand_score
    ev, z, cs, st = small
    fit = fit_from_labels(spectral_labels(ev, 200, 3), cs, st, ev.n_nodes, 3, derive_rng(0, 1))
    assert fit.converged
    assert adjusted_rand_score(z, fit.z) > 0.8


def test_joint_estimation_does_not_depend_on_n_jobs(small):
    from rhesbm.models import fit_rhesbm
    ev, z, cs, st = small
    one = fit_rhesbm(ev, cs, st, 200, 3, "joint", seed=4, n_init=4, n_jobs=1)
    many = fit_rhesbm(ev, cs, st, 200, 3, "joint", seed=4, n_init=4, n_jobs=3)
    assert one.all_objectives == many.all_objectives
    assert np.array_equal(one.z, many.z) and np.array_equal(one.coef, many.coef)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "4"])
def test_n_jobs_must_be_a_positive_integer(bad):
    from rhesbm.models import check_n_jobs
    with pytest.raises((ValueError, TypeError)):
        check_n_jobs(bad)
    with pytest.raises((ValueError, TypeError)):
        rhesbm.RHESBM(2, half_life="1d", n_jobs=bad)
