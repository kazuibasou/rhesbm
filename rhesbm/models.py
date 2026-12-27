"""Fitting the RHE-SBM and the RHEM to choice sets.

The predictor of a candidate set e of size s is
    u(e) = C(s, 2)^{-1} sum_{i<j in e} B[z_i, z_j] + beta' x(e),
which is linear in the upper triangle b of B with features phi_kl(e), the fraction of the pairs of e that join
blocks k and l. A set has only a few distinct pairs of blocks, so the features are kept as sparse rows: memory
does not grow with the number of blocks.

Estimation follows Section 2.3 of the paper: the objective is the sampled log-likelihood minus normal priors
(sigma_B = 2.5 on b, sigma_beta = 1000 on beta). Step 1 maximizes it over (b, beta) by Newton's method with
backtracking; Step 2 (joint estimation) updates the labels node by node (ICM).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from scipy.linalg import polar, qr
from threadpoolctl import threadpool_limits

from .events import check_int
from .statistics import derive_rng

PRIOR_SD_BLOCK = 2.5          # sigma_B
RIDGE_BETA = 1e-6             # 1 / sigma_beta^2, sigma_beta = 1000
NEWTON_REL_TOL = 1e-12        # stop when lambda^2 / 2 <= NEWTON_REL_TOL * max(1, |objective|)
NEWTON_MAX_ITER = 100
ARMIJO_C = 1e-4
MAX_HALVINGS = 30
MAX_OUTER = 1000              # alternations of Step 1 and Step 2
MAX_SWEEPS = 20               # sweeps of Step 2 per alternation
TOL = 1e-9                    # relative increase of the objective below which the alternation stops
ICM_MIN_GAIN = 1e-9           # a label changes only if the objective increases by more than this


def n_block_params(K: int) -> int:
    return K * (K + 1) // 2


def matrix_from_b(b, K: int) -> np.ndarray:
    """Symmetric K x K matrix from its upper triangle (row by row, diagonal included)."""
    B = np.zeros((K, K))
    B[np.triu_indices(K)] = np.asarray(b, dtype=float)
    return B + np.triu(B, 1).T


# ---------------------------------------------------------------------------
# Sparse block features
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _pidx(a, b, K):
    return a * (2 * K - a + 1) // 2 + (b - a)


@njit(cache=True, nogil=True)
def _block_features(ptr, flat, sizes, J, z, K):
    T = sizes.shape[0]
    R = T * J
    fptr = np.zeros(R + 1, dtype=np.int64)
    smax = 1
    for k in range(T):
        if sizes[k] > smax:
            smax = sizes[k]
    cnt = np.zeros(K, dtype=np.int64)
    blocks = np.empty(smax, dtype=np.int64)
    for rep in range(2):
        if rep == 1:
            fidx = np.empty(fptr[R], dtype=np.int64)
            fval = np.empty(fptr[R])
        for r in range(R):
            k = r // J
            j = r - k * J
            s = sizes[k]
            base = ptr[k] + j * s
            m = 0
            for a in range(s):
                bl = z[flat[base + a]]
                if cnt[bl] == 0:
                    blocks[m] = bl
                    m += 1
                cnt[bl] += 1
            for x in range(1, m):                 # insertion sort of the distinct blocks
                y = blocks[x]
                w = x - 1
                while w >= 0 and blocks[w] > y:
                    blocks[w + 1] = blocks[w]
                    w -= 1
                blocks[w + 1] = y
            if rep == 0:
                nnz = m * (m - 1) // 2
                for x in range(m):
                    if cnt[blocks[x]] >= 2:
                        nnz += 1
                fptr[r + 1] = fptr[r] + nnz
            else:
                e = fptr[r]
                denom = s * (s - 1) / 2.0
                for x in range(m):
                    a = blocks[x]
                    ca = float(cnt[a])
                    if cnt[a] >= 2:
                        fidx[e] = _pidx(a, a, K)
                        fval[e] = ca * (ca - 1.0) / 2.0 / denom
                        e += 1
                    for y in range(x + 1, m):
                        b = blocks[y]
                        fidx[e] = _pidx(a, b, K)
                        fval[e] = ca * float(cnt[b]) / denom
                        e += 1
            for x in range(m):
                cnt[blocks[x]] = 0
    return fptr, fidx, fval


class Design:
    """The features of a set of choice sets for labels z: sparse block features and the statistics."""

    def __init__(self, cs, stats, z, K: int):
        self.cs, self.K = cs, int(K)
        self.T, self.J = len(cs), cs.J
        self.P = n_block_params(K)
        self.stats = np.ascontiguousarray(stats, dtype=np.float64)
        self.Q = self.stats.shape[2]
        self.z = np.ascontiguousarray(z, dtype=np.int64)
        self.fptr, self.fidx, self.fval = _block_features(cs.ptr, cs.flat, cs.sizes, cs.J, self.z, self.K)

    @property
    def D(self) -> int:
        return self.P + self.Q

    def scores(self, coef) -> np.ndarray:
        out = np.empty((self.T, self.J))
        _scores(self.fptr, self.fidx, self.fval, self.stats, np.asarray(coef, dtype=np.float64), self.P, out)
        return out


@njit(cache=True, nogil=True)
def _scores(fptr, fidx, fval, stats, coef, P, out):
    T, J, Q = stats.shape
    for k in range(T):
        for j in range(J):
            r = k * J + j
            u = 0.0
            for e in range(fptr[r], fptr[r + 1]):
                u += fval[e] * coef[fidx[e]]
            for q in range(Q):
                u += stats[k, j, q] * coef[P + q]
            out[k, j] = u


@njit(cache=True, nogil=True)
def _nll_grad(fptr, fidx, fval, stats, coef, P, ridge, grad):
    T, J, Q = stats.shape
    D = P + Q
    for p in range(D):
        grad[p] = 0.0
    u = np.empty(J)
    nll = 0.0
    for k in range(T):
        mx = -np.inf
        for j in range(J):
            r = k * J + j
            v = 0.0
            for e in range(fptr[r], fptr[r + 1]):
                v += fval[e] * coef[fidx[e]]
            for q in range(Q):
                v += stats[k, j, q] * coef[P + q]
            u[j] = v
            if v > mx:
                mx = v
        ssum = 0.0
        for j in range(J):
            ssum += np.exp(u[j] - mx)
        lse = mx + np.log(ssum)
        nll -= u[0] - lse
        for j in range(J):
            wj = np.exp(u[j] - lse)
            r = k * J + j
            for e in range(fptr[r], fptr[r + 1]):
                grad[fidx[e]] += wj * fval[e]
            for q in range(Q):
                grad[P + q] += wj * stats[k, j, q]
        r = k * J
        for e in range(fptr[r], fptr[r + 1]):
            grad[fidx[e]] -= fval[e]
        for q in range(Q):
            grad[P + q] -= stats[k, 0, q]
    pen = 0.0
    for p in range(D):
        pen += ridge[p] * coef[p] * coef[p]
        grad[p] += ridge[p] * coef[p]
    return nll + 0.5 * pen


@njit(cache=True, nogil=True)
def _hessian(fptr, fidx, fval, stats, coef, P, ridge, H, V, with_scores):
    """H: Hessian of the penalized negative log-likelihood. If with_scores, V accumulates sum_g s_g s_g' of the
    per-event gradients s_g = x_g0 - sum_j w_gj x_gj (without the penalty)."""
    T, J, Q = stats.shape
    D = P + Q
    for a in range(D):
        for b in range(D):
            H[a, b] = 0.0
            if with_scores:
                V[a, b] = 0.0
    u = np.empty(J)
    w = np.empty(J)
    m = np.zeros(D)
    seen = np.zeros(D, dtype=np.bool_)
    touched = np.empty(D, dtype=np.int64)
    for k in range(T):
        mx = -np.inf
        for j in range(J):
            r = k * J + j
            v = 0.0
            for e in range(fptr[r], fptr[r + 1]):
                v += fval[e] * coef[fidx[e]]
            for q in range(Q):
                v += stats[k, j, q] * coef[P + q]
            u[j] = v
            if v > mx:
                mx = v
        ssum = 0.0
        for j in range(J):
            w[j] = np.exp(u[j] - mx)
            ssum += w[j]
        nt = 0
        for j in range(J):
            wj = w[j] / ssum
            r = k * J + j
            lo, hi = fptr[r], fptr[r + 1]
            for e1 in range(lo, hi):
                p1 = fidx[e1]
                v1 = wj * fval[e1]
                for e2 in range(lo, hi):
                    H[p1, fidx[e2]] += v1 * fval[e2]
                for q in range(Q):
                    x = v1 * stats[k, j, q]
                    H[p1, P + q] += x
                    H[P + q, p1] += x
                m[p1] += v1
                if not seen[p1]:
                    seen[p1] = True
                    touched[nt] = p1
                    nt += 1
            for q1 in range(Q):
                v1 = wj * stats[k, j, q1]
                for q2 in range(Q):
                    H[P + q1, P + q2] += v1 * stats[k, j, q2]
                m[P + q1] += v1
        for x in range(nt):
            a = touched[x]
            for y in range(nt):
                H[a, touched[y]] -= m[a] * m[touched[y]]
            for q in range(Q):
                H[a, P + q] -= m[a] * m[P + q]
                H[P + q, a] -= m[P + q] * m[a]
        for q1 in range(Q):
            for q2 in range(Q):
                H[P + q1, P + q2] -= m[P + q1] * m[P + q2]
        if with_scores:
            # s_g = x_g0 - m: add the case row to m with a minus sign, then V += s s'
            r = k * J
            for e in range(fptr[r], fptr[r + 1]):
                p1 = fidx[e]
                m[p1] -= fval[e]
                if not seen[p1]:
                    seen[p1] = True
                    touched[nt] = p1
                    nt += 1
            for q in range(Q):
                m[P + q] -= stats[k, 0, q]
            for x in range(nt):
                a = touched[x]
                for y in range(nt):
                    V[a, touched[y]] += m[a] * m[touched[y]]
                for q in range(Q):
                    V[a, P + q] += m[a] * m[P + q]
                    V[P + q, a] += m[P + q] * m[a]
            for q1 in range(Q):
                for q2 in range(Q):
                    V[P + q1, P + q2] += m[P + q1] * m[P + q2]
        for x in range(nt):
            m[touched[x]] = 0.0
            seen[touched[x]] = False
        for q in range(Q):
            m[P + q] = 0.0
    for p in range(D):
        H[p, p] += ridge[p]


def ridge_vector(K: int, Q: int) -> np.ndarray:
    return np.concatenate([np.full(n_block_params(K), 1.0 / PRIOR_SD_BLOCK ** 2), np.full(Q, RIDGE_BETA)])


def newton(design: Design, ridge, coef0=None):
    """Maximize the penalized sampled log-likelihood over the coefficients for fixed labels.

    Returns (coef, negative objective, number of iterations, reason for stopping). The reason is "decrement"
    when the Newton decrement criterion was met; otherwise the current values are returned (safeguard).
    """
    D = design.D
    coef = np.zeros(D) if coef0 is None else np.array(coef0, dtype=float)
    grad = np.empty(D)
    args = (design.fptr, design.fidx, design.fval, design.stats)
    nll = _nll_grad(*args, coef, design.P, ridge, grad)
    H = np.empty((D, D))
    V = np.empty((1, 1))
    for it in range(NEWTON_MAX_ITER):
        _hessian(*args, coef, design.P, ridge, H, V, False)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return coef, nll, it, "linalg_error"
        dec2 = float(grad @ step)
        if not (np.isfinite(dec2) and dec2 >= 0.0 and np.all(np.isfinite(step))):
            return coef, nll, it, "indefinite"
        if dec2 / 2.0 <= NEWTON_REL_TOL * max(1.0, abs(nll)):
            return coef, nll, it, "decrement"
        t = 1.0
        new_grad = np.empty(D)
        for _ in range(MAX_HALVINGS):
            new_coef = coef - t * step
            new_nll = _nll_grad(*args, new_coef, design.P, ridge, new_grad)
            if new_nll <= nll - ARMIJO_C * t * dec2:
                break
            t *= 0.5
        else:
            return coef, nll, it, "line_search"
        coef, nll, grad = new_coef, new_nll, new_grad
    return coef, nll, NEWTON_MAX_ITER, "max_iter"


def robust_covariance(design: Design, coef, ridge):
    """(H^{-1}, sandwich H^{-1} (sum_g s_g s_g') H^{-1}) at coef, both symmetrized."""
    D = design.D
    H = np.empty((D, D))
    V = np.empty((D, D))
    _hessian(design.fptr, design.fidx, design.fval, design.stats, np.asarray(coef, dtype=float), design.P,
             ridge, H, V, True)
    Hinv = np.linalg.inv(H)
    Hinv = (Hinv + Hinv.T) / 2.0
    robust = Hinv @ V @ Hinv
    return Hinv, (robust + robust.T) / 2.0


# ---------------------------------------------------------------------------
# Step 2: ICM label updates
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _lse_rows(S, L, Pm):
    T, J = S.shape
    for k in range(T):
        mx = S[k, 0]
        for j in range(1, J):
            if S[k, j] > mx:
                mx = S[k, j]
        ssum = 0.0
        for j in range(J):
            ssum += np.exp(S[k, j] - mx)
        L[k] = mx + np.log(ssum)
        for j in range(J):
            Pm[k, j] = np.exp(S[k, j] - L[k])


@njit(cache=True, nogil=True)
def _loglik_rows(S):
    T, J = S.shape
    tot = 0.0
    for k in range(T):
        mx = S[k, 0]
        for j in range(1, J):
            if S[k, j] > mx:
                mx = S[k, j]
        ssum = 0.0
        for j in range(J):
            ssum += np.exp(S[k, j] - mx)
        tot += S[k, 0] - (mx + np.log(ssum))
    return tot


@njit(cache=True, nogil=True)
def _move_delta(z, B, k0, k1, g, j, ptr, flat, s):
    # change of the block term of member (g, j) when one of its nodes moves from block k0 to k1:
    # 2 [(Bc)_k1 - (Bc)_k0 + B_k0k0 - B_k0k1] / (s (s - 1)), with c the composition before the move
    base = ptr[g] + j * s
    diff = 0.0
    for a in range(s):
        zv = z[flat[base + a]]
        diff += B[k1, zv] - B[k0, zv]
    return 2.0 * (diff + B[k0, k0] - B[k0, k1]) / (s * (s - 1))


@njit(cache=True, nogil=True)
def _icm_sweep(z, S, L, Pm, B, ptr, flat, sizes, J, nptr, set_of, member_of, order, dirty, min_gain):
    K = B.shape[0]
    tmp = np.empty(J)
    changed = 0
    for oi in range(order.shape[0]):
        i = order[oi]
        if not dirty[i]:
            continue
        dirty[i] = False
        lo = nptr[i]
        hi = nptr[i + 1]
        if lo == hi:
            continue
        k0 = z[i]
        best_delta = min_gain
        best_k = k0
        for k1 in range(K):
            if k1 == k0:
                continue
            delta = 0.0
            p = lo
            while p < hi:
                g = set_of[p]
                s = sizes[g]
                q = p
                acc = 0.0
                d0 = 0.0
                while q < hi and set_of[q] == g:
                    j = member_of[q]
                    dS = _move_delta(z, B, k0, k1, g, j, ptr, flat, s)
                    acc += Pm[g, j] * np.expm1(dS)
                    if j == 0:
                        d0 = dS
                    q += 1
                if acc > -0.5 and np.isfinite(acc):
                    delta += d0 - np.log1p(acc)
                else:                                   # exact log-sum-exp for this set
                    for jj in range(J):
                        tmp[jj] = S[g, jj]
                    for x in range(p, q):
                        tmp[member_of[x]] += _move_delta(z, B, k0, k1, g, member_of[x], ptr, flat, s)
                    mx = tmp[0]
                    for jj in range(1, J):
                        if tmp[jj] > mx:
                            mx = tmp[jj]
                    ssum = 0.0
                    for jj in range(J):
                        ssum += np.exp(tmp[jj] - mx)
                    delta += (tmp[0] - (mx + np.log(ssum))) - (S[g, 0] - L[g])
                p = q
            if delta > best_delta:
                best_delta = delta
                best_k = k1
        if best_k != k0:
            p = lo
            while p < hi:
                g = set_of[p]
                s = sizes[g]
                q = p
                while q < hi and set_of[q] == g:
                    j = member_of[q]
                    S[g, j] += _move_delta(z, B, k0, best_k, g, j, ptr, flat, s)
                    q += 1
                mx = S[g, 0]
                for jj in range(1, J):
                    if S[g, jj] > mx:
                        mx = S[g, jj]
                ssum = 0.0
                for jj in range(J):
                    ssum += np.exp(S[g, jj] - mx)
                L[g] = mx + np.log(ssum)
                for jj in range(J):
                    Pm[g, jj] = np.exp(S[g, jj] - L[g])
                for x in range(ptr[g], ptr[g] + J * s):
                    dirty[flat[x]] = True
                p = q
            dirty[i] = False
            z[i] = best_k
            changed += 1
    return changed


class Fit:
    """A fitted model: labels z, block matrix B, statistic coefficients beta, and the fitting record."""

    def __init__(self, z, K, coef, P, objective, converged, n_outer, newton_stops, init):
        self.z = np.asarray(z, dtype=np.int64)
        self.K = int(K)
        self.coef = np.asarray(coef, dtype=float)
        self.b = self.coef[:P]
        self.beta = self.coef[P:]
        self.B = matrix_from_b(self.b, self.K)
        self.objective = float(objective)
        self.converged = bool(converged)
        self.n_outer = int(n_outer)
        self.newton_stops = dict(newton_stops)
        self.init = init


def fit_from_labels(z0, cs, stats, n: int, K: int, rng, node_index=None, max_outer: int = MAX_OUTER,
                    max_sweeps: int = MAX_SWEEPS, init: str = "") -> Fit:
    """Alternate Step 1 (Newton) and Step 2 (ICM sweeps) from the labels z0.

    The sweeps visit, in a new random order each time, the nodes that appear in the choice sets.
    """
    z = np.array(z0, dtype=np.int64)
    Q = stats.shape[2]
    ridge = ridge_vector(K, Q)
    P = n_block_params(K)
    if node_index is None and max_sweeps > 0:
        node_index = cs.node_index(n)
    if max_sweeps > 0:
        nptr, set_of, member_of = node_index
        active = np.flatnonzero(np.diff(nptr) > 0).astype(np.int64)
        dirty = np.ones(n, dtype=np.bool_)
    coef = None
    prev_obj = -np.inf
    converged = False
    stops = {}
    obj = -np.inf
    for outer in range(max_outer):
        design = Design(cs, stats, z, K)
        coef, nll, nit, stop = newton(design, ridge, coef)
        stops[stop] = stops.get(stop, 0) + 1
        penalty = 0.5 * float((ridge * coef) @ coef)
        S = design.scores(coef)
        B = matrix_from_b(coef[:P], K)
        del design
        changed_total = 0
        if max_sweeps > 0:
            L = np.empty(len(cs))
            Pm = np.empty_like(S)
            _lse_rows(S, L, Pm)
            dirty[:] = True
            for _ in range(max_sweeps):
                order = active[rng.permutation(len(active))]
                changed = _icm_sweep(z, S, L, Pm, B, cs.ptr, cs.flat, cs.sizes, cs.J, nptr, set_of, member_of,
                                     np.ascontiguousarray(order), dirty, ICM_MIN_GAIN)
                changed_total += changed
                if changed == 0:
                    break
        obj = _loglik_rows(S) - penalty
        if changed_total == 0 and obj - prev_obj < TOL * max(1.0, abs(prev_obj)):
            converged = True
            break
        prev_obj = obj
    return Fit(z, K, coef, P, obj, converged, outer + 1, stops, init)


# ---------------------------------------------------------------------------
# Spectral initialization and the two algorithms
# ---------------------------------------------------------------------------

def spectral_labels(events, n_events: int, K: int) -> np.ndarray:
    """Labels from the spectral clustering of the co-occurrences in the first `n_events` events
    (Damle, Minden & Ying 2019): the clique expansion with weight 1/(s-1) per event, the top K eigenvectors of
    D^{-1/2} W D^{-1/2}, column-pivoted QR, and the orthogonal factor of the polar decomposition. Nodes without
    co-occurrences are put in block 0."""
    n = events.n_nodes
    # the eigenvectors do not depend on K: keep those of the last two periods on the events
    cache = events.__dict__.setdefault("_spectral_cache", {})
    if int(n_events) not in cache:
        W = np.zeros((n, n))
        _clique_expansion(events._ptr, events._members, int(n_events), W)
        d = W.sum(axis=1)
        isolated = d == 0
        d[isolated] = 1.0
        inv_sqrt = 1.0 / np.sqrt(d)
        A = inv_sqrt[:, None] * W * inv_sqrt[None, :]
        del W
        _, vecs = np.linalg.eigh(A)
        while len(cache) >= 2:
            cache.pop(next(iter(cache)))
        cache[int(n_events)] = (vecs, isolated)
    vecs, isolated = cache[int(n_events)]
    U = vecs[:, -K:]
    _, _, piv = qr(U.T, pivoting=True)
    O, _ = polar(U.T[:, piv[:K]])
    z = np.argmax(np.abs(O.T @ U.T), axis=0)
    z[isolated] = 0
    return z.astype(np.int64)


@njit(cache=True, nogil=True)
def _clique_expansion(eptr, emem, n_events, W):
    for e in range(n_events):
        s = eptr[e + 1] - eptr[e]
        if s < 2:
            continue
        w = 1.0 / (s - 1)
        for a in range(s):
            va = emem[eptr[e] + a]
            for b in range(a + 1, s):
                vb = emem[eptr[e] + b]
                W[va, vb] += w
                W[vb, va] += w


def check_n_jobs(n_jobs) -> int:
    """n_jobs as a positive integer."""
    return check_int(n_jobs, "n_jobs", 1)


def _fit_init(args):
    """One initialization of joint estimation, with one BLAS and OpenMP thread.

    The limit is set in each thread, as OpenMP builds of OpenBLAS follow the setting of the calling thread, and
    also around all the initializations in fit_rhesbm(), as other builds keep one setting for the whole process.
    """
    name, z0, rng, cs, stats, n, K, node_index = args
    with threadpool_limits(limits=1):
        return fit_from_labels(z0, cs, stats, n, K, rng, node_index=node_index, init=name)


def fit_rhesbm(events, cs, stats, n_events_before: int, K: int, algorithm: str, seed: int, n_init: int = 10,
               node_index=None, model_id: int = 0, n_jobs: int = 1) -> Fit:
    """Fit one value of K with one algorithm, with the initializations and random streams of the paper.

    cs, stats: the choice sets to fit and their statistics. n_events_before: the number of events before the
    end of the fitted period (the spectral initialization uses them, burn-in included).
    K = 1 gives the RHEM. Two-step estimation fixes the spectral labels and runs Step 1 once. Joint estimation
    starts from the spectral labels and from n_init - 1 uniformly random labelings and keeps the best objective;
    n_jobs initializations run at a time in threads, with the same results for any n_jobs.
    """
    n = events.n_nodes
    if K == 1:
        # with one block no label can change, so Step 2 is skipped (the alternation stops at its second pass,
        # as when the sweeps run)
        return fit_from_labels(np.zeros(n, dtype=np.int64), cs, stats, n, 1, derive_rng(seed, 10, 1, 10),
                               max_sweeps=0, init="fixed")
    if algorithm == "two_step":
        z0 = spectral_labels(events, n_events_before, K)
        fit = fit_from_labels(z0, cs, stats, n, K, derive_rng(seed, 10, K, model_id), max_outer=1, max_sweeps=0,
                              init="two_step")
        fit.converged = True
        return fit
    if algorithm != "joint":
        raise ValueError(f"algorithm must be 'joint' or 'two_step': {algorithm!r}")
    if node_index is None:
        node_index = cs.node_index(n)
    inits = [("spectral", spectral_labels(events, n_events_before, K), derive_rng(seed, 10, K, model_id))]
    for r in range(int(n_init) - 1):
        inits.append((f"random{r}", derive_rng(seed, 11, K, model_id, r).integers(0, K, size=n),
                      derive_rng(seed, 12, K, model_id, r)))
    n_jobs = min(check_n_jobs(n_jobs), len(inits))
    args = [(name, z0, rng, cs, stats, n, K, node_index) for name, z0, rng in inits]
    with threadpool_limits(limits=1):
        if n_jobs == 1:
            fits = [_fit_init(a) for a in args]
        else:
            with ThreadPoolExecutor(max_workers=n_jobs) as ex:
                fits = list(ex.map(_fit_init, args))      # in the order of the initializations
    best = fits[0]
    for f in fits[1:]:
        if f.objective > best.objective:
            best = f
    best.all_objectives = [f.objective for f in fits]
    return best


# ---------------------------------------------------------------------------
# Held-out log-likelihood
# ---------------------------------------------------------------------------

def heldout_loglik(fit: Fit, cs, stats) -> np.ndarray:
    """Held-out log-likelihood of each choice set: u(observed) - log sum_j exp u(member j)."""
    design = Design(cs, stats, fit.z, fit.K)
    S = design.scores(fit.coef)
    mx = S.max(axis=1)
    return S[:, 0] - (mx + np.log(np.exp(S - mx[:, None]).sum(axis=1)))
