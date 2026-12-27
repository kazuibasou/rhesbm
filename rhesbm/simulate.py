"""Synthetic events from the RHE-SBM, as in Section 3.1 of the paper.

The times and the sizes of the events are fixed first: the events are placed in order on `n_days` days, equally
many per day, and their sizes are drawn independently. Then the node set of each event is drawn, by rejection
sampling, from the choice probability of the model with blocks, pair recency, and log degree (the other history
statistics have coefficient zero; in particular, the data have no triadic closure).
"""

from __future__ import annotations

from math import lgamma

import numpy as np
from scipy.special import logsumexp

from .events import MS_PER_DAY, Events, check_int, duration_ms, to_ms


def _log_binom(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -np.inf
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def _assign_blocks(n: int, K: int, rng) -> np.ndarray:
    counts = np.full(K, n // K)
    counts[: n - counts.sum()] += 1
    z = np.repeat(np.arange(K), counts)
    rng.shuffle(z)
    return z


def _compositions(s: int, limits):
    """Block compositions (c_1, ..., c_K) with sum s and c_k <= limits[k], in lexicographic order."""
    K = len(limits)

    def rec(k, remaining):
        if k == K - 1:
            if remaining <= limits[k]:
                yield (remaining,)
            return
        for ck in range(min(limits[k], remaining) + 1):
            for rest in rec(k + 1, remaining - ck):
                yield (ck,) + rest

    yield from rec(0, s)


def _proposal_table(z, s: int, B):
    """Compositions of size s and their probabilities, proportional to the number of node sets with that
    composition times exp(block term) (computed as in the paper's code)."""
    K = B.shape[0]
    block_sizes = np.bincount(z, minlength=K)
    b = B[np.triu_indices(K)]
    pidx = np.zeros((K, K), dtype=int)
    p = 0
    for k in range(K):
        for l in range(k, K):
            pidx[k, l] = pidx[l, k] = p
            p += 1
    comps, logw = [], []
    for c in _compositions(s, block_sizes):
        logn = sum(_log_binom(block_sizes[k], c[k]) for k in range(K))
        phi = np.zeros(len(b))
        for k in range(K):
            if c[k] >= 2:
                phi[pidx[k, k]] += c[k] * (c[k] - 1) // 2
            for l in range(k + 1, K):
                if c[k] > 0 and c[l] > 0:
                    phi[pidx[k, l]] += c[k] * c[l]
        phi = phi / (s * (s - 1) // 2)
        comps.append(np.array(c, dtype=int))
        logw.append(logn + np.float64(0.0) + float(phi @ b))
    logw = np.array(logw)
    probs = np.exp(logw - logsumexp(logw))
    probs /= probs.sum()
    return comps, probs


def simulate(n_nodes: int = 300, n_events: int = 10_000, K: int = 4, *, B_in: float = 1.5, B_out: float = -0.5,
             n_days: int = 2000, sizes=(2, 3, 4, 5), size_probs=(0.50, 0.25, 0.15, 0.10),
             pair_recency: float = 2.0, log_degree: float = 1.5, half_life="1y", start="2000-01-01",
             seed: int = 42) -> tuple[Events, dict]:
    """Draw synthetic events from the RHE-SBM; the defaults are the setting with blocks of the paper.

    The n_nodes nodes are divided at random into K blocks of (nearly) equal size, with B[k, k] = B_in and
    B[k, l] = B_out; K = 1 gives data without blocks. The events are placed in order on n_days days from `start`, and the coefficients of pair
    recency and log degree are given per unit of each statistic, with the half-life `half_life`. All nodes are
    available from the start.

    Returns (events, true_blocks), where true_blocks is {node: block}; the nodes are 0, ..., n_nodes - 1.
    The node sets are drawn by rejection sampling, which can be slow when K is close to n_nodes or when the
    coefficients are large.
    """
    n_nodes = check_int(n_nodes, "n_nodes", 2)
    n_events = check_int(n_events, "n_events", 1)
    K = check_int(K, "K", 1)
    n_days = check_int(n_days, "n_days", 1)
    seed = check_int(seed, "seed", 0)
    if K > n_nodes:
        raise ValueError(f"K must be at most n_nodes = {n_nodes}: {K}")
    if isinstance(sizes, (int, np.integer, str)):
        raise TypeError(f"sizes must be a list of event sizes, such as (2, 3): {sizes!r}")
    sizes = [check_int(s, "each of sizes", 2) for s in sizes]
    if not sizes:
        raise ValueError("sizes is empty; give at least one event size, such as (2, 3)")
    if max(sizes) > n_nodes:
        raise ValueError(f"sizes must be at most n_nodes = {n_nodes}: {max(sizes)}")
    probs = np.asarray(size_probs, dtype=float)
    if probs.shape != (len(sizes),) or np.any(probs < 0) or not np.isclose(probs.sum(), 1.0):
        raise ValueError(f"size_probs must give one probability for each of sizes, summing to one: {size_probs!r}")
    rng = np.random.default_rng(seed)
    if int(K) == 1:            # no blocks (the paper's setting without blocks)
        z = np.zeros(int(n_nodes), dtype=int)
        B = np.zeros((1, 1))
    else:
        z = _assign_blocks(int(n_nodes), int(K), rng)
        B = np.full((K, K), float(B_out))
        np.fill_diagonal(B, float(B_in))
    days = (np.arange(n_events) * int(n_days) // int(n_events)).astype(int)
    sz = rng.choice(np.asarray(sizes), size=int(n_events), p=probs / probs.sum())
    events = _draw_events(z, B, days, sz, rng, float(pair_recency), float(log_degree),
                          None if half_life is None else duration_ms(half_life, "half_life"))
    t0 = to_ms(start)
    times = np.array([t0 + int(d) * MS_PER_DAY for d in days], dtype=np.int64)
    ptr = np.zeros(len(events) + 1, dtype=np.int64)
    np.cumsum([len(e) for e in events], out=ptr[1:])
    members = np.concatenate(events).astype(np.int64)
    ev = Events(list(range(int(n_nodes))), times, ptr, members, np.full(int(n_nodes), t0, dtype=np.int64))
    return ev, {v: int(z[v]) for v in range(int(n_nodes))}


def _draw_events(z, B, days, sizes, rng, beta_rec, beta_deg, half_life_ms):
    """Rejection sampling of the node sets, given the days and the sizes (the paper's generator).

    The statistics of a candidate come from the events of the earlier days. A candidate is proposed with
    probability proportional to exp(block term) and accepted with probability exp(beta' x - bound), where the
    bound is the largest value of beta' x on that day.
    """
    n = len(z)
    members = [np.flatnonzero(z == k) for k in range(B.shape[0])]
    tables = {int(s): _proposal_table(z, int(s), B) for s in np.unique(sizes)}
    year = 365.25 * MS_PER_DAY
    hoy = None if half_life_ms is None else half_life_ms / year

    def weight(delta):
        return 1.0 if hoy is None else float(2.0 ** (-(delta / year) / hoy))

    last_pair = {}
    deg_val = np.zeros(n)
    deg_last = np.zeros(n, dtype=np.int64)
    events, pending, cur, now = [], [], None, 0
    for d, s in zip(days.tolist(), sizes.tolist()):
        if d != cur:
            for e in pending:                       # the previous day's events enter the history at their time
                for a in range(len(e)):
                    for b in range(a + 1, len(e)):
                        last_pair[(int(e[a]), int(e[b]))] = now
                for v in e:
                    cur_v = (deg_val[v] * weight(now - deg_last[v]) if deg_last[v] >= 0 and deg_val[v] > 0
                             else 0.0) + 1.0
                    deg_val[v] = cur_v
                    deg_last[v] = now
            pending = []
            now = int(d) * MS_PER_DAY
            cur = d
            logdeg_now = np.array([np.log1p(deg_val[v] * weight(now - deg_last[v])) if deg_val[v] > 0 else 0.0
                                   for v in range(n)])
            bound = max(beta_rec, 0.0) * 1.0 + max(beta_deg, 0.0) * float(logdeg_now.max())
        comps, probs = tables[s]
        while True:
            c = comps[rng.choice(len(comps), p=probs)]
            nodes = np.sort(np.concatenate([rng.choice(members[k], size=c[k], replace=False)
                                            for k in range(len(members)) if c[k] > 0]).astype(int))
            acc = 0.0
            for a in range(s):
                for b in range(a + 1, s):
                    t = last_pair.get((int(nodes[a]), int(nodes[b])))
                    if t is not None:
                        acc += weight(now - t)
            rec = acc / (s * (s - 1) // 2)
            deg = float(np.mean([logdeg_now[v] for v in nodes]))
            log_acc = beta_rec * rec + beta_deg * deg - bound
            if rng.random() < np.exp(log_acc):
                break
        pending.append(nodes)
        events.append(nodes)
    return events

