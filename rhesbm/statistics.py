"""Choice sets (nested case-control sampling) and the nine history statistics of the paper.

For each event to be fitted or evaluated, a choice set holds the observed node set (row 0) and q controls,
sets of the same size drawn uniformly at random without replacement from the nodes available at the time of
the event. The statistics of every member are computed from the events before the event; events with the same
time stamp do not enter each other's history.
"""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np
from numba import njit, types
from numba.typed import Dict

Statistic = namedtuple("Statistic", "name label category decayed")

# The nine statistics of Table 1 of the paper, in its order. The six that are sums over subsets enter the models
# as sign(y) log(1 + |y|); the three decayed ones enter as they are.
STATISTICS = (
    Statistic("set_repetition", "Set repetition", "repetition", True),
    Statistic("subset_repetition_2", "Subset repetition, order 2", "repetition", False),
    Statistic("subset_repetition_3", "Subset repetition, order 3", "repetition", False),
    Statistic("pair_recency", "Pair recency", "repetition", True),
    Statistic("subset_repetition_1", "Subset repetition, order 1", "activity", False),
    Statistic("log_degree", "Log degree", "activity", True),
    Statistic("triadic_closure", "Triadic closure", "structure", False),
    Statistic("degree_assortativity_1", "Degree assortativity, order 1", "structure", False),
    Statistic("degree_assortativity_2", "Degree assortativity, order 2", "structure", False),
)
STATISTIC_NAMES = tuple(s.name for s in STATISTICS)
_SUM_COLUMNS = (1, 2, 4, 6, 7, 8)      # columns of the sums (computed by the pass without decay)
_DECAYED_COLUMNS = (0, 3, 5)           # set repetition, pair recency, log degree

_PAIR_SHIFT = np.int64(1) << np.int64(32)
_TRIPLE_LIMIT = 1 << 21


def derive_rng(seed: int, *ids: int) -> np.random.Generator:
    """A random number generator determined by the seed and a sequence of identifiers (as in the paper's code)."""
    ss = np.random.SeedSequence(entropy=int(seed), spawn_key=tuple(int(i) for i in ids))
    return np.random.default_rng(ss)


# ---------------------------------------------------------------------------
# Choice sets
# ---------------------------------------------------------------------------

class ChoiceSets:
    """Choice sets of events: member j of the set of event k is `members(k)[j]` (row 0 is the observed set).

    The members of all sets are stored in one flat array; the set of event k occupies J * sizes[k] entries
    from ptr[k], one member after another, each member sorted.
    """

    def __init__(self, event_idx, sizes, ptr, flat, J):
        self.event_idx = np.ascontiguousarray(event_idx, dtype=np.int64)
        self.sizes = np.ascontiguousarray(sizes, dtype=np.int64)
        self.ptr = np.ascontiguousarray(ptr, dtype=np.int64)
        self.flat = np.ascontiguousarray(flat, dtype=np.int64)
        self.J = int(J)

    def __len__(self) -> int:
        return len(self.event_idx)

    def members(self, k: int) -> np.ndarray:
        s = self.sizes[k]
        return self.flat[self.ptr[k]:self.ptr[k] + self.J * s].reshape(self.J, s)

    def take(self, lo: int, hi: int) -> "ChoiceSets":
        """The choice sets k with lo <= k < hi (a contiguous range, as the sets are in the order of time)."""
        base = self.ptr[lo]
        return ChoiceSets(self.event_idx[lo:hi], self.sizes[lo:hi], self.ptr[lo:hi + 1] - base,
                          self.flat[base:self.ptr[hi]], self.J)

    def node_index(self, n: int):
        """CSR index from each node to the (set, member) pairs in which it appears, in the order of the sets."""
        return _node_index(self.ptr, self.flat, self.sizes, self.J, n)


def sample_controls(case, pool: int, q: int, rng: np.random.Generator) -> np.ndarray:
    """q controls of the size of `case`, drawn uniformly without replacement among the sets of nodes
    0..pool-1 other than the case (with replacement only if fewer than q such sets exist)."""
    s = len(case)
    if pool <= s:
        raise ValueError(f"only {pool} nodes are available for an event of {s} nodes; no control can be drawn")
    case_key = frozenset(int(v) for v in case)
    distinct = math.comb(pool, s) - 1 >= q
    seen = {case_key}
    out = np.empty((q, s), dtype=np.int64)
    i = 0
    while i < q:
        cand = rng.choice(pool, size=s, replace=False)
        key = frozenset(int(v) for v in cand)
        if key == case_key or (distinct and key in seen):
            continue
        seen.add(key)
        out[i] = np.sort(cand)
        i += 1
    return out


def sample_choice_sets(events, event_idx, q: int, rng: np.random.Generator) -> ChoiceSets:
    """Choice sets for the events `event_idx` (in increasing order), drawing the controls in that order."""
    event_idx = np.asarray(event_idx, dtype=np.int64)
    J = q + 1
    sizes = events.sizes[event_idx]
    ptr = np.zeros(len(event_idx) + 1, dtype=np.int64)
    np.cumsum(J * sizes, out=ptr[1:])
    flat = np.empty(int(ptr[-1]), dtype=np.int64)
    for k, i in enumerate(event_idx):
        case = events._members[events._ptr[i]:events._ptr[i + 1]]
        s = len(case)
        block = flat[ptr[k]:ptr[k + 1]].reshape(J, s)
        block[0] = case
        block[1:] = sample_controls(case, int(events._n_available[i]), q, rng)
    return ChoiceSets(event_idx, sizes, ptr, flat, J)


@njit(cache=True)
def _node_index(ptr, flat, sizes, J, n):
    counts = np.zeros(n + 1, dtype=np.int64)
    for k in range(len(sizes)):
        for x in range(ptr[k], ptr[k + 1]):
            counts[flat[x] + 1] += 1
    indptr = np.cumsum(counts)
    fill = indptr[:-1].copy()
    set_of = np.empty(indptr[-1], dtype=np.int64)
    member_of = np.empty(indptr[-1], dtype=np.int64)
    for k in range(len(sizes)):
        s = sizes[k]
        for j in range(J):
            base = ptr[k] + j * s
            for a in range(s):
                v = flat[base + a]
                set_of[fill[v]] = k
                member_of[fill[v]] = j
                fill[v] += 1
    return indptr, set_of, member_of


# ---------------------------------------------------------------------------
# Statistics without decay (the six sums)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _sum_stats_one(nodes, C, d, triples, pairs3, out):
    s = nodes.shape[0]
    # subset repetition of order 1: sum of node degrees
    acc = 0
    for a in range(s):
        acc += d[nodes[a]]
    out[2] = float(acc)
    # subset repetition of order 2: sum of pair degrees
    acc = 0
    for a in range(s):
        for b in range(a + 1, s):
            acc += C[nodes[a], nodes[b]]
    out[0] = float(acc)
    # subset repetition of order 3: sum of triple degrees (pairs without a recorded triple add nothing)
    acc3 = 0.0
    for a in range(s):
        for b in range(a + 1, s):
            if (nodes[a] * _PAIR_SHIFT + nodes[b]) not in pairs3:
                continue
            for c in range(b + 1, s):
                key = (nodes[a] << 42) + (nodes[b] << 21) + nodes[c]
                if key in triples:
                    acc3 += float(triples[key])
    out[1] = acc3
    # triadic closure: sum over pairs {i, j} and third nodes v of min(C[i, v], C[j, v])
    n = C.shape[0]
    accf = 0.0
    for a in range(s):
        ra = nodes[a]
        for b in range(a + 1, s):
            rb = nodes[b]
            tot = 0
            for v in range(n):
                x = C[ra, v]
                y = C[rb, v]
                tot += x if x < y else y
            accf += float(tot)
    out[3] = accf
    # degree assortativity of order 1: minus the sum of |d_i - d_j| over pairs
    acc = 0
    for a in range(s):
        for b in range(a + 1, s):
            acc += abs(d[nodes[a]] - d[nodes[b]])
    out[4] = -float(acc)
    # degree assortativity of order 2: minus the sum of |C(A') - C(A'')| over pairs of pairs
    p = s * (s - 1) // 2
    if p < 2:
        out[5] = 0.0
    else:
        vals = np.empty(p, dtype=np.int64)
        k = 0
        for a in range(s):
            for b in range(a + 1, s):
                vals[k] = C[nodes[a], nodes[b]]
                k += 1
        vals = np.sort(vals)
        acc = 0
        for q in range(p):
            acc += vals[q] * (2 * q - (p - 1))
        out[5] = -float(acc)


@njit(cache=True)
def _sum_stats_pass(times, eptr, emem, n, task_event, task_ptr, task_size, task_flat, J, out):
    C = np.zeros((n, n), dtype=np.int32)
    d = np.zeros(n, dtype=np.int64)
    triples = Dict.empty(key_type=types.int64, value_type=types.int64)
    pairs3 = Dict.empty(key_type=types.int64, value_type=types.int64)
    M = times.shape[0]
    T = task_event.shape[0]
    k = 0
    i = 0
    while i < M:
        j = i
        while j < M and times[j] == times[i]:
            j += 1
        while k < T and task_event[k] < j:
            s = task_size[k]
            for jj in range(J):
                base = task_ptr[k] + jj * s
                _sum_stats_one(task_flat[base:base + s], C, d, triples, pairs3, out[k, jj])
            k += 1
        for e in range(i, j):
            vs = emem[eptr[e]:eptr[e + 1]]
            s = vs.shape[0]
            for a in range(s):
                d[vs[a]] += 1
                for b in range(a + 1, s):
                    C[vs[a], vs[b]] += 1
                    C[vs[b], vs[a]] += 1
            if s >= 3:
                for a in range(s):
                    for b in range(a + 1, s):
                        pairs3[vs[a] * _PAIR_SHIFT + vs[b]] = 1
                        for c in range(b + 1, s):
                            key = (vs[a] << 42) + (vs[b] << 21) + vs[c]
                            if key in triples:
                                triples[key] = triples[key] + 1
                            else:
                                triples[key] = 1
        i = j
    return k


# ---------------------------------------------------------------------------
# Decayed statistics (set repetition, pair recency, log degree)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _weight(delta, year, hoy, two):
    # 2^(-(delta / Y) / (H / Y)), Y = 365.25 * (time step): the same floating-point operations as the paper's code.
    # The base is passed at run time (two = 2.0); a constant base lets the compiler replace pow by exp2, which
    # differs from Python's 2.0 ** x in the last bit for some x.
    return two ** (-(delta / year) / hoy)


@njit(cache=True)
def _pairwise_block(a, start, n):
    # numpy's pairwise summation for up to 128 values (the order in which np.mean adds them)
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[start + i]
        return res
    r0 = a[start]
    r1 = a[start + 1]
    r2 = a[start + 2]
    r3 = a[start + 3]
    r4 = a[start + 4]
    r5 = a[start + 5]
    r6 = a[start + 6]
    r7 = a[start + 7]
    i = 8
    lim = n - (n % 8)
    while i < lim:
        r0 += a[start + i]
        r1 += a[start + i + 1]
        r2 += a[start + i + 2]
        r3 += a[start + i + 3]
        r4 += a[start + i + 4]
        r5 += a[start + i + 5]
        r6 += a[start + i + 6]
        r7 += a[start + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[start + i]
        i += 1
    return res


@njit(cache=True)
def _pairwise_sum(a, start, n):
    # numpy's pairwise summation: above 128 values, split in halves (rounded down to a multiple of 8) and add the
    # two sums. Written with an explicit tree instead of recursion (numba cannot reliably cache recursive functions).
    if n <= 128:
        return _pairwise_block(a, start, n)
    size = 64 + n // 4
    starts = np.empty(size, dtype=np.int64)
    lens = np.empty(size, dtype=np.int64)
    left = np.full(size, -1, dtype=np.int64)
    right = np.full(size, -1, dtype=np.int64)
    starts[0] = start
    lens[0] = n
    m = 1
    k = 0
    while k < m:
        if lens[k] > 128:
            n2 = lens[k] // 2
            n2 -= n2 % 8
            starts[m] = starts[k]
            lens[m] = n2
            starts[m + 1] = starts[k] + n2
            lens[m + 1] = lens[k] - n2
            left[k] = m
            right[k] = m + 1
            m += 2
        k += 1
    val = np.empty(m)
    for k in range(m - 1, -1, -1):
        if left[k] < 0:
            val[k] = _pairwise_block(a, starts[k], lens[k])
        else:
            val[k] = val[left[k]] + val[right[k]]
    return val[0]


@njit(cache=True)
def _decayed_pass(times, eptr, emem, event_set, n_sets, n, task_event, task_ptr, task_size, task_flat,
                  task_set, J, decayed, year, hoy, two, pos, out):
    set_val = np.zeros(n_sets)
    set_last = np.zeros(n_sets, dtype=np.int64)
    set_seen = np.zeros(n_sets, dtype=np.bool_)
    pair_last = Dict.empty(key_type=types.int64, value_type=types.int64)
    deg_val = np.zeros(n)
    deg_last = np.zeros(n, dtype=np.int64)
    deg_seen = np.zeros(n, dtype=np.bool_)
    buf = np.zeros(max(1, task_size.max()) if task_size.shape[0] else 1)
    M = times.shape[0]
    T = task_event.shape[0]
    k = 0
    i = 0
    while i < M:
        j = i
        while j < M and times[j] == times[i]:
            j += 1
        now = times[i]
        while k < T and task_event[k] < j:
            s = task_size[k]
            for jj in range(J):
                base = task_ptr[k] + jj * s
                # set repetition
                sid = task_set[k, jj]
                v = 0.0
                if sid >= 0 and set_seen[sid]:
                    v = set_val[sid] * _weight(now - set_last[sid], year, hoy, two) if decayed else set_val[sid]
                out[pos[k], jj, 0] = v
                # pair recency
                n_pairs = s * (s - 1) // 2
                acc = 0.0
                for a in range(s):
                    for b in range(a + 1, s):
                        x = task_flat[base + a]
                        y = task_flat[base + b]
                        key = x * _PAIR_SHIFT + y if x < y else y * _PAIR_SHIFT + x
                        if key in pair_last:
                            acc += _weight(now - pair_last[key], year, hoy, two) if decayed else 1.0
                out[pos[k], jj, 3] = acc / n_pairs if n_pairs > 0 else 0.0
                # log degree: mean of log(1 + decayed degree), added in numpy's order
                for a in range(s):
                    u = task_flat[base + a]
                    dv = 0.0
                    if deg_seen[u]:
                        dv = deg_val[u] * _weight(now - deg_last[u], year, hoy, two) if decayed else deg_val[u]
                    buf[a] = np.log1p(dv)
                out[pos[k], jj, 5] = _pairwise_sum(buf, 0, s) / s
            k += 1
        for e in range(i, j):
            vs = emem[eptr[e]:eptr[e + 1]]
            s = vs.shape[0]
            sid = event_set[e]
            cur = 0.0
            if set_seen[sid]:
                cur = set_val[sid] * _weight(now - set_last[sid], year, hoy, two) if decayed else set_val[sid]
            set_val[sid] = cur + 1.0
            set_last[sid] = now
            set_seen[sid] = True
            for a in range(s):
                for b in range(a + 1, s):
                    pair_last[vs[a] * _PAIR_SHIFT + vs[b]] = now
            for a in range(s):
                u = vs[a]
                dv = 0.0
                if deg_seen[u]:
                    dv = deg_val[u] * _weight(now - deg_last[u], year, hoy, two) if decayed else deg_val[u]
                deg_val[u] = dv + 1.0
                deg_last[u] = now
                deg_seen[u] = True
        i = j
    return k


# ---------------------------------------------------------------------------
# Putting the statistics together
# ---------------------------------------------------------------------------

def _merge_tasks(sets_list):
    """Concatenate several ChoiceSets into one list of tasks in the order of their events (stable)."""
    ev = np.concatenate([cs.event_idx for cs in sets_list])
    sizes = np.concatenate([cs.sizes for cs in sets_list])
    flats, offsets, pos = [], [], 0
    for cs in sets_list:
        offsets.append(cs.ptr[:-1] + pos)
        flats.append(cs.flat)
        pos += len(cs.flat)
    ptr = np.concatenate(offsets) if offsets else np.zeros(0, dtype=np.int64)
    flat = np.concatenate(flats) if flats else np.zeros(0, dtype=np.int64)
    order = np.argsort(ev, kind="stable")
    return order, ev[order], ptr[order], sizes[order], flat


class HistoryStatistics:
    """The nine statistics for the choice sets of one or more ChoiceSets of the same events.

    The six sums do not depend on the half-life and are computed once; the three decayed statistics are
    computed for each half-life by `for_half_life`.
    """

    def __init__(self, events, sets_list):
        if max((int(cs.event_idx.max()) for cs in sets_list if len(cs)), default=0) >= len(events):
            raise ValueError("the choice sets do not belong to these events")
        if events.n_nodes >= _TRIPLE_LIMIT:
            raise ValueError(f"at most {_TRIPLE_LIMIT - 1} nodes are supported")
        self.events = events
        self.sets_list = list(sets_list)
        Js = {cs.J for cs in self.sets_list}
        if len(Js) != 1:
            raise ValueError("all choice sets must have the same number of controls")
        self.J = Js.pop()
        self._order, self._ev, self._ptr, self._size, self._flat = _merge_tasks(self.sets_list)
        T = len(self._ev)
        raw = np.zeros((T, self.J, 6))
        done = _sum_stats_pass(events._t, events._ptr, events._members, events.n_nodes,
                               self._ev, self._ptr, self._size, self._flat, self.J, raw)
        if done != T:
            raise RuntimeError("not every choice set was evaluated")
        raw = np.sign(raw) * np.log1p(np.abs(raw))
        self._raw = np.empty_like(raw)          # in the order of the sets (not of the tasks)
        self._raw[self._order] = raw
        del raw
        # identifiers of the distinct node sets of the events, for set repetition
        set_id = {}
        event_set = np.empty(len(events), dtype=np.int64)
        mem = events._members
        for e in range(len(events)):
            key = mem[events._ptr[e]:events._ptr[e + 1]].tobytes()
            event_set[e] = set_id.setdefault(key, len(set_id))
        task_set = np.full((T, self.J), -1, dtype=np.int64)
        for k in range(T):
            s = self._size[k]
            base = self._ptr[k]
            for j in range(self.J):
                task_set[k, j] = set_id.get(self._flat[base + j * s:base + (j + 1) * s].tobytes(), -1)
        self._event_set, self._task_set, self._n_sets = event_set, task_set, len(set_id)

    def for_half_life(self, half_life_ms):
        """The statistics (one array of shape (sets, J, 9) per ChoiceSets, in Table 1 order) for a half-life in
        milliseconds (None: no decay)."""
        ev = self.events
        T = len(self._ev)
        decayed = half_life_ms is not None
        year = 365.25 * ev.step
        hoy = (half_life_ms / year) if decayed else 1.0
        out = np.empty((T, self.J, 9))
        out[:, :, list(_SUM_COLUMNS)] = self._raw
        done = _decayed_pass(ev._t, ev._ptr, ev._members, self._event_set, self._n_sets, ev.n_nodes,
                             self._ev, self._ptr, self._size, self._flat, self._task_set, self.J,
                             decayed, float(year), float(hoy), 2.0, self._order, out)
        if done != T:
            raise RuntimeError("not every choice set was evaluated")
        parts, pos = [], 0
        for cs in self.sets_list:
            parts.append(out[pos:pos + len(cs)])
            pos += len(cs)
        return parts
