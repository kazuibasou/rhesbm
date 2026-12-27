"""The analysis of the paper in one call: `analyze()`, and its result.

`analyze()` follows Section 2.5 of the paper. It selects the half-life with one block, the number of blocks K for
each algorithm by the one-standard-error rule, and the algorithm, on the validation units (rolling origin: each
unit is predicted by models fitted to the events before it); then it refits the selected RHE-SBM and the RHEM to
the training and validation periods and compares them on the test period, which the selection does not use.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping
from itertools import combinations
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import norm

from . import __version__
from .events import Events, Periods, _is_missing, check_int, duration_ms, format_duration
from .models import Design, check_n_jobs, fit_rhesbm, heldout_loglik, ridge_vector, robust_covariance
from .statistics import STATISTICS, HistoryStatistics, derive_rng, sample_choice_sets

if TYPE_CHECKING:
    import pandas

ALGORITHMS = ("joint", "two_step")
_ALGORITHM_NAMES = {"joint": "joint estimation", "two_step": "two-step estimation"}
EVENT_TYPES = ("new", "reactivated", "recent")
_TABLE_COLUMNS = {"validation": ["stage", "algorithm", "half_life", "K", "loglik"],
                  "test": ["events", "delta", "se", "z", "p", "n"],
                  "coefficients": ["statistic", "label", "category", "sd", "identified", "rhem", "rhem_se", "rhesbm",
                                   "rhesbm_se"],
                  "blocks": ["node", "block"]}
# analyze() and fit() run one at a time in a process: with some BLAS libraries (OpenBLAS built with OpenMP),
# linear algebra called from several threads at once can give wrong results
_RUN_LOCK = threading.RLock()


def _json_safe(x):
    """x with NaN and infinite floats as None and numpy scalars as Python numbers (strict JSON)."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (Integral, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------

class Comparison:
    """Mean difference in the held-out log-likelihood per event between two models, on the same events and
    controls: `delta`, its standard error `se` (events treated as independent), `z = delta / se`, the one-sided
    p-value `p` = P(Z >= z) (not corrected for multiple comparisons), and the number of events `n`."""

    def __init__(self, ll_model, ll_baseline):
        a, b = np.asarray(ll_model, dtype=float), np.asarray(ll_baseline, dtype=float)
        if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
            raise ValueError("the two models must be evaluated on the same two or more events")
        d = a - b
        self.n = int(len(d))
        self.delta = float(d.mean())
        self.se = float(d.std(ddof=1) / math.sqrt(len(d)))
        self.z = self.delta / self.se if self.se > 0 else math.copysign(math.inf, self.delta) if self.delta else 0.0
        self.p = float(norm.sf(self.z))

    def __repr__(self) -> str:
        return (f"<Comparison: delta = {self.delta:+.4f} (SE {self.se:.4f}), n = {self.n:,}, z = {self.z:.2f}, "
                f"one-sided p = {self.p:.1e}>")

    def to_dict(self) -> dict:
        return {"delta": self.delta, "se": self.se, "z": self.z, "p": self.p, "n": self.n}


def _paired(ll_k, ll_ref) -> dict:
    d = np.asarray(ll_k) - np.asarray(ll_ref)
    return {"delta": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))), "n": int(len(d))}


# ---------------------------------------------------------------------------
# Event types (Section 3.1 of the paper)
# ---------------------------------------------------------------------------

def event_types(events: Events, idx, half_life_ms) -> list:
    """For the events idx: "new" if some pair of their nodes has not taken part together in an earlier event,
    "reactivated" if every pair has but some pair's last such event is more than the half-life before, and
    "recent" otherwise. Events with the same time stamp are not earlier than each other."""
    want = {int(i): None for i in idx}
    last = {}
    t = events._t
    M = len(events)
    i = 0
    while i < M:
        j = i
        while j < M and t[j] == t[i]:
            j += 1
        now = int(t[i])
        for k in range(i, j):
            if k in want:
                kind = "recent"
                for pr in combinations(events._members[events._ptr[k]:events._ptr[k + 1]].tolist(), 2):
                    tl = last.get(pr)
                    if tl is None:
                        kind = "new"
                        break
                    if half_life_ms is not None and now - tl > half_life_ms:
                        kind = "reactivated"
                want[k] = kind
        for k in range(i, j):
            for pr in combinations(events._members[events._ptr[k]:events._ptr[k + 1]].tolist(), 2):
                last[pr] = now
        i = j
    return [want[int(i)] for i in idx]


# ---------------------------------------------------------------------------
# Choice sets and statistics for a split of the events
# ---------------------------------------------------------------------------

class _Data:
    """Choice sets for the fits (training and validation events) and for the evaluations (each validation
    unit and the test period), with their statistics for any half-life."""

    def __init__(self, events: Events, periods: Periods, q: int, seed: int):
        self.events, self.periods = events, periods
        t = events._t
        b = periods.boundaries
        idx_fit = np.flatnonzero((t >= b[0]) & (t < periods.test_start))
        self.fit_sets = sample_choice_sets(events, idx_fit, q, derive_rng(seed, 1))
        # As in the code of the paper, the controls of each validation unit and of the test period are drawn from
        # the same random stream, derive_rng(seed, 2), started anew for each period: the controls of a period are a
        # uniform sample, but those of different periods are not independent of each other.
        self.eval_sets = []
        for _, s, e in periods.intervals()[1:]:
            idx = np.flatnonzero((t >= s) & (t < e))
            self.eval_sets.append(sample_choice_sets(events, idx, q, derive_rng(seed, 2)))
        self.history = HistoryStatistics(events, [self.fit_sets] + self.eval_sets)
        # the fit of validation unit f uses the fit sets of the events before the unit
        self.n_fit_before = [int(np.searchsorted(t[idx_fit], s, side="left")) for s in b[1:-1]]
        self.n_events_before = [int(np.searchsorted(t, s, side="left")) for s in b[1:-1]]
        self._cache = {}

    def stats(self, half_life_ms):
        if half_life_ms not in self._cache:
            self._cache.clear()
            self._cache[half_life_ms] = self.history.for_half_life(half_life_ms)
        return self._cache[half_life_ms]

    def fold(self, f: int, half_life_ms):
        """(fit sets, their statistics, number of events before the unit, evaluation sets, their statistics) of
        validation unit f (f = len(validation units) is the test period)."""
        st = self.stats(half_life_ms)
        n = self.n_fit_before[f]
        cs = self.fit_sets.take(0, n)
        return cs, st[0][:n], self.n_events_before[f], self.eval_sets[f], st[1 + f]


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

class Summary(str):
    """The text of `Result.summary()`; shown as plain text in a notebook."""

    def _repr_html_(self) -> str:
        import html
        return f"<pre>{html.escape(str(self))}</pre>"

    def __repr__(self) -> str:
        return str(self)


class Result:
    """The result of `analyze()`. Main attributes:

    - `h_star`: the selected half-life ("inf" for no decay); `half_life_ms` in milliseconds (None for no decay)
    - `K_star`: the selected number of blocks (1 means that the RHEM is selected); `K_star_by_algorithm`
    - `algorithm`: the selected algorithm ("joint" or "two_step"), or None when K_star = 1
    - `test`: the Comparison of the RHE-SBM with the RHEM on the test period (None when K_star = 1);
      `test_by_type`: {"new" | "reactivated" | "recent": {"delta", "se", "n"}}, the mean difference for each type
      of event (types with fewer than two test events are left out)
    - `coefficients`: rows with the coefficients of the RHEM and the RHE-SBM per standard deviation of each
      statistic and their robust standard errors (None for a statistic that has the same value for all members
      of every choice set, whose coefficient is not identified)
    - `blocks`: {node: block} of the selected RHE-SBM, refitted to the training and validation periods
      (-1 for nodes without an event before the test period)
    - `fits`: {"RHEM": fit, "RHE-SBM": fit or None}, the refitted models; `fits["RHE-SBM"].B` is the block
      matrix and `fit.beta` the coefficients per unit of each statistic, in the order of `rhesbm.STATISTICS`
    - `validation`: the held-out log-likelihoods of the selection; `warnings`; `periods`; `settings`
    """

    h_star: str
    half_life_ms: int | None
    K_star: int
    K_star_by_algorithm: dict
    K_max: int
    algorithm: str | None
    test: Comparison | None
    test_by_type: dict
    event_type_shares: dict
    coefficients: list
    blocks: dict
    fits: dict
    validation: dict
    warnings: list
    periods: Periods
    settings: dict
    node_attributes: dict
    run_time_s: float

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self) -> str:
        if self.K_star == 1:
            return f"<rhesbm.Result: RHEM selected (K* = 1), h* = {self.h_star}>"
        return (f"<rhesbm.Result: RHE-SBM ({self.algorithm.replace('_', '-')}, K* = {self.K_star}) vs RHEM, "
                f"h* = {self.h_star}, test delta = {self.test.delta:+.4f} (SE {self.test.se:.4f})>")

    def to_dict(self) -> dict:
        """The numbers of the result as a JSON-serializable dict (NaN and infinite values as None)."""
        return _json_safe({
            "version": __version__, "settings": self.settings,
            "periods": [{"period": r[0], "start": self._fmt(r[1]), "end": self._fmt(r[2]), "events": r[3]}
                        for r in self.period_rows],
            "h_star": self.h_star, "half_life_ms": self.half_life_ms, "K_star": self.K_star,
            "algorithm": self.algorithm, "K_star_by_algorithm": self.K_star_by_algorithm,
            "K_max": self.K_max, "validation": self.validation,
            "test": None if self.test is None else self.test.to_dict(),
            "test_by_type": {k: (v if isinstance(v, dict) else v.to_dict()) for k, v in self.test_by_type.items()},
            "event_type_shares": self.event_type_shares,
            "coefficients": self.coefficients,
            "blocks": {str(k): int(v) for k, v in self.blocks.items()},
            "warnings": list(self.warnings),
        })

    def tables(self) -> dict:
        """The numbers of the summary as lists of rows (dicts), for example for pandas.DataFrame."""
        val = []
        for h, v in self.validation["half_lives"].items():
            val.append({"stage": "half-life", "algorithm": None, "half_life": h, "K": 1, "loglik": v})
        for alg, d in self.validation["K"].items():
            for K, v in d["values"].items():
                val.append({"stage": "K", "algorithm": alg, "half_life": self.h_star, "K": int(K), "loglik": v})
        test = []
        if self.test is not None:
            test.append({"events": "all", **self.test.to_dict()})
            for k, v in self.test_by_type.items():
                test.append({"events": k, **(v if isinstance(v, dict) else v.to_dict())})
        return {"validation": val, "test": test, "coefficients": list(self.coefficients),
                "blocks": [{"node": k, "block": v} for k, v in self.blocks.items()]}

    def to_dataframe(self, name: str = "coefficients") -> pandas.DataFrame:
        """One of the tables ("validation", "test", "coefficients", or "blocks") as a pandas DataFrame; the
        blocks come with the columns of the node table (a column named node or block becomes attr_node or
        attr_block, with another attr_ if the node table has a column of that name too)."""
        import pandas as pd
        if name not in _TABLE_COLUMNS:
            raise ValueError(f"name must be one of {list(_TABLE_COLUMNS)}: {name!r}")
        rows = self.tables()[name]
        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=_TABLE_COLUMNS[name])
        if name == "blocks" and self.node_attributes:
            pos = [self._node_pos[v] for v in df["node"]]
            used = {"node", "block", *self.node_attributes}
            for col, vals in self.node_attributes.items():
                new = col
                if col in ("node", "block"):
                    new = f"attr_{col}"
                    while new in used:
                        new = f"attr_{new}"
                    used.add(new)
                df[new] = [vals[k] for k in pos]
        return df

    def _fmt(self, ms):
        return self._format_time(ms)

    def summary(self) -> Summary:
        return Summary(_summary_text(self))


def _summary_text(r: Result) -> str:
    W = 88
    lines = []
    head = "RHE-SBM analysis"
    tail = f"rhesbm {__version__}, seed {r.settings['seed']}"
    lines += [head + " " * max(1, W - len(head) - len(tail)) + tail, "=" * W]
    lines.append(f"Data         {r.n_events:,} events on {r.n_nodes:,} nodes, {r._fmt(r.first_time)} to "
                 f"{r._fmt(r.last_time)}")
    first = True
    for role, s, e, n, _ in r.period_rows:
        label = "Periods" if first else ""
        first = False
        lines.append(f"{label:<13}{role:<14}{r._fmt(s):>20} to {r._fmt(e):<20}{n:>10,} events")
    lines.append(f"Controls     {r.settings['n_controls']} per event, drawn at random among the sets of the same size")
    lines.append("")
    lines.append("Selection on the validation units (held-out log-likelihood per event)")
    hl = r.validation["half_lives"]
    parts = [f"{h} {v:+.5f}" + ("*" if h == r.h_star else "") for h, v in hl.items()]
    lines += _wrap("  Half-life  ", parts, W)
    for alg in r.settings["algorithms"]:
        d = r.validation["K"][alg]
        lab = _ALGORITHM_NAMES[alg]
        lines.append(f"  {'K' if alg == r.settings['algorithms'][0] else '':<11}{lab:<21}K* = {d['K_star']:<4}"
                     f"(best K {d['K_best']}, K_max {r.K_max}; value at K*: {d['values'][str(d['K_star'])]:+.5f})")
    if r.K_star == 1:
        lines.append(f"  Selected   RHEM (K* = 1: no blocks were selected), h* = {r.h_star}")
    else:
        lines.append(f"  Selected   RHE-SBM, {_ALGORITHM_NAMES[r.algorithm]}, K* = {r.K_star}, h* = {r.h_star}")
    lines.append("")
    if r.test is not None:
        lines.append(f"Test period: RHE-SBM ({r.algorithm.replace('_', '-')}, K = {r.K_star}) minus RHEM, "
                     "held-out log-likelihood per event")
        t = r.test
        lines.append(f"  all events    {t.delta:+.4f} (SE {t.se:.4f})  n = {t.n:,}  z = {t.z:.2f}  "
                     f"one-sided p = {t.p:.1e}, not corrected")
        for k in EVENT_TYPES:
            share = r.event_type_shares.get(k, 0.0)
            v = r.test_by_type.get(k)
            if v is None:
                lines.append(f"  {k:<13} share {share:6.1%}")
            else:
                lines.append(f"  {k:<13} {v['delta']:+.4f} (SE {v['se']:.4f})  n = {v['n']:,}  share {share:.1%}")
    else:
        lines.append("Test period: no blocks were selected, so the RHE-SBM is the RHEM (difference 0)")
    lines.append("")
    lines.append("Coefficients per standard deviation of each statistic (robust standard error)")
    lines.append(f"  {'':<34}{'RHEM':<20}" + ("" if r.K_star == 1 else f"RHE-SBM (K = {r.K_star})"))
    cat = None
    for row in r.coefficients:
        if row["category"] != cat:
            cat = row["category"]
            lines.append(f"  {cat.capitalize()}")
        a = _coef(row["rhem"], row["rhem_se"]) if row["identified"] else "not identified"
        b = "" if r.K_star == 1 else _coef(row["rhesbm"], row["rhesbm_se"]) if row["identified"] else "not identified"
        lines.append(f"    {row['label']:<32}{a:<20}{b}")
    lines.append("")
    lines.append("Notes")
    notes = [
        "The test difference is the mean over the test events of the difference in the held-out "
        "log-likelihood; its standard error treats the events as independent, and the p-value is one-sided "
        "and not corrected for multiple comparisons.",
        "new: some pair of the event's nodes has not taken part together before; reactivated: every pair has, "
        "but some pair not within h* before the event; recent: the other events.",
        "Both models are refitted to the training and validation periods. The standard errors are sandwich-type "
        "and treat the blocks, h*, and the controls as fixed. The paper compares the coefficients only when "
        "the improvement on the test period is significant, and it reads their changes descriptively.",
    ]
    for k, note in enumerate(notes, 1):
        lines += _wrap(f"  [{k}] ", note.split(" "), W, sep=" ")
    if r.warnings:
        lines.append("")
        lines.append("Warnings")
        for w in r.warnings:
            lines += _wrap("  - ", w.split(" "), W, sep=" ")
    return "\n".join(lines)


def _coef(v, se) -> str:
    if v is None or not np.isfinite(v):
        return "-"
    s = f"{v:+.3f}"
    return s + (f" ({se:.3f})" if se is not None and np.isfinite(se) else " (-)")


def _wrap(prefix, parts, W, sep=", "):
    out, cur = [], prefix
    for k, p in enumerate(parts):
        piece = p if k == 0 else sep + p
        if len(cur) + len(piece) > W and cur.strip():
            out.append(cur.rstrip(" ,") + ("," if sep == ", " else ""))
            cur = " " * len(prefix) + p
        else:
            cur += piece
    out.append(cur)
    return out


def _coefficient_rows(fits: dict, cs, st) -> list:
    """Coefficients per standard deviation of each statistic and their robust standard errors, for the fits
    {"rhem": Fit, "rhesbm": Fit or None} of the same choice sets. The standard deviation is taken over the
    members of the choice sets after subtracting the mean of each set (Section 2.5.5 of the paper)."""
    cen = st - st.mean(axis=1, keepdims=True)
    sd = np.sqrt((cen ** 2).mean(axis=(0, 1)))
    unidentified = np.all(st == st[:, :1, :], axis=(0, 1))
    se = {}
    for name, fit in fits.items():
        if fit is None:
            continue
        design = Design(cs, st, fit.z, fit.K)
        _, cov = robust_covariance(design, fit.coef, ridge_vector(fit.K, st.shape[2]))
        v = np.diag(cov)[design.P:]
        s_ = np.sqrt(np.where(v >= 0, v, np.nan))
        s_[unidentified] = np.nan
        se[name] = s_
    rows = []
    for q, stat in enumerate(STATISTICS):
        row = {"statistic": stat.name, "label": stat.label, "category": stat.category, "sd": float(sd[q]),
               "identified": not bool(unidentified[q])}
        for name, fit in fits.items():
            if fit is None or unidentified[q]:
                row[name] = row[name + "_se"] = None
            else:
                row[name] = float(fit.beta[q] * sd[q])
                row[name + "_se"] = float(se[name][q] * sd[q])
        rows.append(row)
    return rows


def _blocks(events: Events, periods: Periods, fit) -> dict:
    """{node: block} of a fit; -1 for nodes without an event before the test period."""
    seen = np.zeros(events.n_nodes, dtype=bool)
    end_idx = int(np.searchsorted(events._t, periods.test_start, side="left"))
    seen[events._members[:events._ptr[end_idx]]] = True
    z = fit.z if fit is not None else np.zeros(events.n_nodes, dtype=np.int64)
    return {v: (int(z[i]) if seen[i] else -1) for i, v in enumerate(events.nodes)}


def _as_periods(events: Events, periods) -> Periods:
    if not isinstance(events, Events):
        raise TypeError("events must come from rhesbm.read_events() or rhesbm.simulate()")
    if not isinstance(periods, Periods):
        periods = events.periods(periods)
    elif periods._events is not events and periods.is_split:
        # made from another Events object (for example, the same data read again): the same boundaries
        periods = Periods(events, periods.boundaries, unit=periods.unit, burn_in=periods.burn_in)
    if not periods.is_split:
        raise ValueError("periods lists the units only; pass burn_in, as in events.periods('week', burn_in=4)")
    return periods


def _data_for(events: Events, periods: Periods, q: int, seed: int) -> "_Data":
    """The choice sets and statistics of a split, kept on the events for the last split used (so that models
    fitted with the same settings share them)."""
    key = (tuple(periods.boundaries), int(q), int(seed))
    cache = events.__dict__.setdefault("_data_cache", {})
    if key not in cache:
        cache.clear()
        cache[key] = _Data(events, periods, int(q), int(seed))
    return cache[key]


# ---------------------------------------------------------------------------
# analyze()
# ---------------------------------------------------------------------------

def _half_life_ms(h, what: str = "half-life"):
    """A half-life in milliseconds; None for no decay (None, "inf", or an infinite float)."""
    if h is None or (isinstance(h, str) and h.strip().lower() in ("inf", "none")) or \
            (isinstance(h, (float, np.floating)) and math.isinf(h) and h > 0):
        return None
    try:
        return duration_ms(h, what)
    except (ValueError, TypeError) as err:
        raise type(err)(f"{err} (None or 'inf': no decay)") from None


def _half_life_list(half_lives):
    if half_lives is None:
        raise ValueError("pass half_lives, the candidate half-lives, such as ['1h', '3h', '1d', '3d', '1w', None] "
                         "(None: no decay), for example in roughly threefold steps over the time scales of the "
                         "data; rhesbm.PAPER_HALF_LIVES has those of the paper")
    if isinstance(half_lives, str):
        raise TypeError("half_lives is a list of candidates, such as ['1d', '1w', '1mo', None]")
    out = [_half_life_ms(h) for h in half_lives]
    if not out:
        raise ValueError("half_lives is empty")
    if len(set(out)) != len(out):
        raise ValueError("half_lives has a value twice")
    return out


def _algorithm_list(algorithms):
    if algorithms is None:
        raise ValueError("algorithms must be 'joint', 'two_step', or both as ('joint', 'two_step'): None")
    if isinstance(algorithms, str):
        algorithms = (algorithms,)
    algs = tuple(algorithms)
    bad = [a for a in algs if a not in ALGORITHMS]
    if bad or not algs:
        raise ValueError(f"algorithms must be 'joint', 'two_step', or both as ('joint', 'two_step'): {algorithms!r}")
    return tuple(a for a in ALGORITHMS if a in algs)


def analyze(events: Events, periods, half_lives, *, algorithms=ALGORITHMS, K_max: int | None = None,
            n_controls: int = 20, n_init: int = 10, seed: int = 42, n_jobs: int = 1, verbose: bool = True) -> Result:
    """Select and compare the RHE-SBM with the RHEM, as in Section 2.5 of the paper.

    events: from `read_events()`.
    periods: from `events.periods(...)`, or a list of boundaries (see `Events.periods`).
    half_lives: the candidate half-lives, such as ["1h", "3h", "1d", "3d", "1w", None] (None: no decay).
    algorithms: "joint", "two_step", or both (the default, as in the paper).
    K_max: the largest number of blocks; by default the ceiling of the square root of the number of nodes
        available at the start of the last validation unit.
    n_controls: controls per event (20 in the paper); n_init: initializations of joint estimation (one spectral
        and n_init - 1 random; 10 in the paper); seed: the seed of the random numbers (the paper used one per
        data set).
    n_jobs: the number of initializations of joint estimation that run at a time in threads. The results do not
        depend on it; the memory grows with it.

    The run time grows with the events of the training and validation periods and with K_max; joint
    estimation takes most of it. Calls from several threads of one process run one after another; to run
    analyses at the same time, use separate processes. While an analysis runs, do not run other linear algebra
    (NumPy or SciPy) in other threads of the same process: some BLAS libraries, such as OpenBLAS built with
    OpenMP, can then give wrong results.
    """
    n_controls = check_int(n_controls, "n_controls", 1)
    n_init = check_int(n_init, "n_init", 1)
    seed = check_int(seed, "seed", 0)
    n_jobs = check_n_jobs(n_jobs)
    K_max = None if K_max is None else check_int(K_max, "K_max", 1)
    periods = _as_periods(events, periods)
    hs = _half_life_list(half_lives)
    algs = _algorithm_list(algorithms)
    with _RUN_LOCK:
        return _analyze(events, periods, hs, algs, K_max, n_controls, n_init, seed, n_jobs, verbose)


def _analyze(events, periods, hs, algs, K_max, n_controls, n_init, seed, n_jobs, verbose) -> Result:
    t_start = time.perf_counter()
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    fmt = events._fmt
    n_val = periods.n_validation

    log(f"rhesbm {__version__}: {len(events):,} events on {events.n_nodes:,} nodes; "
        + "; ".join(f"{role} from {fmt(s)}" for role, s, _ in periods.intervals()))
    t0 = time.perf_counter()
    data = _data_for(events, periods, int(n_controls), int(seed))
    log(f"  choice sets and statistics ready ({time.perf_counter() - t0:.0f} s)")

    fits_ll = {}                 # (algorithm, K, fold, h) -> held-out log-likelihoods
    warnings = []
    stops = []

    def fold_ll(alg, K, f, h):
        key = ("rhem" if K == 1 else alg, K, f, h)
        if key not in fits_ll:
            cs, st, n_before, ecs, est = data.fold(f, h)
            fit = fit_rhesbm(events, cs, st, n_before, K, alg, seed, n_init=n_init, n_jobs=n_jobs)
            stops.append((alg, K, f, fit))
            fits_ll[key] = heldout_loglik(fit, ecs, est)
        return fits_ll[key]

    def pooled(alg, K, h):
        return np.concatenate([fold_ll(alg, K, f, h) for f in range(n_val)])

    # 1. half-life with one block
    t0 = time.perf_counter()
    h_values = {}
    for h in hs:
        h_values[h] = float(pooled(algs[0], 1, h).mean())
    h_star = max(hs, key=lambda h: h_values[h])            # ties: the first candidate
    log(f"  half-life: " + ", ".join(f"{format_duration(h)} {v:+.5f}" for h, v in h_values.items())
        + f" -> h* = {format_duration(h_star)} ({time.perf_counter() - t0:.0f} s)")
    finite = [h for h in hs if h is not None]
    if h_star is not None and len(finite) == 1:
        warnings.append(f"h* = {format_duration(h_star)} is the only finite candidate; consider adding shorter and "
                        "longer half-lives.")
    elif h_star is not None:
        if h_star == min(finite):
            warnings.append(f"h* = {format_duration(h_star)} is the smallest candidate; shorter half-lives may fit "
                            "better. Consider adding smaller values.")
        elif h_star == max(finite):
            warnings.append(f"h* = {format_duration(h_star)} is the largest finite candidate; longer half-lives may "
                            "fit better. Consider adding larger values.")

    # 2. number of blocks for each algorithm
    last_val = periods.validation_starts[-1]
    n_avail = int(np.searchsorted(events._available, last_val, side="right"))
    if K_max is None:
        kmax = math.isqrt(n_avail) + (math.isqrt(n_avail) ** 2 != n_avail)
    elif K_max > n_avail:
        kmax = n_avail
        warnings.append(f"K_max = {K_max:,} is more than the {n_avail:,} nodes available at the start of the last "
                        f"validation unit; K_max = {n_avail:,} is used.")
    else:
        kmax = K_max
    k_sel = {}
    for alg in algs:
        t0 = time.perf_counter()
        vals = {}

        def val(K):
            if K not in vals:
                vals[K] = float(pooled(alg, K, h_star).mean())
            return vals[K]
        pts = [1]
        while pts[-1] * 2 <= kmax:
            pts.append(pts[-1] * 2)
        best = None
        for K in pts:
            v = val(K)
            if best is None or v > vals[best]:
                best = K
        for K in range(best // 2 + 1, min(2 * best, kmax + 1)):
            if K != best:
                val(K)
        cand = sorted(vals)
        k_best = max(cand, key=lambda k: vals[k])
        if vals[k_best] <= vals[1]:
            k_best = 1
        ref = pooled(alg, k_best, h_star)
        diffs = {}
        for K in range(1, k_best + 1):
            val(K)
            diffs[K] = {"delta": 0.0, "se": 0.0, "n": len(ref)} if K == k_best else _paired(pooled(alg, K, h_star), ref)
        k_star = min(K for K, d in diffs.items() if d["delta"] >= -d["se"])
        ge2 = [k for k in sorted(vals) if k >= 2]
        k_best_ge2 = max(ge2, key=lambda k: vals[k]) if ge2 else None
        k_sel[alg] = {"K_star": k_star, "K_best": k_best, "K_best_ge2": k_best_ge2,
                      "values": {str(k): vals[k] for k in sorted(vals)},
                      "one_se": {str(k): d for k, d in diffs.items()}}
        log(f"  K ({_ALGORITHM_NAMES[alg]}): " + ", ".join(f"{k} {vals[k]:+.5f}" for k in sorted(vals))
            + f" -> K* = {k_star} (best K {k_best}, K_max {kmax}; {time.perf_counter() - t0:.0f} s)")
        if kmax > 1 and k_star == kmax:
            warnings.append(f"K* = {kmax} for {_ALGORITHM_NAMES[alg]} is the largest K tried (K_max).")
        elif kmax > 1 and k_best_ge2 == kmax:
            warnings.append(f"For {_ALGORITHM_NAMES[alg]}, the best K of 2 or more is K_max = {kmax}.")

    # 3. algorithm
    order = sorted(algs, key=lambda a: (-k_sel[a]["values"][str(k_sel[a]["K_star"])], ALGORITHMS.index(a)))
    chosen = order[0]
    K_star = k_sel[chosen]["K_star"]
    algorithm = chosen if K_star >= 2 else None

    # 4. test period
    t0 = time.perf_counter()
    f_test = n_val
    cs, st, n_before, ecs, est = data.fold(f_test, h_star)
    rhem = fit_rhesbm(events, cs, st, n_before, 1, "joint", seed, n_init=n_init)
    ll1 = heldout_loglik(rhem, ecs, est)
    model = None
    test, by_type = None, {}
    test_idx = ecs.event_idx
    types = event_types(events, test_idx, h_star)
    shares = {k: types.count(k) / len(types) for k in EVENT_TYPES}
    if algorithm is not None:
        model = fit_rhesbm(events, cs, st, n_before, K_star, algorithm, seed, n_init=n_init, n_jobs=n_jobs)
        llk = heldout_loglik(model, ecs, est)
        test = Comparison(llk, ll1)
        ta = np.array(types)
        for k in EVENT_TYPES:
            m = ta == k
            if m.sum() >= 2:
                by_type[k] = _paired(llk[m], ll1[m])
    stops.append(("test", 1, f_test, rhem))
    if model is not None:
        stops.append(("test", K_star, f_test, model))
    unconverged = sorted({K for _, K, _, fit in stops
                          if fit.init.startswith(("spectral", "random")) and not fit.converged})
    if unconverged:
        warnings.append("Joint estimation reached the limit of alternations without meeting the stopping rule in "
                        "some fits (" + ", ".join(f"K = {K}" for K in unconverged) + ").")
    bad = sorted({K for _, K, _, fit in stops if any(s != "decrement" for s in fit.newton_stops)})
    if bad:
        warnings.append("Newton's method stopped by a safeguard (not by the decrement criterion) in some fits ("
                        + ", ".join(f"K = {K}" for K in bad) + ").")
    log(f"  test: " + ("RHEM selected (K* = 1)" if test is None else
                       f"RHE-SBM ({algorithm.replace('_', '-')}, K = {K_star}) minus RHEM "
                       f"{test.delta:+.4f} (SE {test.se:.4f}), n = {test.n:,}")
        + f" ({time.perf_counter() - t0:.0f} s; total {time.perf_counter() - t_start:.0f} s)")

    # 5. coefficients per standard deviation, with robust standard errors
    coef_rows = _coefficient_rows({"rhem": rhem, "rhesbm": model}, cs, st)

    # 6. blocks of the selected model
    blocks = _blocks(events, periods, model)

    rows = periods.counts()
    events.__dict__.pop("_spectral_cache", None)       # free the eigenvectors (n x n) kept during the selection
    return Result(
        n_events=len(events), n_nodes=events.n_nodes, first_time=int(events._t[0]), last_time=int(events._t[-1]),
        period_rows=[r for r in rows], periods=periods,
        h_star=format_duration(h_star), half_life_ms=h_star, K_star=K_star, algorithm=algorithm,
        K_star_by_algorithm={a: k_sel[a]["K_star"] for a in algs}, K_max=kmax,
        validation={"half_lives": {format_duration(h): v for h, v in h_values.items()}, "K": k_sel},
        test=test, test_by_type=by_type, event_type_shares=shares, coefficients=coef_rows, blocks=blocks,
        warnings=warnings, fits={"RHEM": rhem, "RHE-SBM": model},
        settings={"half_lives": [format_duration(h) for h in hs], "algorithms": list(algs), "K_max": K_max,
                  "n_controls": int(n_controls), "n_init": int(n_init), "seed": int(seed), "n_jobs": int(n_jobs)},
        node_attributes=events.node_attributes, _node_pos=events._index, _format_time=fmt,
        run_time_s=time.perf_counter() - t_start)


# ---------------------------------------------------------------------------
# Single models
# ---------------------------------------------------------------------------

class _Required:
    """The default of an argument that must be passed (shown as <required> by help())."""

    def __repr__(self) -> str:
        return "<required>"


_UNSET = _Required()


class RHESBM:
    """An RHE-SBM with a given number of blocks K and half-life, fitted to the training and validation periods
    (the events before the test period) and evaluated on the test period.

    algorithm: "two_step" (spectral labels, then the coefficients) or "joint" (labels and coefficients together,
        from n_init initializations, n_jobs of them at a time in threads; the results do not depend on n_jobs).
    labels: fix the blocks instead, as a mapping from each node to its label, such as {node: label} or a pandas
        Series indexed by node; K is then the number of distinct labels.
    Models fitted with the same events, periods, n_controls, and seed share their controls and can be compared
    with `rhesbm.compare()`.

    After `fit(events, periods)`: `blocks_` ({node: block}, -1 for nodes without an event before the test
    period), `B_` (block affinities), `coefficients_` and `standard_errors_` (per standard deviation of each
    statistic; robust; None if not identified), `loglik_` (held-out log-likelihood of each test event),
    `objective_`, `warnings_` (Newton's method stopped by a safeguard, or joint estimation without meeting
    the stopping rule), and `fit_` (the fitted model; `fit_.beta` holds the coefficients per unit of each
    statistic, in the order of `rhesbm.STATISTICS`). With labels, `K` becomes the number of distinct labels,
    block k is the k-th of `label_names_` (the distinct labels in sorted order), and the rows and columns of `B_`
    follow that order.

    Only differences between the entries of `B_` are identified (the entries on and above the diagonal average to
    zero): compare entries, such as B_kk with B_kl, rather than reading their signs.

    Without labels, K is at most the number of nodes available at the start of the test period. The memory grows with the fourth power
    of K (the Hessian has (K(K+1)/2)^2 entries for the block affinities). To refit faster with another K, the
    eigenvectors of the spectral initialization stay on `events` (8 n^2 bytes for n nodes, two at most);
    `analyze()` removes them at its end.
    """

    def __init__(self, K: int | None = None, *, half_life=_UNSET, algorithm: str = "two_step", labels=None,
                 n_controls: int = 20, n_init: int = 10, seed: int = 42, n_jobs: int = 1):
        if half_life is _UNSET:
            raise TypeError("pass half_life, such as half_life='10min' (None or 'inf': no decay)")
        self.half_life = half_life
        self._h()                                            # check the half-life now
        if labels is None:
            if K is None:
                raise ValueError("pass K, the number of blocks (1 or more), or labels")
            self.K, self.labels = check_int(K, "K", 1), None
        elif K is not None:
            raise ValueError("pass K or labels, not both: with labels, K is the number of distinct labels")
        else:
            self.K, self.labels = None, _as_label_map(labels)
        if algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be 'joint' or 'two_step': {algorithm!r}")
        self.algorithm = algorithm
        self.n_controls = check_int(n_controls, "n_controls", 1)
        self.n_init = check_int(n_init, "n_init", 1)
        self.seed = check_int(seed, "seed", 0)
        self.n_jobs = check_n_jobs(n_jobs)

    def __repr__(self) -> str:
        what = "labels fixed" if self.labels is not None else f"K = {self.K}, {self.algorithm.replace('_', '-')}"
        return f"<rhesbm.{type(self).__name__}: {what}, half-life {format_duration(self._h())}>"

    def _h(self):
        return _half_life_ms(self.half_life, "half_life")

    def fit(self, events: Events, periods) -> RHESBM:
        """Fit the model to the events before the test period and evaluate it on the test period."""
        with _RUN_LOCK:
            return self._fit(events, periods)

    def _fit(self, events: Events, periods):
        periods = _as_periods(events, periods)
        if self.labels is None:
            n_avail = int(np.searchsorted(events._available, periods.test_start, side="right"))
            if self.K > n_avail:
                raise ValueError(f"K = {self.K:,} is more than the {n_avail:,} nodes available at the start of the "
                                 "test period")
        data = _data_for(events, periods, self.n_controls, self.seed)
        cs, st, n_before, ecs, est = data.fold(periods.n_validation, self._h())
        if self.labels is not None:
            z, names = _label_vector(events, self.labels)
            from .models import fit_from_labels
            fit = fit_from_labels(z, cs, st, events.n_nodes, len(names), derive_rng(self.seed, 10, len(names), 0),
                                  max_outer=1, max_sweeps=0, init="labels")
            fit.converged = True
            self.label_names_ = names
            self.K = len(names)
        else:
            fit = fit_rhesbm(events, cs, st, n_before, self.K, self.algorithm, self.seed, n_init=self.n_init,
                             n_jobs=self.n_jobs)
        self.fit_ = fit
        self.loglik_ = heldout_loglik(fit, ecs, est)
        self.blocks_ = _blocks(events, periods, fit)
        self.B_ = fit.B
        rows = _coefficient_rows({"m": fit}, cs, st)
        self.coefficients_ = {r["statistic"]: r["m"] for r in rows}
        self.standard_errors_ = {r["statistic"]: r["m_se"] for r in rows}
        self.objective_ = fit.objective
        self.warnings_ = []
        if any(s != "decrement" for s in fit.newton_stops):
            self.warnings_.append("Newton's method stopped by a safeguard (not by the decrement criterion).")
        if fit.init.startswith(("spectral", "random")) and not fit.converged:
            self.warnings_.append("Joint estimation reached the limit of alternations without meeting the stopping "
                                  "rule.")
        self._key = (id(events), tuple(periods.boundaries), self.n_controls, self.seed)
        return self


class RHEM(RHESBM):
    """The relational hyperevent model: the RHE-SBM with one block (see RHESBM)."""

    def __init__(self, *, half_life=_UNSET, n_controls: int = 20, seed: int = 42):
        super().__init__(1, half_life=half_life, algorithm="two_step", n_controls=n_controls, seed=seed)

    def __repr__(self) -> str:
        return f"<rhesbm.RHEM: half-life {format_duration(self._h())}>"


def _as_label_map(labels) -> dict:
    """labels as a dict {node: label}; a list is refused, as its order is easily that of another table."""
    if hasattr(labels, "columns"):
        raise TypeError("labels must map each node to its label; pass one column of the table indexed by node, "
                        "such as table.set_index('id')['class']")
    if isinstance(labels, Mapping):
        return dict(labels)
    if hasattr(labels, "items") and hasattr(labels, "index"):            # a pandas Series indexed by node
        if type(labels.index).__name__ == "RangeIndex" and labels.index.name is None:
            raise TypeError("labels is a Series indexed by row number (0, 1, 2, ...); index it by node, such as "
                            "table.set_index('id')['class'], or pass a dict {node: label}")
        if getattr(labels.index, "has_duplicates", False):
            raise ValueError("labels has a node twice in its index")
        return dict(labels.items())
    raise TypeError("labels must map each node to its label, such as {node: label} or a pandas Series indexed by "
                    "node; for labels in the order of events.nodes, pass dict(zip(events.nodes, labels))")


def _label_vector(events: Events, labels: dict):
    missing = [v for v in events.nodes if v not in labels]
    if missing:
        raise ValueError(f"labels has no label for {len(missing)} nodes, for example {missing[:3]} (are the node "
                         "identifiers of the same type in both, such as strings?)")
    vals = [labels[v] for v in events.nodes]
    absent = [v for v, x in zip(events.nodes, vals) if _is_missing(x)]
    if absent:
        raise ValueError(f"the label of {len(absent)} nodes is missing (None, NaN, or empty), for example "
                         f"{absent[:3]}; give every node a label")
    vals = [x.item() if isinstance(x, np.generic) else x for x in vals]
    try:
        distinct = set(vals)
    except TypeError:
        raise TypeError("each label must be a single value, such as a string or an integer") from None
    names = sorted(distinct, key=lambda x: (str(type(x)), x) if not isinstance(x, str) else ("", x))
    index = {x: k for k, x in enumerate(names)}
    return np.array([index[x] for x in vals], dtype=np.int64), names


def compare(model: RHESBM, baseline: RHESBM) -> Comparison:
    """Compare two fitted models on the test period: the mean difference in the held-out log-likelihood per
    event (model minus baseline), with its standard error and one-sided p-value."""
    for m in (model, baseline):
        if not hasattr(m, "loglik_"):
            raise ValueError("fit both models first")
    if model._key != baseline._key:
        raise ValueError("the two models were fitted with different events, periods, n_controls, or seed, so they "
                         "were not evaluated on the same controls")
    return Comparison(model.loglik_, baseline.loglik_)
