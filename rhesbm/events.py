"""Reading events and splitting them into periods.

An event is a time stamp and a set of two or more nodes. Times are kept as integer milliseconds since
1970-01-01T00:00:00 UTC. Nodes are numbered internally in the order in which they become available
(ties broken by the order of the node table, or by their identifiers), and the risk set at time t
consists of the nodes that have become available at or before t.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import re
from fractions import Fraction
from collections.abc import Mapping
from numbers import Integral, Rational, Real
from pathlib import Path

import numpy as np

MS_PER_SECOND = 1_000
MS_PER_MINUTE = 60_000
MS_PER_HOUR = 3_600_000
MS_PER_DAY = 86_400_000
MS_PER_WEEK = 7 * MS_PER_DAY
MS_PER_YEAR = 31_557_600_000          # 365.25 days
MS_PER_MONTH = MS_PER_YEAR // 12      # 30.4375 days

CALENDAR_UNITS = ("hour", "day", "week", "month", "year")

_DURATION_UNITS = {
    "ms": 1, "s": MS_PER_SECOND, "sec": MS_PER_SECOND, "second": MS_PER_SECOND, "seconds": MS_PER_SECOND,
    "min": MS_PER_MINUTE, "minute": MS_PER_MINUTE, "minutes": MS_PER_MINUTE,
    "h": MS_PER_HOUR, "hour": MS_PER_HOUR, "hours": MS_PER_HOUR,
    "d": MS_PER_DAY, "day": MS_PER_DAY, "days": MS_PER_DAY,
    "w": MS_PER_WEEK, "wk": MS_PER_WEEK, "week": MS_PER_WEEK, "weeks": MS_PER_WEEK,
    "mo": MS_PER_MONTH, "month": MS_PER_MONTH, "months": MS_PER_MONTH,
    "y": MS_PER_YEAR, "yr": MS_PER_YEAR, "year": MS_PER_YEAR, "years": MS_PER_YEAR,
}
# Units used to write a duration, largest first
_DURATION_NAMES = (("y", MS_PER_YEAR), ("mo", MS_PER_MONTH), ("w", MS_PER_WEEK), ("d", MS_PER_DAY),
                   ("h", MS_PER_HOUR), ("min", MS_PER_MINUTE), ("s", MS_PER_SECOND), ("ms", 1))
_TIME_UNITS = {"ms": 1, "s": MS_PER_SECOND, "min": MS_PER_MINUTE, "h": MS_PER_HOUR, "d": MS_PER_DAY}

_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-z]+)\s*$")
_NUMBER = re.compile(r"^\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*$")
_ISO = re.compile(
    r"^\s*(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})"
    r"(?:[Tt ](?P<h>\d{2}):(?P<mi>\d{2})(?::(?P<s>\d{2})(?:[.,](?P<f>\d+))?)?)?"
    r"\s*(?P<tz>[Zz]|[+-]\d{2}(?::?\d{2})?)?\s*$")
_EPOCH_ORDINAL = _dt.date(1970, 1, 1).toordinal()
_EPOCH = _dt.datetime(1970, 1, 1)
_ONE_MS = _dt.timedelta(milliseconds=1)
# time stamps must lie in the years 1 to 9999
_FIRST_MS = (_dt.date(1, 1, 1).toordinal() - _EPOCH_ORDINAL) * 86_400_000
_LAST_MS = (_dt.date(9999, 12, 31).toordinal() + 1 - _EPOCH_ORDINAL) * 86_400_000


def _is_missing(value) -> bool:
    """None, NaN, NaT, pandas NA, or a string of white space only."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (float, np.floating)):
        return math.isnan(value)
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
    return type(value).__name__ in ("NAType", "NaTType")


def check_int(value, name: str, minimum: int) -> int:
    """`value` as an int of at least `minimum` (a whole float such as 4.0 is accepted; a bool is not)."""
    try:
        ok = not isinstance(value, (bool, np.bool_)) and int(value) == value and value >= minimum
    except (TypeError, ValueError, OverflowError):
        ok = False
    if not ok:
        raise ValueError(f"{name} must be a whole number of at least {minimum}: {value!r}")
    return int(value)


# ---------------------------------------------------------------------------
# Durations and time stamps
# ---------------------------------------------------------------------------

def duration_ms(value, what: str = "duration") -> int:
    """Convert a duration, such as "10min", "3h", "1d", "1w", "1mo", "1y", or a timedelta, to milliseconds.

    A year is 365.25 days and a month is a twelfth of a year.
    """
    if isinstance(value, _dt.timedelta):
        q, r = divmod(value, _ONE_MS)
        if r:
            raise ValueError(f"{what} {value!r} is not a whole number of milliseconds")
        ms = q
    elif isinstance(value, str):
        m = _DURATION.match(value.lower())
        if m is None:
            raise ValueError(f"{what} {value!r}: write a number and a unit, such as '10min', '3h', '1d', "
                             "'1w', '1mo', or '1y'")
        number, unit = m.groups()
        if unit == "m":
            raise ValueError(f"{what} {value!r}: 'm' is ambiguous; write 'min' for minutes or 'mo' for months")
        if unit not in _DURATION_UNITS:
            raise ValueError(f"{what} {value!r}: unknown unit {unit!r}; use ms, s, min, h, d, w, mo, or y")
        exact = Fraction(number) * _DURATION_UNITS[unit]
        if exact.denominator != 1:
            raise ValueError(f"{what} {value!r} is not a whole number of milliseconds")
        ms = int(exact)
    else:
        raise TypeError(f"{what} must be a string such as '1d' or a datetime.timedelta: {value!r}")
    if ms <= 0:
        raise ValueError(f"{what} must be positive: {value!r}")
    return int(ms)


def format_duration(ms) -> str:
    """Write a duration in milliseconds with the largest unit that divides it, such as "10 min" or "3 mo".

    None is written as "inf" (no decay).
    """
    if ms is None:
        return "inf"
    ms = int(ms)
    for name, size in _DURATION_NAMES:
        if ms % size == 0:
            return f"{ms // size} {name}"
    return f"{ms} ms"   # pragma: no cover


def _iso_to_ms(s: str) -> int:
    m = _ISO.match(s)
    if m is None:
        raise ValueError(f"time stamp {s!r} is not an ISO 8601 date or date-time, such as 2024-04-01 or "
                         "2024-04-01T10:00:00")
    try:
        day = int(np.datetime64(f"{m['y']}-{m['mo']}-{m['d']}", "D").astype(np.int64))
    except ValueError:
        raise ValueError(f"time stamp {s!r} is not a valid date") from None
    ms = day * MS_PER_DAY
    if m["h"] is not None:
        h, mi, sec = int(m["h"]), int(m["mi"]), int(m["s"] or 0)
        if h > 23 or mi > 59 or sec > 59:
            raise ValueError(f"time stamp {s!r} has an invalid time of day")
        ms += h * MS_PER_HOUR + mi * MS_PER_MINUTE + sec * MS_PER_SECOND
        f = m["f"] or ""
        if f[3:].strip("0"):
            raise ValueError(f"time stamp {s!r} has a fraction of a millisecond, which is not supported")
        ms += int(f[:3].ljust(3, "0")) if f else 0
    tz = m["tz"]
    if tz and tz not in ("Z", "z"):
        sign = 1 if tz[0] == "+" else -1
        digits = tz[1:].replace(":", "")
        hours, minutes = int(digits[:2]), int(digits[2:] or 0)
        if hours > 23 or minutes > 59:
            raise ValueError(f"time stamp {s!r} has an invalid time zone offset")
        ms -= sign * (hours * MS_PER_HOUR + minutes * MS_PER_MINUTE)
    return ms


def _number_to_ms(value, time_unit: str) -> int:
    """A number in `time_unit` as integer milliseconds. Integers, fractions, and decimal strings are converted
    exactly; a float is rounded to the nearest millisecond when it differs from it only by rounding error."""
    if time_unit is None:
        hint = ""
        if isinstance(value, str) and re.fullmatch(r"\s*\d{8}\s*", value):
            hint = "; if it is a date written as YYYYMMDD, write it as YYYY-MM-DD"
        elif isinstance(value, str) and re.fullmatch(r"\s*\d{4}\s*", value):
            hint = "; if it is a year, write it as a date, such as YYYY-01-01"
        raise ValueError(f"time stamp {value!r} is a number: pass time_unit, such as time_unit='s' for seconds "
                         f"since 1970-01-01 UTC{hint}")
    if time_unit not in _TIME_UNITS:
        raise ValueError(f"time_unit must be one of {list(_TIME_UNITS)}: {time_unit!r}")
    unit = _TIME_UNITS[time_unit]
    if isinstance(value, str) or isinstance(value, Rational):
        exact = Fraction(value.strip() if isinstance(value, str) else value) * unit
        if exact.denominator != 1:
            raise ValueError(f"time stamp {value!r} {time_unit} is not a whole number of milliseconds")
        return int(exact)
    if isinstance(value, (np.float16, np.float32)):
        raise ValueError(f"time stamp {value!r} is a {np.dtype(type(value)).itemsize * 8}-bit float, which cannot "
                         "hold time stamps precisely (seconds since 1970 in steps of 128 s for 32 bits); convert the "
                         "times to 64-bit floats or integers")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"time stamp {value!r} is not finite")
    ms = x * unit
    whole = round(ms)
    if abs(ms - whole) > 8 * math.ulp(ms) + 1e-9:
        raise ValueError(f"time stamp {value!r} {time_unit} is not a whole number of milliseconds")
    return int(whole)


def to_ms(value, time_unit: str | None = None) -> int:
    """Convert one time stamp to integer milliseconds since 1970-01-01T00:00:00 UTC.

    Accepts ISO 8601 strings (a time zone is converted to UTC; no time zone means UTC), datetime and date
    objects, numpy datetime64 values, pandas Timestamps, and numbers with `time_unit` ("ms", "s", "min",
    "h", or "d", counted from 1970-01-01 UTC). With `time_unit`, a string that is a number, such as
    "1711965600" in a CSV file, is read as a number.
    """
    if _is_missing(value):
        raise ValueError("a time stamp is missing")
    if type(value).__name__ == "Timestamp" and hasattr(value, "to_datetime64"):     # pandas, any year (UTC)
        value = value.to_datetime64()
    if isinstance(value, str):
        if _NUMBER.match(value):
            return _number_to_ms(value, time_unit)
        return _iso_to_ms(value)
    if isinstance(value, np.datetime64):
        ms = value.astype("datetime64[ms]")
        if ms.astype(value.dtype) != value:
            raise ValueError(f"time stamp {value} has a fraction of a millisecond, which is not supported")
        return int(ms.astype(np.int64))
    if isinstance(value, _dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(_dt.timezone.utc).replace(tzinfo=None)
        q, r = divmod(value - _EPOCH, _ONE_MS)
        if r:
            raise ValueError(f"time stamp {value} has a fraction of a millisecond, which is not supported")
        return q
    if isinstance(value, _dt.date):
        return (value.toordinal() - _EPOCH_ORDINAL) * MS_PER_DAY
    if isinstance(value, (Integral, Real)) and not isinstance(value, (bool, np.bool_)):
        return _number_to_ms(int(value) if isinstance(value, Integral) else value, time_unit)
    raise TypeError(f"cannot read time stamp {value!r} ({type(value).__name__})")


def _is_number(value) -> bool:
    """Whether a time stamp is a number (or a string that is a number)."""
    if isinstance(value, str):
        return bool(_NUMBER.match(value))
    return isinstance(value, (Integral, Real)) and not isinstance(value, (bool, np.bool_))


def format_time(ms: int, step: int = 1) -> str:
    """Write a time in milliseconds as an ISO 8601 string, as a date if `step` and the time are whole days,
    to the second if they are whole seconds, and to the millisecond otherwise (any year, as numpy writes it)."""
    ms = int(ms)
    t = np.datetime64(ms, "ms")
    if ms % MS_PER_DAY == 0 and step % MS_PER_DAY == 0:
        return str(np.datetime_as_string(t, unit="D"))
    if ms % MS_PER_SECOND == 0 and step % MS_PER_SECOND == 0:
        return str(np.datetime_as_string(t, unit="s"))
    return str(np.datetime_as_string(t, unit="ms"))


def _unit_start(ms: int, unit: str) -> int:
    """Start (UTC) of the calendar unit that contains the time `ms`."""
    if unit == "hour":
        return ms - ms % MS_PER_HOUR
    if unit == "day":
        return ms - ms % MS_PER_DAY
    day = ms // MS_PER_DAY
    if unit == "week":                       # weeks start on Monday; 1970-01-01 was a Thursday
        return (day - (day + 3) % 7) * MS_PER_DAY
    date = _dt.date.fromordinal(day + _EPOCH_ORDINAL)
    if unit == "month":
        date = date.replace(day=1)
    else:
        date = date.replace(month=1, day=1)
    return (date.toordinal() - _EPOCH_ORDINAL) * MS_PER_DAY


_UNIT_SPAN = {"hour": MS_PER_HOUR, "day": MS_PER_DAY, "week": MS_PER_WEEK}


def _unit_end(start: int, unit: str) -> int:
    """The end of the unit of time that starts at `start`: the next calendar unit, or start + the length."""
    if unit in ("month", "year"):                # numpy, which goes beyond the year 9999
        t = np.datetime64(start, "ms").astype("datetime64[M]" if unit == "month" else "datetime64[Y]") + 1
        return int(t.astype("datetime64[ms]").astype(np.int64))
    if unit in CALENDAR_UNITS:
        return _unit_start(start + _UNIT_SPAN[unit], unit)
    return start + duration_ms(unit, "unit")


def _unit_name(unit: str) -> str:
    """A calendar unit ("hour", "day", "week", "month", or "year"; plurals accepted) or a length such as "30d"."""
    u = unit.strip().lower()
    if u in CALENDAR_UNITS:
        return u
    if u.endswith("s") and u[:-1] in CALENDAR_UNITS:
        return u[:-1]
    if not any(c.isdigit() for c in u):
        raise ValueError(f"unit {unit!r}: give a calendar unit ('hour', 'day', 'week', 'month', or 'year') or a "
                         "length counted back from the end of the data, such as '30d' or '1y'")
    duration_ms(u, "unit")
    return u


def _natural_key(ids):
    """Sort key for node identifiers: numerically if all are integers or digit strings, otherwise as strings."""
    if all(isinstance(v, Integral) and not isinstance(v, bool) for v in ids):
        return lambda v: (0, int(v))
    if all(isinstance(v, str) and v.isdigit() for v in ids):
        return lambda v: (len(v.lstrip("0")) or 1, v.lstrip("0") or "0", v)
    return lambda v: (str(v),)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

class Events:
    """A sequence of events, each with a time stamp and a set of two or more nodes.

    Use `read_events()` to create it. Attributes:

    - `nodes`: the node identifiers, in the internal order (by the time at which they become available)
    - `times`: the time stamps of the events (numpy datetime64 in milliseconds, UTC), in increasing order
    - `available_from`: the time at which each node becomes available (datetime64)
    - `step`: the time step of the records in milliseconds (the greatest common divisor of the differences
      between the time stamps and the first one)
    - `dropped`: the numbers of rows or events that were left out, by reason
    - `adjusted`: the numbers of kept events that were changed (a node listed twice kept once) and of missing
      node identifiers that were skipped
    """

    def __init__(self, nodes, times_ms, ptr, members, available_ms, dropped=None, node_attributes=None,
                 time_unit=None, adjusted=None):
        self.nodes = list(nodes)
        self.time_unit = time_unit          # the unit of numeric time stamps, used for numeric boundaries too
        self._t = np.ascontiguousarray(times_ms, dtype=np.int64)
        self._ptr = np.ascontiguousarray(ptr, dtype=np.int64)
        self._members = np.ascontiguousarray(members, dtype=np.int64)
        self._available = np.ascontiguousarray(available_ms, dtype=np.int64)
        self.dropped = dict(dropped or {})
        self.adjusted = dict(adjusted or {})
        self.node_attributes = dict(node_attributes or {})
        if len(self._t) == 0:
            raise ValueError("no event is left after reading")
        if np.any(np.diff(self._t) < 0):
            raise ValueError("the events are not in the order of their time stamps")
        diffs = np.diff(np.unique(self._t))
        self.step = int(np.gcd.reduce(diffs)) if len(diffs) else 1
        self._index = {v: i for i, v in enumerate(self.nodes)}
        # number of nodes available at the time of each event (a prefix of the internal order)
        self._n_available = np.searchsorted(self._available, self._t, side="right").astype(np.int64)
        # time of the first event of each node (the largest int64 for a node without events)
        self._first_event = np.full(len(self.nodes), np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(self._first_event, self._members, np.repeat(self._t, np.diff(self._ptr)))

    # -- basic views --------------------------------------------------------
    def __len__(self) -> int:
        return len(self._t)

    @property
    def times(self) -> np.ndarray:
        return self._t.astype("datetime64[ms]")

    @property
    def available_from(self) -> np.ndarray:
        return self._available.astype("datetime64[ms]")

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self._ptr)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def event(self, i: int) -> tuple:
        """The time stamp and the node identifiers of event i."""
        idx = self._members[self._ptr[i]:self._ptr[i + 1]]
        return self.times[i], [self.nodes[j] for j in idx]

    def _fmt(self, ms) -> str:
        return format_time(ms, self.step)

    def __repr__(self) -> str:
        return (f"<rhesbm.Events: {len(self):,} events on {self.n_nodes:,} nodes, "
                f"{self._fmt(self._t[0])} to {self._fmt(self._t[-1])}>")

    def __str__(self) -> str:
        sizes = self.sizes
        counts = np.bincount(sizes)
        parts = [f"{s}: {counts[s]:,}" for s in range(2, min(len(counts), 6))]
        if len(counts) > 6:
            parts.append(f"6 or more: {int(counts[6:].sum()):,}")
        lines = [f"Events: {len(self):,} events on {self.n_nodes:,} nodes",
                 f"  Time span    {self._fmt(self._t[0])} to {self._fmt(self._t[-1])} "
                 f"(time stamps in steps of {format_duration(self.step)})",
                 f"  Event sizes  {int(sizes.min())} to {int(sizes.max())} nodes (mean {sizes.mean():.2f}); "
                 + ", ".join(parts)]
        dropped = [f"{n:,} {why}" for why, n in self.dropped.items() if n]
        lines.append("  Left out     " + ("; ".join(dropped) if dropped else "none"))
        adjusted = [f"{n:,} {why}" for why, n in self.adjusted.items() if n]
        if adjusted:
            lines.append("  Adjusted     " + "; ".join(adjusted))
        for k in range(min(3, len(self))):
            _, ids = self.event(k)
            shown = ", ".join(str(v) for v in ids[:6]) + (", ..." if len(ids) > 6 else "")
            lines.append(f"  {'Examples' if k == 0 else '':<12} {self._fmt(self._t[k])}  {{{shown}}}")
        return "\n".join(lines)

    # -- periods ------------------------------------------------------------
    def default_end(self) -> int:
        """The end of the data in milliseconds: one time step after the last time stamp."""
        return int(self._t[-1]) + self.step

    def periods(self, unit, burn_in: int | None = None, end=None) -> "Periods":
        """Split the events into the burn-in, training, validation, and test periods.

        Two forms, as the `bins` of `numpy.histogram`:

        - `events.periods(unit, burn_in=...)`: whole units of time, as in the paper. `unit` is a calendar
          unit ("hour", "day", "week", "month", or "year"; weeks start on Monday, UTC) or a length, such as
          "200d", "1y", or a datetime.timedelta, counted back from the end of the data. Units without events
          are skipped. The first `burn_in` units form the burn-in period, the last unit the test period, the
          two units before it the validation period, and the units in between the training period. `end`
          leaves out the events at or after it (by default, the data end one time step after the last time
          stamp). Without `burn_in`, the result lists the units, for choosing `burn_in`.
        - `events.periods([b0, b1, ..., end])`: your own boundaries, in increasing order: the start of the
          training period, the start of each validation unit, the start of the test period, and the end. The
          events before the first boundary form the burn-in period, and those at or after the last are not
          used. The boundaries are written like the time stamps (numbers in the unit `time_unit` of
          `read_events()` if the time stamps were numbers). To cut at the time of event i, use
          `events.times[i]`; all events with that time stamp then belong to the later period.

        An event at a boundary belongs to the later period.
        """
        if isinstance(unit, _dt.timedelta):
            unit = format_duration(duration_ms(unit, "unit")).replace(" ", "")
        if isinstance(unit, str):
            unit = _unit_name(unit)
            if burn_in is None:
                units = self._units(unit, end)
                return Periods(self, None, unit=unit, units=units)
            return self._unit_periods(unit, burn_in, end)
        if unit is None or isinstance(unit, (Integral, Real)):
            raise TypeError(f"give a unit of time, such as 'week' or '30d', or a list of boundaries: {unit!r}")
        if burn_in is not None or end is not None:
            raise ValueError("with a list of boundaries, give the end as the last boundary; burn_in and end "
                             "are for units of time")
        return Periods(self, [self._time(b) for b in unit])

    def _time(self, value) -> int:
        """A time given by the user, read like the time stamps (numbers in the unit of the numeric time stamps)."""
        if isinstance(value, (Integral, Real)) and not isinstance(value, bool) and self.time_unit is None:
            raise ValueError(f"the boundary {value!r} is a number, but the time stamps were not; give a date or a "
                             "date-time, such as '2024-01-01' or events.times[i]")
        return to_ms(value, self.time_unit)

    def _units(self, unit: str, end) -> list:
        """The units of time with events: a list of (start, end) in milliseconds."""
        end_ms = self.default_end() if end is None else self._time(end)
        t = self._t[self._t < end_ms]
        if len(t) == 0:
            raise ValueError("no event before the end")
        if unit in CALENDAR_UNITS:
            starts = sorted({_unit_start(int(x), unit) for x in np.unique(t)})
        else:
            length = duration_ms(unit, "unit")
            k = (end_ms - 1 - np.unique(t)) // length + 1        # unit k is [end - k L, end - (k-1) L)
            starts = sorted(int(end_ms - kk * length) for kk in np.unique(k))
        bounds = starts[1:] + [end_ms]
        return list(zip(starts, bounds))

    def _unit_periods(self, unit: str, burn_in: int, end) -> "Periods":
        if isinstance(burn_in, bool) or not isinstance(burn_in, Integral) or burn_in < 0:
            raise ValueError(f"burn_in must be a non-negative whole number of units: {burn_in!r}")
        units = self._units(unit, end)
        n = len(units)
        if n < burn_in + 4:
            raise ValueError(f"the data have {n} units of {unit!r} with events; burn_in={burn_in} leaves "
                             f"{n - burn_in}, and the training, validation (two units), and test periods need "
                             f"at least four")
        bounds = [units[burn_in][0], units[n - 3][0], units[n - 2][0], units[n - 1][0], units[n - 1][1]]
        return Periods(self, bounds, unit=unit, burn_in=burn_in, units=units)


# ---------------------------------------------------------------------------
# Periods
# ---------------------------------------------------------------------------

class Periods:
    """The burn-in, training, validation, and test periods of a set of events (see `Events.periods`).

    `boundaries` are, in milliseconds: the start of the training period, the start of each validation
    unit, the start of the test period, and the end.
    """

    def __init__(self, events: Events, boundaries, unit: str | None = None, burn_in: int | None = None, units=None):
        self.unit, self.burn_in, self._units = unit, burn_in, units
        self._events = events
        self.boundaries = None if boundaries is None else [int(b) for b in boundaries]
        if self.boundaries is not None:
            self._check(events)

    @property
    def is_split(self) -> bool:
        return self.boundaries is not None

    @property
    def n_validation(self) -> int:
        return len(self.boundaries) - 3

    @property
    def train_start(self) -> int:
        return self.boundaries[0]

    @property
    def validation_starts(self) -> list:
        return self.boundaries[1:-2]

    @property
    def test_start(self) -> int:
        return self.boundaries[-2]

    @property
    def end(self) -> int:
        return self.boundaries[-1]

    def intervals(self) -> list:
        """[(role, start, end)] of the training period, each validation unit, and the test period."""
        b = self.boundaries
        out = [("training", b[0], b[1])]
        out += [(f"validation {k}", b[k], b[k + 1]) for k in range(1, len(b) - 2)]
        out.append(("test", b[-2], b[-1]))
        return out

    def _check(self, events: Events) -> None:
        b = self.boundaries
        if len(b) < 4:
            raise ValueError("give at least four boundaries: the start of the training period, the start of "
                             "a validation unit, the start of the test period, and the end")
        if any(x >= y for x, y in zip(b, b[1:])):
            raise ValueError("the boundaries must increase: " + ", ".join(events._fmt(x) for x in b))
        t = events._t
        n_val = 0
        for role, s, e in self.intervals():
            n = int(np.searchsorted(t, e, side="left") - np.searchsorted(t, s, side="left"))
            if n == 0:
                raise ValueError(f"the {role} period [{events._fmt(s)}, {events._fmt(e)}) has no event")
            if role == "test" and n < 2:
                raise ValueError(f"the test period [{events._fmt(s)}, {events._fmt(e)}) has one event; the "
                                 "comparison of the models on the test period needs at least two")
            n_val += n if role.startswith("validation") else 0
        if n_val < 2:
            raise ValueError("the validation period has one event; the selection needs at least two")
        # an event can be compared with controls only if more nodes are available than it has
        lo, hi = np.searchsorted(t, [b[0], b[-1]], side="left")
        bad = np.flatnonzero(events._n_available[lo:hi] <= np.diff(events._ptr)[lo:hi])
        if len(bad):
            i = int(lo + bad[0])
            raise ValueError(f"the event at {events._fmt(t[i])} has {int(events._ptr[i + 1] - events._ptr[i])} nodes, "
                             f"and only {int(events._n_available[i])} nodes are available at its time, so it cannot "
                             "be compared with other sets of nodes; start the training period later (a larger "
                             "burn_in), or give the times at which nodes become available in a node table")

    def counts(self, events: Events | None = None) -> list:
        """Rows of the table: (role, start, end, number of events, number of events with a new node, that is,
        a node whose first event is in the period). A node new in the test period has no estimated block."""
        ev = events or self._events
        t = ev._t
        rows = []
        if not self.is_split:
            # the end of each unit itself (a later unit starts after a gap when the units between have no event)
            for s, e in self._units:
                e = min(e, _unit_end(s, self.unit))
                rows.append(("", s, e) + self._count(ev, s, e))
            return rows
        b = self.boundaries
        first = int(t[0])
        if first < b[0]:
            rows.append(("burn-in", first, b[0]) + self._count(ev, first, b[0]))
        for role, s, e in self.intervals():
            rows.append((role, s, e) + self._count(ev, s, e))
        if t[-1] >= b[-1]:
            rows.append(("not used", b[-1], int(t[-1]) + ev.step) + self._count(ev, b[-1], int(t[-1]) + ev.step))
        return rows

    @staticmethod
    def _count(ev: Events, s: int, e: int):
        """(events in [s, e), events in [s, e) with a node whose first event is at or after s)."""
        lo, hi = np.searchsorted(ev._t, [s, e], side="left")
        if hi <= lo:
            return 0, 0
        seg = ev._members[ev._ptr[lo]:ev._ptr[hi]]
        new_member = (ev._first_event[seg] >= s).astype(np.int64)
        per_event = np.add.reduceat(new_member, ev._ptr[lo:hi] - ev._ptr[lo])
        return int(hi - lo), int(np.count_nonzero(per_event))

    def __str__(self) -> str:
        ev = self._events
        rows = self.counts()
        head = (f"Units of {self.unit!r} with events" if not self.is_split else
                f"Periods{'' if self.unit is None else f' (units of {self.unit!r}, burn_in={self.burn_in})'}")
        lines = [head, f"  {'period':<14}{'start':<26}{'end':<26}{'events':>9}  with a new node"]
        shown = rows
        if not self.is_split and len(rows) > 30:
            shown = rows[:5] + [None] + rows[-10:]
        for r in shown:
            if r is None:
                lines.append(f"  ... ({len(rows) - 15} units not shown)")
                continue
            role, s, e, n, new = r
            share = "" if role == "burn-in" else f"{new / n:6.1%}" if n else ""
            lines.append(f"  {role:<14}{ev._fmt(s):<26}{ev._fmt(e):<26}{n:>9,}  {share}")
        lines.append("  with a new node: the share of the events with a node whose first event is in the period")
        if not self.is_split:
            lines.append("  units without events are not listed")
            lines.append(f"  {len(rows)} units; choose burn_in, the number of units at the start whose events "
                         "only build up the history")
        return "\n".join(lines)

    __repr__ = __str__

    def to_list(self) -> list:
        """The boundaries as ISO 8601 strings."""
        return [self._events._fmt(b) for b in self.boundaries]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def _node_id(x):
    """A node identifier as kept: strings without surrounding white space, numpy integers as int, and whole
    floats (such as 101.0 from a column with missing values) as int."""
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return int(x)
    return x


def _split_cell(cell, sep, one_node: bool):
    """The node identifiers in a cell and the number of missing identifiers skipped. A cell is a string of
    identifiers separated by `sep` (one identifier if `sep` is None) or a list; in a table with one row per node
    (event_col), it can also be a single identifier, such as an integer. In such a table, a cell without an
    identifier counts as one missing identifier."""
    if isinstance(cell, str):
        ids = ([cell.strip()] if cell.strip() else []) if sep is None else [x.strip() for x in cell.split(sep)
                                                                            if x.strip()]
        return ids, int(one_node and not ids)
    if isinstance(cell, (list, tuple, set, frozenset, np.ndarray)):
        out, missing = [], 0
        for x in cell:
            if _is_missing(x):
                missing += 1
            else:
                out.append(_node_id(x))
        return out, missing
    if _is_missing(cell):
        return [], int(one_node)
    if one_node and isinstance(cell, (Integral, Real)) and not isinstance(cell, (bool, np.bool_)):
        return [_node_id(cell)], 0
    hint = ("; if each row holds one node of an event, pass event_col, the column that identifies the event"
            if not one_node and isinstance(cell, (Integral, Real)) else "")
    raise TypeError(f"cannot read the nodes of an event from {cell!r} ({type(cell).__name__}){hint}")


def _strip_keys(r):
    """A row with the white space around its column names removed (a header such as "time, nodes")."""
    if all(not isinstance(k, str) or k == k.strip() for k in r):
        return r
    return {k.strip() if isinstance(k, str) else k: v for k, v in r.items()}


def _frame_locations(df):
    """Location of row k of a DataFrame: its position and its index label."""
    labels = list(df.index)
    return lambda k: f"row {k} (index {labels[k]!r})"


def _rows_from_table(rows, time_col, nodes_col, event_col, sep, where, line_of):
    """rows: an iterable of dict-like rows. Returns (events, number of missing node identifiers skipped, number
    of rows without an event identifier). Each event is (time values, node list, label, location), where the
    time values are those of the rows of the event (one row unless `event_col` groups rows)."""
    out, groups = [], {}
    missing = no_id = 0
    for k, r in enumerate(rows):
        loc = f"{where}, {line_of(k)}"
        if not isinstance(r, Mapping):
            raise ValueError(f"{loc} is not a row with named columns: {r!r} (do the events mix rows and (time, "
                             "nodes) pairs?)")
        if None in r:                                   # csv.DictReader: more fields than the header
            raise ValueError(f"{loc}: the row has more fields than the header; put a cell that contains the "
                             "delimiter in quotes, or separate the nodes in the cell with another sep")
        r = _strip_keys(r)
        try:
            tv, cell = r[time_col], r[nodes_col]
        except KeyError as err:
            raise ValueError(f"{where}: no column {err.args[0]!r}; the columns are {list(r)}; pass time_col and "
                             "nodes_col") from None
        try:
            ids, miss = _split_cell(cell, sep, one_node=event_col is not None)
        except TypeError as err:
            raise TypeError(f"{loc}: {err}") from None
        missing += miss
        if event_col is None:
            out.append(([tv], ids, k, loc))
            continue
        try:
            eid = r[event_col]
        except KeyError:
            raise ValueError(f"{where}: no column {event_col!r} (event_col); the columns are {list(r)}") from None
        if _is_missing(eid):
            no_id += 1
            continue
        eid = _node_id(eid)
        if eid not in groups:
            groups[eid] = ([], [], eid, f"{where}, event {eid!r}")
            out.append(groups[eid])
        groups[eid][0].append(tv)
        groups[eid][1].extend(ids)
    return out, missing, no_id


def _rows_from_pairs(items, sep, where, line_of):
    """(time, nodes) pairs. Returns (events as in _rows_from_table, number of missing node identifiers skipped)."""
    rows, missing = [], 0
    for k, item in enumerate(items):
        loc = f"{where}, {line_of(k)}"
        if isinstance(item, Mapping):
            raise ValueError(f"{loc} is a row with named columns, but the first item is a (time, nodes) pair; do not "
                             "mix rows and pairs")
        try:
            tv, cell = item
        except (TypeError, ValueError):
            raise ValueError(f"{loc} is not a (time, nodes) pair: {item!r}") from None
        try:
            ids, miss = _split_cell(cell, sep, one_node=False)
        except TypeError as err:
            raise TypeError(f"{loc}: {err}") from None
        missing += miss
        rows.append(([tv], ids, k, loc))
    return rows, missing


def _read_hif(d, time_col, where):
    """XGI-DATA (HIF) JSON: hyperedges with a time stamp. Returns rows sorted as the paper did: by time,
    then by the edge identifier as a string."""
    key = time_col if time_col not in (None, "time") else "timestamp"
    ts, no_time = {}, 0
    for e in d.get("edges", []):
        t = (e.get("attrs") or {}).get(key)
        if t is None:
            no_time += 1
        else:
            ts[e["edge"]] = t
    if not ts:
        raise ValueError(f"no hyperedge has the attribute {key!r}; this hypergraph has no time stamps")
    mem = {}
    for inc in d["incidences"]:
        if inc["edge"] in ts:
            mem.setdefault(inc["edge"], set()).add(str(inc["node"]))
    rows = [([ts[e]], sorted(s), str(e), f"{where}, hyperedge {e!r}") for e, s in mem.items()]
    return rows, no_time


def _read_source(source, time_col, nodes_col, event_col, sep):
    """Returns (events, dropped counts, adjusted counts, sort rule); events as in _rows_from_table."""
    dropped, adjusted = {}, {}

    def table(recs, where, line_of):
        rows, missing, no_id = _rows_from_table(recs, time_col, nodes_col, event_col, sep, where, line_of)
        if event_col is not None:
            dropped["rows without an event identifier"] = no_id
        adjusted["missing node identifiers (skipped)"] = missing
        return rows

    def pairs(items, where, line_of):
        if event_col is not None:
            raise ValueError(f"{where}: event_col is for tables with one row per node of an event; these are "
                             "(time, nodes) pairs")
        rows, missing = _rows_from_pairs(items, sep, where, line_of)
        adjusted["missing node identifiers (skipped)"] = missing
        return rows

    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in (".csv", ".tsv", ".txt"):
            delim = "\t" if suffix == ".tsv" else ","
            with open(path, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f, delimiter=delim)
                rows = table(reader, path.name, lambda k: f"line {reader.line_num}")
            return rows, dropped, adjusted, "input"
        if suffix in (".jsonl", ".ndjson"):
            recs, lines = [], []
            with open(path, encoding="utf-8") as f:
                for i, line in enumerate(f, 1):
                    if line.strip():
                        recs.append(json.loads(line))
                        lines.append(i)
            line_of = lambda k: f"line {lines[k]}"                       # noqa: E731
            if recs and not isinstance(recs[0], dict):
                return pairs(recs, path.name, line_of), dropped, adjusted, "input"
            return table(recs, path.name, line_of), dropped, adjusted, "input"
        if suffix == ".json":
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and "incidences" in d:
                if event_col is not None:
                    raise ValueError(f"{path.name}: event_col is for tables with one row per node of an event; "
                                     "an XGI-DATA hypergraph has one hyperedge per event")
                rows, no_time = _read_hif(d, time_col, path.name)
                dropped["hyperedges without a time stamp"] = no_time
                return rows, dropped, adjusted, "hif"
            if isinstance(d, list):
                line_of = lambda k: f"item {k}"                          # noqa: E731
                if d and not isinstance(d[0], dict):
                    return pairs(d, path.name, line_of), dropped, adjusted, "input"
                return table(d, path.name, line_of), dropped, adjusted, "input"
            raise ValueError(f"{path.name}: expected an XGI-DATA hypergraph or a list of events")
        raise ValueError(f"cannot read {path.name}: use a .csv, .tsv, .jsonl, or .json file")
    if hasattr(source, "columns") and hasattr(source, "to_dict"):        # pandas DataFrame
        return (table(source.to_dict("records"), "the DataFrame", _frame_locations(source)), dropped, adjusted,
                "input")
    if isinstance(source, (list, tuple)):
        line_of = lambda k: f"item {k}"                                  # noqa: E731
        if source and isinstance(source[0], dict):
            return table(source, "the list", line_of), dropped, adjusted, "input"
        return pairs(source, "the list", line_of), dropped, adjusted, "input"
    raise TypeError(f"cannot read events from {type(source).__name__}; give a file path, a DataFrame, or a "
                    "list of (time, nodes) pairs")


def _read_node_table(nodes, time_unit):
    """Returns (ids in table order, available_from in ms or None per node, attribute columns)."""
    if isinstance(nodes, (str, Path)):
        path = Path(nodes)
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
        recs, lines = [], []
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=delim)
            for r in reader:
                recs.append(r)
                lines.append(reader.line_num)
        where, line_of = path.name, (lambda k: f"line {lines[k]}")
    elif hasattr(nodes, "columns") and hasattr(nodes, "to_dict"):
        recs, where, line_of = nodes.to_dict("records"), "the node table", _frame_locations(nodes)
    elif isinstance(nodes, dict):
        recs = [{"id": k, "available_from": v} for k, v in nodes.items()]
        where, line_of = "the node table", (lambda k: f"node {recs[k]['id']!r}")
    else:
        recs, where, line_of = list(nodes), "the node table", (lambda k: f"record {k}")
    if not recs:
        raise ValueError(f"{where} is empty")
    for k, r in enumerate(recs):
        if not isinstance(r, Mapping):
            raise ValueError(f"{where}, {line_of(k)} is not a row with named columns: {r!r}")
    recs = [_strip_keys(r) for r in recs]
    if "id" not in recs[0]:
        raise ValueError(f"{where} needs a column 'id' with the node identifiers; its columns are {list(recs[0])}")
    ids, avail = [], []
    attrs = {k: [] for k in recs[0] if k not in ("id", "available_from", None)}
    seen = set()
    for k, r in enumerate(recs):
        loc = f"{where}, {line_of(k)}"
        if None in r:
            raise ValueError(f"{loc}: the row has more fields than the header")
        v = r["id"]
        if _is_missing(v):
            raise ValueError(f"{loc}: the node identifier (id) is missing")
        v = _node_id(v)
        if v in seen:
            raise ValueError(f"{where}: node {v!r} appears twice")
        seen.add(v)
        ids.append(v)
        a = r.get("available_from")
        if _is_missing(a):
            avail.append(None)
        else:
            try:
                avail.append(to_ms(a, time_unit))
            except (ValueError, TypeError, OverflowError) as err:
                raise type(err)(f"{loc}: {err}") from None
        for name in attrs:
            attrs[name].append(r.get(name))
    return ids, avail, attrs


def _check_range(times_ms) -> None:
    """Time stamps and availability times must lie in the years 1 to 9999 (others come from a wrong time_unit)."""
    if not times_ms:
        return
    lo, hi = min(times_ms), max(times_ms)
    if lo < _FIRST_MS or hi >= _LAST_MS:
        years = [1970 + x / MS_PER_YEAR for x in (lo, hi)]
        raise ValueError(f"the time stamps run from about the year {years[0]:,.0f} to about the year {years[1]:,.0f}, "
                         "outside the years 1 to 9999; check time_unit (for example, milliseconds read as seconds)")


def read_events(source, *, nodes=None, time_col: str = "time", nodes_col: str = "nodes",
                event_col: str | None = None, sep: str | None = None, time_unit: str | None = None) -> Events:
    """Read events, each with a time stamp and a set of two or more nodes.

    source: a CSV or TSV file (one event per row; or one row per node of an event, with `event_col`), a JSON
        Lines file, a JSON file with a list of events, an XGI-DATA JSON file (hyperedges with the attribute
        "timestamp"), a pandas DataFrame, a list of dicts (rows), or a list of (time, nodes) pairs.
    nodes: an optional node table (a CSV file, a DataFrame, a list of dicts, or {id: available_from}) with a
        column "id" and, optionally, "available_from", the time at which each node becomes available; by
        default a node becomes available at its first event (among the events that are kept). Its other columns
        are kept in `Events.node_attributes`, and its order breaks ties in the order of the nodes.
    time_col, nodes_col: the columns (or keys) of the time stamps and of the nodes. A cell of nodes is a
        string of identifiers separated by `sep` (white space around each one is removed) or a list.
    event_col: the column that identifies the event of each row, when each row holds one node of an event. A
        cell of nodes is then one identifier, such as "Ana Lopez" or an integer, unless `sep` is given.
    sep: the separator of the identifiers in a string cell; by default a space, and none with `event_col`.
    time_unit: for numeric time stamps (numbers, or numbers written in a CSV file), "ms", "s", "min", "h", or
        "d" since 1970-01-01 UTC.

    Time stamps are ISO 8601 dates or date-times; a time zone is converted to UTC, and no time zone means UTC.
    Events with the same time stamp do not enter each other's history. An event with fewer than two distinct
    nodes is left out, and so is an event with a node that is not yet available according to the node table,
    and a row without an event identifier (with `event_col`). A node listed twice in an event is kept once, and a
    missing node identifier (None, NaN, an empty string in a list, or an empty cell in a table with one row per
    node) is skipped; `print(events)` reports these numbers.
    """
    if sep is None and event_col is None:
        sep = " "
    rows, dropped, adjusted, rule = _read_source(source, time_col, nodes_col, event_col, sep)
    cache = {}
    parsed = []
    kinds = {}                       # True: a number, False: a date; with an example of each
    n_small = 0
    for tvs, ids, label, loc in rows:
        ts = []
        for tv in tvs:
            kinds.setdefault(_is_number(tv), tv)
            key = tv if isinstance(tv, (str, int, float)) else None
            if key is not None and key in cache:
                ts.append(cache[key])
                continue
            try:
                ms = to_ms(tv, time_unit)
            except (ValueError, TypeError, OverflowError) as err:
                raise type(err)(f"{loc}: {err}") from None
            ts.append(ms)
            if key is not None:
                cache[key] = ms
        t = ts[0]
        if any(x != t for x in ts):
            raise ValueError(f"the rows of event {label!r} (event_col) have different time stamps, "
                             f"{tvs[0]!r} and {next(v for v, x in zip(tvs, ts) if x != t)!r}. If one identifier "
                             "covers several events, such as the occurrences of a recurring meeting, make a new "
                             "identifier from it and the time stamp")
        uniq = list(dict.fromkeys(ids))
        if len(uniq) < 2:
            n_small += 1
            continue
        parsed.append((t, uniq, label, len(uniq) < len(ids)))
    if len(kinds) == 2:
        raise ValueError(f"the time stamps mix numbers and dates, for example {kinds[True]!r} and {kinds[False]!r}")
    if rule == "hif":
        parsed.sort(key=lambda r: (r[0], r[2], sorted(r[1])))
    else:
        parsed.sort(key=lambda r: r[0])          # stable: events with the same time stamp keep their order
    dropped["events with fewer than two distinct nodes"] = n_small

    # the node table, and the events left out because a node becomes available (by the table) after them
    if nodes is not None:
        table_ids, table_avail, attrs = _read_node_table(nodes, time_unit)
        known = set(table_ids)
        missing = [v for v in dict.fromkeys(v for _, ids, _, _ in parsed for v in ids) if v not in known]
        if missing:
            as_str = {str(v) for v in table_ids}
            if all(str(v) in as_str for v in missing[:20]):
                raise ValueError("the node identifiers of the events and of the node table have different types "
                                 f"(for example {missing[0]!r} in the events); make them both strings or both "
                                 "integers")
            raise ValueError(f"{len(missing)} nodes of the events are not in the node table, for example "
                             f"{missing[:3]}")
        explicit = {v: a for v, a in zip(table_ids, table_avail) if a is not None}
    else:
        explicit = {}
    kept, n_unavailable = [], 0
    for row in parsed:
        if any(explicit.get(v, row[0]) > row[0] for v in row[1]):
            n_unavailable += 1
        else:
            kept.append(row)
    # a node without a time in the node table becomes available at its first kept event
    first = {}
    for t, ids, _, _ in kept:
        for v in ids:
            if v not in first:
                first[v] = t
    if nodes is not None:
        avail = {}
        for v, a in zip(table_ids, table_avail):
            if a is not None:
                avail[v] = a
            elif v in first:
                avail[v] = first[v]
        base = [v for v in table_ids if v in avail]
        rank = {v: k for k, v in enumerate(table_ids)}
        attrs = {k: [col[rank[v]] for v in base] for k, col in attrs.items()}
    else:
        avail = dict(first)
        base = sorted(first, key=_natural_key(list(first)))
        attrs = {}
    _check_range([t for t, _, _, _ in parsed] + list(avail.values()))
    order = sorted(range(len(base)), key=lambda k: (avail[base[k]], k))
    node_ids = [base[k] for k in order]
    attrs = {name: [col[k] for k in order] for name, col in attrs.items()}
    index = {v: i for i, v in enumerate(node_ids)}
    available = np.array([avail[v] for v in node_ids], dtype=np.int64)

    times, ptr, members = [], [0], []
    n_dup = 0
    for t, ids, _, dup in kept:
        times.append(t)
        members.extend(sorted(index[v] for v in ids))
        ptr.append(len(members))
        n_dup += dup
    dropped["events with a node that was not yet available"] = n_unavailable
    adjusted = {"events with a node listed twice (kept once)": n_dup, **adjusted}
    if not times:
        reasons = "; ".join(f"{n:,} {why}" for why, n in dropped.items() if n) or "none"
        split = "each cell is one identifier" if sep is None else f"now {sep!r}"
        raise ValueError(f"no event is left of the {len(rows):,} read (left out: {reasons}). Check sep, the "
                         f"separator of the nodes in a cell ({split}); event_col, if each row holds one node of an "
                         "event; and time_col and nodes_col")
    numeric = list(kinds) == [True]
    return Events(node_ids, np.array(times, dtype=np.int64), np.array(ptr, dtype=np.int64),
                  np.array(members, dtype=np.int64), available, dropped, attrs,
                  time_unit=time_unit if numeric else None, adjusted=adjusted)
