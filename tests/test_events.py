import datetime as dt
import json

import numpy as np
import pytest

import rhesbm
from rhesbm.events import MS_PER_DAY, MS_PER_YEAR, duration_ms, format_duration, to_ms


def test_to_ms_formats():
    assert to_ms("1970-01-01") == 0
    assert to_ms("1970-01-02T00:00:01") == MS_PER_DAY + 1000
    assert to_ms("1970-01-01T09:00:00+09:00") == 0
    assert to_ms("1970-01-01T00:00:00Z") == 0
    assert to_ms("1970-01-01T00:00:00.250") == 250
    assert to_ms(dt.date(1970, 1, 2)) == MS_PER_DAY
    assert to_ms(dt.datetime(1970, 1, 1, 9, tzinfo=dt.timezone(dt.timedelta(hours=9)))) == 0
    assert to_ms(np.datetime64("1970-01-01T00:00:01")) == 1000
    assert to_ms(90, time_unit="s") == 90_000
    with pytest.raises(ValueError):
        to_ms(90)                                       # numbers need time_unit
    with pytest.raises(ValueError):
        to_ms("1970-01-01T00:00:00.0001")               # fractions of a millisecond
    with pytest.raises(ValueError):
        to_ms("03/04/2024")


def test_durations():
    assert duration_ms("10min") == 600_000
    assert duration_ms("1y") == MS_PER_YEAR
    assert duration_ms("3mo") == 3 * MS_PER_YEAR // 12
    assert duration_ms("0.25y") == 7_889_400_000
    assert duration_ms(dt.timedelta(hours=1)) == 3_600_000
    assert format_duration(600_000) == "10 min"
    assert format_duration(7_889_400_000) == "3 mo"
    assert format_duration(None) == "inf"
    with pytest.raises(ValueError):
        duration_ms("1m")                               # minutes or months?


def test_read_csv_formats(tmp_path):
    wide = tmp_path / "wide.csv"
    wide.write_text("time,nodes\n2024-04-01T10:00,ana ben chen\n2024-04-01T14:00,ana dev\n2024-04-01T15:00,eve\n")
    long = tmp_path / "long.csv"
    long.write_text("meeting,time,person\nm1,2024-04-01T10:00,ana\nm1,2024-04-01T10:00,ben\nm1,2024-04-01T10:00,chen\n"
                    "m2,2024-04-01T14:00,ana\nm2,2024-04-01T14:00,dev\n")
    a = rhesbm.read_events(wide)
    b = rhesbm.read_events(long, event_col="meeting", nodes_col="person")
    assert len(a) == len(b) == 2
    assert a.dropped["events with fewer than two distinct nodes"] == 1
    assert [a.event(i)[1] for i in range(2)] == [b.event(i)[1] for i in range(2)]
    assert np.array_equal(a.times, b.times)
    assert a.step == 4 * 3_600_000


def test_read_list_and_jsonl(tmp_path):
    ev = rhesbm.read_events([("2020-01-02", ["x", "y"]), ("2020-01-01", "x y z")])
    assert len(ev) == 2 and str(ev.times[0])[:10] == "2020-01-01"      # sorted by time
    p = tmp_path / "e.jsonl"
    p.write_text('{"time": "2020-01-01", "nodes": [1, 2, 3]}\n{"time": "2020-01-02", "nodes": [1, 2]}\n')
    ev2 = rhesbm.read_events(p)
    assert ev2.nodes == [1, 2, 3]


def test_event_col_rejects_mixed_times(tmp_path):
    p = tmp_path / "long.csv"
    p.write_text("m,time,person\nm1,2024-04-01,ana\nm1,2024-04-08,ben\n")
    with pytest.raises(ValueError, match="different time stamps"):
        rhesbm.read_events(p, event_col="m", nodes_col="person")


def test_node_table_availability_and_order(tmp_path):
    ev = rhesbm.read_events([("2020-01-03", "c d"), ("2020-01-01", "a b"), ("2020-01-02", "a c")],
                            nodes=[{"id": "d", "available_from": "2020-01-01"}, {"id": "c"}, {"id": "b"},
                                   {"id": "a"}, {"id": "e", "available_from": "2019-01-01"}])
    # e (never in an event, but available from 2019) comes first; then d, b, a (available 2020-01-01, in the order
    # of the table); then c (first event 2020-01-02)
    assert ev.nodes == ["e", "d", "b", "a", "c"]
    with pytest.raises(ValueError, match="different types"):
        rhesbm.read_events([("2020-01-01", [1, 2])], nodes=[{"id": "1"}, {"id": "2"}])


def test_unavailable_node_drops_event():
    ev = rhesbm.read_events([("2020-01-01", "a b"), ("2020-01-02", "a c")],
                            nodes=[{"id": "a"}, {"id": "b"}, {"id": "c", "available_from": "2021-01-01"}])
    assert len(ev) == 1 and ev.dropped["events with a node that was not yet available"] == 1


def _daily(n_days, per_day=3):
    rows = []
    for d in range(n_days):
        for k in range(per_day):
            rows.append((str(np.datetime64("2020-01-01") + np.timedelta64(d, "D")), [f"n{(d + k) % 7}", f"n{(d + 2 * k + 1) % 7}"]))
    return rhesbm.read_events(rows)


def test_periods_units_and_boundaries():
    ev = _daily(40)
    p = ev.periods("week", burn_in=2)
    # 2020-01-01 is a Wednesday: weeks start on Mondays
    assert ev._fmt(p.train_start) == "2020-01-13"
    assert len(p.validation_starts) == 2 and p.end == ev.default_end()
    q = ev.periods(p.to_list())
    assert q.boundaries == p.boundaries
    units = ev.periods("10d")
    assert len(units.counts()) == 4
    with pytest.raises(ValueError):
        ev.periods("week", burn_in=4)               # too few units left
    with pytest.raises(ValueError):
        ev.periods(["2020-01-10", "2020-01-05", "2020-02-01", "2020-02-05"])   # not increasing


def test_length_units_count_back_from_the_end():
    ev = _daily(20)
    p = ev.periods("5d", burn_in=0)
    assert ev._fmt(p.end) == "2020-01-21"           # one time step after the last time stamp
    assert ev._fmt(p.test_start) == "2020-01-16"


def test_numeric_time_stamps_and_boundaries():
    rows = [(60 * k, [f"n{k % 5}", f"n{(k + 2) % 5}"]) for k in range(100)]     # every minute, in seconds
    ev = rhesbm.read_events(rows, time_unit="s")
    assert ev.time_unit == "s" and ev.step == 60_000
    p = ev.periods([1200, 3000, 3600, 4800, 6000])                            # seconds, like the time stamps
    assert p.boundaries == [1_200_000, 3_000_000, 3_600_000, 4_800_000, 6_000_000]
    assert ev.periods("10min", burn_in=1).end == ev.default_end()
    dated = _daily(30)
    with pytest.raises(ValueError, match="is a number"):
        dated.periods([1, 2, 3, 4])
    assert dated.periods([dated.times[30], dated.times[60], dated.times[70], dated.times[80], "2020-02-01"]).n_validation == 2


# --- checks added before the first release (pre-publication review, 2026-12-26) ---------------------------

def test_csv_numeric_time_stamps_with_time_unit(tmp_path):
    t0 = 1711965600                                              # 2024-04-01T10:00:00 UTC, hourly events
    p = tmp_path / "t.csv"
    p.write_text("time,nodes\n" + "".join(f"{t0 + 3600 * k},ana {'ben chen dev'.split()[k % 3]}\n" for k in range(6)))
    q = tmp_path / "nodes.csv"
    q.write_text("id,available_from\nana,\nben,\nchen,\ndev,1704067200\n")
    ev = rhesbm.read_events(p, nodes=q, time_unit="s")
    assert ev.time_unit == "s" and str(ev.times[0]) == "2024-04-01T10:00:00.000"
    assert ev.nodes[0] == "dev"                                  # available from 2024-01-01
    h = 3600
    assert ev.periods([t0, t0 + 2 * h, t0 + 3 * h, t0 + 4 * h, t0 + 6 * h]).n_validation == 2
    with pytest.raises(ValueError, match="pass time_unit"):
        rhesbm.read_events(p)


def test_float_seconds_with_milliseconds():
    ev = rhesbm.read_events([(1711965600.123, ["a", "b"]), (0.1, ["a", "c"])], time_unit="s")
    assert sorted(ev._t.tolist()) == [100, 1_711_965_600_123]
    with pytest.raises(ValueError, match="whole number of milliseconds"):
        rhesbm.read_events([(0.0005, ["a", "b"])], time_unit="s")


def test_missing_values():
    ev = rhesbm.read_events([("2024-01-01", ["a", None, "b"]), ("2024-01-02", ["a", float("nan"), "c", ""])])
    assert ev.n_nodes == 3 and ev.adjusted["missing node identifiers (skipped)"] == 3
    with pytest.raises(ValueError, match="item 1: a time stamp is missing"):
        rhesbm.read_events([("2024-01-01", "a b"), (np.datetime64("NaT", "ms"), "a c")])
    with pytest.raises(ValueError, match="time stamp is missing"):
        rhesbm.read_events([("2024-01-01", "a b"), (float("nan"), "a c")], time_unit="s")


def test_event_col_with_integer_nodes_and_missing_identifiers():
    rows = [{"m": 1, "time": "2024-01-01", "who": 10}, {"m": 1, "time": "2024-01-01", "who": 11},
            {"m": None, "time": "2024-01-01", "who": 12}, {"m": 2, "time": "2024-01-02", "who": 10},
            {"m": 2, "time": "2024-01-02", "who": 12.0}]
    ev = rhesbm.read_events(rows, event_col="m", nodes_col="who")
    assert len(ev) == 2 and ev.nodes == [10, 11, 12]
    assert ev.dropped["rows without an event identifier"] == 1
    with pytest.raises(TypeError, match="pass event_col"):
        rhesbm.read_events([("2024-01-01", 10)])


def test_csv_rows_with_more_fields_than_the_header(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("time,nodes\n2024-04-01,a b\n2024-04-02,a,b\n")
    with pytest.raises(ValueError, match="line 3: the row has more fields"):
        rhesbm.read_events(p)


def test_no_event_left_names_the_reasons(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text('time,nodes\n2024-04-01,a;b\n2024-04-02,a;c\n')
    with pytest.raises(ValueError, match="2 events with fewer than two distinct nodes.*Check sep"):
        rhesbm.read_events(p)


def test_node_table_ids_are_stripped_and_missing_times_mean_the_first_event():
    ev = rhesbm.read_events([("2024-01-02", "a b"), ("2024-01-03", "b c")],
                            nodes=[{"id": " a", "available_from": np.datetime64("NaT", "ms")}, {"id": "b "},
                                   {"id": "c", "available_from": "2024-01-01"}])
    assert ev.nodes == ["c", "a", "b"]


def test_json_files_with_time_and_node_pairs(tmp_path):
    rows = [["2024-01-01", ["a", "b"]], ["2024-01-02", "a c"]]
    p, q = tmp_path / "e.json", tmp_path / "e.jsonl"
    p.write_text(json.dumps(rows))
    q.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert len(rhesbm.read_events(p)) == len(rhesbm.read_events(q)) == 2


def test_times_near_year_one_and_the_range_check():
    rows = [(f"000{1 + k // 4}-0{1 + k % 4}-01", [f"n{k % 3}", f"n{(k + 1) % 3}"]) for k in range(24)]
    table = [{"id": f"n{k}", "available_from": "0001-01-01"} for k in range(3)]
    ev = rhesbm.read_events(rows, nodes=table)
    assert "0000-" in str(ev.periods("1y"))          # the first unit starts before 0001-01-01
    p = ev.periods("1y", burn_in=0)
    assert p.to_list()[0].startswith("0000-") and type(p.to_list()[0]) is str
    assert ev.periods(p.to_list()).boundaries == p.boundaries      # boundaries in the year 0 can be read back
    for value in (1_700_000_000_000, 1_711_965_600_000_000_000):  # milliseconds or nanoseconds read as seconds
        with pytest.raises(ValueError, match="outside the years 1 to 9999; check time_unit"):
            rhesbm.read_events([(value, "a b")], time_unit="s")


def test_periods_unit_forms():
    ev = _daily(40)
    a = ev.periods(unit="week", burn_in=2)
    assert ev.periods("weeks", burn_in=2).boundaries == a.boundaries
    assert ev.periods(dt.timedelta(days=10), burn_in=0).boundaries == ev.periods("10d", burn_in=0).boundaries
    with pytest.raises(ValueError, match="calendar unit"):
        ev.periods("weekly")
    with pytest.raises(TypeError, match="unit of time"):
        ev.periods(7)


def test_new_node_share_counts_nodes_without_an_earlier_event():
    rows = [(f"2020-01-{d:02d}", ["a", "b"] if d % 2 else ["b", "c"]) for d in range(1, 29)] + \
           [("2020-01-29", "a z")]
    table = [{"id": v, "available_from": "2020-01-01"} for v in "abcz"]
    for nodes in (None, table):
        p = rhesbm.read_events(rows, nodes=nodes).periods("week", burn_in=1)
        test = [r for r in p.counts() if r[0] == "test"][0]
        assert test[3:] == (3, 1)                   # z takes part in no earlier event, with or without the table


def test_listed_twice_is_adjusted_not_left_out():
    ev = rhesbm.read_events([("2024-01-01", "a a b"), ("2024-01-02", "c c"), ("2024-01-03", "a b")])
    assert ev.adjusted["events with a node listed twice (kept once)"] == 1
    assert ev.dropped["events with fewer than two distinct nodes"] == 1
    assert "Adjusted" in str(ev)


def test_test_period_needs_two_events():
    ev = _daily(30, per_day=1)
    with pytest.raises(ValueError, match="has one event"):
        ev.periods([ev.times[10], ev.times[20], ev.times[25], ev.times[-1], "2020-02-01"])


def test_numbers_and_dates_cannot_be_mixed():
    with pytest.raises(ValueError, match="mix numbers and dates"):
        rhesbm.read_events([("2024-01-01", "a b"), (1704153600, "a c")], time_unit="s")


def test_hints_and_header_names(tmp_path):
    with pytest.raises(ValueError, match="if it is a year"):
        rhesbm.read_events([("2020", "a b")])
    with pytest.raises(ValueError, match="32-bit float"):
        rhesbm.read_events([(np.float32(1.5e9), "a b")], time_unit="s")
    p, q = tmp_path / "t.csv", tmp_path / "n.csv"
    p.write_text("time, nodes\n2024-04-01, a b\n2024-04-02, a c\n")
    q.write_text("id, available_from\na, 2024-03-01\nb,\nc,\n")
    ev = rhesbm.read_events(p, nodes=q)
    assert len(ev) == 2 and ev.available_from[0] == np.datetime64("2024-03-01T00:00:00.000")


def test_rows_and_pairs_cannot_be_mixed():
    with pytest.raises(ValueError, match="mix rows and"):
        rhesbm.read_events([{"time": "2024-01-01", "nodes": "a b"}, ("2024-01-02", "a c")])
    with pytest.raises(ValueError, match="do not mix rows and pairs"):
        rhesbm.read_events([("2024-01-01", "a b"), {"time": "2024-01-02", "nodes": "a c"}])


def test_dataframe_locations_name_the_index():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"time": ["2024-01-01", None], "nodes": ["a b", "a c"]}, index=[10, 30])
    with pytest.raises(ValueError, match=r"row 1 \(index 30\)"):
        rhesbm.read_events(df)


def test_periods_need_two_validation_events_and_controls():
    ev = _daily(30, per_day=1)
    with pytest.raises(ValueError, match="validation period has one event"):
        ev.periods([ev.times[10], ev.times[20], ev.times[21], ev.times[-1]])
    first = rhesbm.read_events([("2024-01-01", "a b"), ("2024-01-02", "a c"), ("2024-01-03", "b c"),
                                ("2024-01-04", "a b"), ("2024-01-05", "a c"), ("2024-01-06", "b c"),
                                ("2024-01-06", "a b")])
    with pytest.raises(ValueError, match="larger burn_in"):
        first.periods("day", burn_in=0)


# --- checks added after the review of 2026-12-27 -----------------------------------------------------------------

def test_event_col_cells_are_one_identifier(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("m,time,person\nm1,2024-04-01,Ana Lopez\nm1,2024-04-01,Ben Kim\nm1,2024-04-01,\n"
                 "m2,2024-04-02,Ana Lopez\nm2,2024-04-02,Chen Wu\n")
    ev = rhesbm.read_events(p, event_col="m", nodes_col="person")
    assert sorted(ev.nodes) == ["Ana Lopez", "Ben Kim", "Chen Wu"]
    assert ev.adjusted["missing node identifiers (skipped)"] == 1
    assert "Lopez" in rhesbm.read_events(p, event_col="m", nodes_col="person", sep=" ").nodes
    pd = pytest.importorskip("pandas")
    df = pd.read_csv(p)
    assert rhesbm.read_events(df, event_col="m", nodes_col="person").adjusted["missing node identifiers (skipped)"] == 1


def test_pandas_timestamps_of_any_year():
    pd = pytest.importorskip("pandas")
    assert to_ms(pd.Timestamp("1600-01-01")) == to_ms("1600-01-01")
    assert to_ms(pd.Timestamp("2300-06-01T12:00:00.250")) == to_ms("2300-06-01T12:00:00.250")
    assert to_ms(pd.Timestamp("2024-04-01T10:00:00+09:00")) == to_ms("2024-04-01T01:00:00")
    with pytest.raises(ValueError, match="fraction of a millisecond"):
        to_ms(pd.Timestamp("2024-04-01T10:00:00.0005"))


def test_left_out_events_do_not_make_nodes_available():
    rows = [("2020-01-01", "a b"), ("2020-01-01", "x b"), ("2020-01-04", "a c"), ("2020-01-05", "a b"),
            ("2020-01-06", "b c"), ("2020-01-07", "a c")]
    ev = rhesbm.read_events(rows, nodes=[{"id": "a"}, {"id": "b", "available_from": "2020-01-05"}, {"id": "c"},
                                         {"id": "x"}])
    assert "x" not in ev.nodes
    assert ev.dropped["events with a node that was not yet available"] == 2
    assert str(dict(zip(ev.nodes, ev.available_from))["a"]).startswith("2020-01-04")


def test_iso_offsets_and_lowercase():
    assert to_ms("2024-04-01t10:00:00z") == to_ms("2024-04-01T10:00:00Z")
    assert to_ms("2024-04-01T10:00:00+09") == to_ms("2024-04-01T01:00:00")
    for bad in ("2024-04-01T10:00:00+25:00", "2024-04-01T10:00:00+09:99"):
        with pytest.raises(ValueError, match="invalid time zone offset"):
            to_ms(bad)


def test_table_of_units_shows_the_end_of_each_unit():
    ev = rhesbm.read_events([("2020-01-10", "a b"), ("2020-01-20", "a c"), ("2020-10-05", "b c"),
                             ("2020-11-05", "a b")])
    units = ev.periods("month")
    assert [ev._fmt(r[2]) for r in units.counts()[:2]] == ["2020-02-01", "2020-11-01"]
    assert "units without events are not listed" in str(units)
    late = rhesbm.read_events([("9999-11-15", "a b"), ("9999-12-01", "a c"), ("9999-12-31", "b c")])
    assert [late._fmt(r[2]) for r in late.periods("month").counts()] == ["9999-12-01", "10000-01-01"]
    assert [late._fmt(r[2]) for r in late.periods("year").counts()] == ["10000-01-01"]
