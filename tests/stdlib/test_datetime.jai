#: `std.datetime` — the calendar is only worth anything if it agrees with the
#: one everyone else uses, so most of what is checked here is a value CPython
#: 3.13 prints for the same call: an ordinal, a `repr`, a `strftime` string.
#: The cases below are the named edges and the whole public surface; the
#: population is covered by the differential refuter, which generates random
#: ordinals, spans and moments across the entire MINYEAR..MAXYEAR range and
#: diffs both sides exactly:
#:
#:     uv run --python 3.13 python3 tests/stdlib/py/datetime_diff.py
import std.datetime as dt

from std.test import assert_eq, assert_false, assert_near, assert_throws, assert_true

fn test_time_zone_awareness_and_comparison() -> void {
    let aware = dt.time(12, 0, tzinfo: dt.timezone.utc)
    assert_eq(aware.isoformat(), "12:00:00+00:00")
    assert_eq(aware.utcoffset(), dt.timedelta())
    assert_eq(aware.tzname(), "UTC")
    assert_eq(aware.offset_micros(), 0)
    assert_true(aware.dst() == null)
    assert_true(dt.time(12, 0).utcoffset() == null)
    assert_true(dt.time(12, 0).tzname() == null)
    assert_true(dt.time(12, 0).offset_micros() == null)
    assert_true(dt.time(1, 0) < dt.time(2, 0))
    assert_true(dt.time(1, 0) <= dt.time(1, 0))
    assert_eq(dt.time(1, 0).compare_to(dt.time(2, 0)), -1)
    assert_false(dt.time(12, 0) == aware)
    assert_throws(TypeError, || dt.time(12, 0) < aware)
    assert_eq(hash(dt.time(1, 2, 3)), hash(dt.time(1, 2, 3)))
    assert_eq(dt.time(1, 2, 3, 4).replace(second: 9), dt.time(1, 2, 9, 4))
    assert_eq(aware.replace(tzinfo: null, keep_tzinfo: false), dt.time(12, 0))
    assert_throws(ValueError, || dt.time(24, 0))
    assert_throws(ValueError, || dt.time(0, 60))
    assert_throws(ValueError, || dt.time(0, 0, 60))
    assert_throws(ValueError, || dt.time(0, 0, 0, 1_000_000))
}

fn test_datetime_construction_and_parts() -> void {
    let moment = dt.datetime(2024, 2, 29, 12, 30, 15, 250_000)
    assert_eq(moment.year, 2024)
    assert_eq(moment.month, 2)
    assert_eq(moment.day, 29)
    assert_eq(moment.hour, 12)
    assert_eq(moment.minute, 30)
    assert_eq(moment.second, 15)
    assert_eq(moment.microsecond, 250_000)
    assert_eq(moment.date(), dt.date(2024, 2, 29))
    assert_eq(moment.time(), dt.time(12, 30, 15, 250_000))
    assert_eq(moment.timetz(), dt.time(12, 30, 15, 250_000))
    assert_eq(moment.toordinal(), 738_945)
    assert_eq(moment.weekday(), 3)
    assert_eq(moment.isoweekday(), 4)
    assert_eq(moment.isocalendar(), (2024, 9, 4))
    assert_eq(moment.ctime(), "Thu Feb 29 12:30:15 2024")
    assert_eq(dt.datetime.fromordinal(1), dt.datetime(1, 1, 1))
    assert_eq(dt.datetime.min, dt.datetime(1, 1, 1))
    assert_eq(dt.datetime.max, dt.datetime(9999, 12, 31, 23, 59, 59, 999_999))
    assert_eq(dt.datetime.resolution, dt.timedelta(microseconds: 1))
    assert_throws(ValueError, || dt.datetime(2023, 2, 29))
    assert_throws(ValueError, || dt.datetime(2024, 1, 1, 24))
    assert_throws(ValueError, || dt.datetime.fromordinal(0))
}

fn test_datetime_isoformat_and_fromisoformat() -> void {
    let moment = dt.datetime(2024, 1, 2, 3, 4, 5, 6)
    assert_eq(moment.isoformat(), "2024-01-02T03:04:05.000006")
    assert_eq(moment.isoformat(separator: " "), "2024-01-02 03:04:05.000006")
    assert_eq(moment.isoformat(timespec: "milliseconds"), "2024-01-02T03:04:05.000")
    assert_eq(moment.isoformat(timespec: "hours"), "2024-01-02T03")
    assert_eq(dt.datetime(2024, 1, 2, 3, 4, 5).isoformat(), "2024-01-02T03:04:05")
    assert_eq(str(moment), "2024-01-02 03:04:05.000006")
    assert_eq(repr(moment), "datetime.datetime(2024, 1, 2, 3, 4, 5, 6)")
    assert_eq(repr(dt.datetime(2024, 1, 2)), "datetime.datetime(2024, 1, 2, 0, 0)")
    assert_eq(
        repr(dt.datetime(2024, 1, 2, 3, 4, 5, 6, dt.timezone.utc)),
        "datetime.datetime(2024, 1, 2, 3, 4, 5, 6, tzinfo=datetime.timezone.utc)"
    )
    assert_eq(dt.datetime.fromisoformat(moment.isoformat()), moment)
    assert_eq(dt.datetime.fromisoformat("2024-02-29"), dt.datetime(2024, 2, 29))
    assert_eq(dt.datetime.fromisoformat("2024-02-29T12:00"), dt.datetime(2024, 2, 29, 12))
    assert_eq(dt.datetime.fromisoformat("20240229T120000"), dt.datetime(2024, 2, 29, 12))
    assert_eq(dt.datetime.fromisoformat("2024-02-29T12:00:00Z").tzname(), "UTC")
    assert_eq(
        dt.datetime.fromisoformat("2024-02-29T12:00:00+05:30").offset_micros(),
        19_800_000_000
    )
    for text in ["", "2024-02-29T", "2024-02-29T24:00:00", "2024-02-29T12:00:00."] {
        assert_throws(ValueError, || dt.datetime.fromisoformat(text))
    }
}
