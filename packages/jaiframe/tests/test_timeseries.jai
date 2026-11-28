#: The calendar side of a column: the host parse that turns text into
#: timestamps, and the frequency aliases that name a period.
#:
#: What is worth checking about `to_datetime` is not that it reads a date —
#: `std.time` is tested for that — but the three things this module adds. The
#: first is the split: a millisecond count is a floored second plus a positive
#: remainder, so a moment before the epoch has to land below it rather than
#: being truncated towards zero. The second is that a repeated spelling is a
#: dictionary hit and not a second parse, which is only observable by the
#: answers agreeing. The third is that the reader can actually reach it: the
#: `parse_dates` route is this module's only caller, so a round trip through
#: `io.jai` is what proves the two agree about what a `Datetime` spells.
import std.gpu as gpu
from std.test import assert_eq, assert_false, assert_throws, assert_true
from jaiframe.column import Dtype
from jaiframe.io import read_csv_text, to_csv_text
from jaiframe.timeseries import FreqUnit, parse_freq, to_datetime, to_freq

fn test_the_csv_reader_parses_dates_and_writes_them_back() -> void {
    if not gpu.is_available() { return }
    let frame = read_csv_text(
        "day,high\n2024-01-01,38.0\n,41.0\n2024-03-01T12:00:00Z,44.0\n",
        parse_dates: ["day"]
    )
    defer { frame.free() }
    assert_eq(frame.column("day").dtype, Dtype.Datetime)
    assert_eq(frame.column("day").to_ints(), [1704067200000, 0, 1709294400000])
    assert_eq(frame.column("day").null_mask(), [false, true, false])

    let rendered = to_csv_text(frame, index: false)
    let again = read_csv_text(rendered, parse_dates: ["day"])
    defer { again.free() }
    assert_eq(again.column("day").to_ints(), frame.column("day").to_ints())
    assert_eq(again.column("day").null_mask(), frame.column("day").null_mask())
}
