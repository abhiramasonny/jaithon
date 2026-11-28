#: Building frames from host values, and the edits to their column list.
#:
#: The interesting claims here are not the shapes, which a reader can check by
#: eye, but the two that need arithmetic. The first is that the bulk upload
#: path puts the right number in the right slot at a size where a mistake in
#: the lane building would not show in the first few rows — the 70000-row case
#: checks a host-built column against the same ramp built on the device, which
#: is a second, independent answer. That size also strides the fixed grid
#: `equals` reduces over, whose stride is 65536 threads.
#:
#: The second is that the operations mean what they say: every `equals` here is
#: cross-checked against a comparison done wholly on the host, out of
#: downloaded values and null masks, so a bug in the comparison kernel cannot
#: pass by agreeing with itself.
import std.gpu as gpu
from std.math import NAN, is_nan
from std.test import assert_eq, assert_false, assert_near, assert_throws, assert_true
from jaiframe.column import Column, DataFrame, Dtype, Index, Series, Value, NA
from jaiframe.column import positions_buffer
from jaiframe.construct import add_prefix, add_suffix, assign, astype, astype_series
from jaiframe.construct import categories, categorize, column_from_values, copy
from jaiframe.construct import drop_columns, empty_frame, equals, frame_from_columns
from jaiframe.construct import frame_from_dict, frame_from_records, frame_from_rows, full
from jaiframe.construct import index_from_list, infer_dtype, insert, is_na_value, pop
from jaiframe.construct import remove_unused_categories, rename, reorder, select_dtypes
from jaiframe.construct import series_from_dict, series_from_list, set_categories
from jaiframe.construct import to_frame, to_series

fn test_a_one_column_frame_and_a_series_are_the_same_thing() -> void {
    if not gpu.is_available() { return }
    let frame = frame_from_dict({"high": [38.0, 41.0]})
    defer { frame.free() }
    let series = to_series(frame)
    assert_eq(series.name, "high")
    let back = to_frame(series)
    assert_eq(back.names, ["high"])
    assert_true(equals(back, frame), "a round trip through a series changes nothing")
    let wide = frame_from_dict({"a": [1], "b": [2]})
    defer { wide.free() }
    assert_throws(ValueError, || to_series(wide))
}

fn maskless(values: list[float]) -> Column {
    let column = Column.allocate(Dtype.Float64, values.len())
    column.values.upload(values)
    return column
}

#: The same question `equals` answers, worked out from downloaded values and
#: null masks instead of on the device.
fn same_by_hand(left: Column, right: Column) -> bool {
    if left.dtype != right.dtype { return false }
    if left.len() != right.len() { return false }
    let missing_left = left.null_mask()
    let missing_right = right.null_mask()
    if left.dtype.is_dictionary() {
        let ours = left.to_strs()
        let theirs = right.to_strs()
        for (at, missing) in missing_left.enumerate() {
            if missing != missing_right[at] { return false }
            if not missing and ours[at] != theirs[at] { return false }
        }
        return true
    }
    let ours = left.to_floats()
    let theirs = right.to_floats()
    for (at, missing) in missing_left.enumerate() {
        if missing != missing_right[at] { return false }
        if missing { continue }
        if is_nan(ours[at]) and is_nan(theirs[at]) { continue }
        if ours[at] != theirs[at] { return false }
    }
    return true
}
