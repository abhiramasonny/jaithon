#: The native pack and unpack under malformed input: every bad buffer raises ValueError and none
#: reads past the end.
from std.test import assert_eq, assert_throws

let _HEAD = "00010000"

fn _bytes(hex: str) -> bytes { return __prim__.bytes_from_hex(_HEAD + hex) }

fn _unpack(fmt: str, hex: str, mode: int = 1) -> any {
    return __prim__.bytes_unpack(fmt, _bytes(hex), 4, mode)
}

fn test_wstring_round_trips_with_astral_characters() -> void {
    let text = "a\u{e9}" + __prim__.str_from_codepoint(128512)
    __prim__.bytes_wbegin(1)
    __prim__.bytes_wpack("W", [text])
    let wire = __prim__.bytes_wend()
    assert_eq(__prim__.bytes_unpack("W", wire, 4, 1)[0], text)
}

fn test_wstring_rejects_a_huge_length() -> void {
    assert_throws(ValueError, || _unpack("W", "ffffffff"))
    assert_throws(ValueError, || _unpack("W", "00000040"))
}

fn test_wstring_rejects_surrogates_and_out_of_range_code_points() -> void {
    assert_throws(ValueError, || _unpack("W", "0100000000d80000"))
    assert_throws(ValueError, || _unpack("W", "01000000ffdf0000"))
    assert_throws(ValueError, || _unpack("W", "0100000000001100"))
    assert_throws(ValueError, || _unpack("W", "01000000ffffffff"))
}

fn test_wstring_rejects_a_truncated_buffer() -> void {
    assert_throws(ValueError, || _unpack("W", "02000000610000"))
    assert_throws(ValueError, || _unpack("W", "020000006100000062"))
    assert_throws(ValueError, || _unpack("W", "01"))
}

fn test_narrow_string_rejects_bad_input() -> void {
    assert_throws(ValueError, || _unpack("S", "ffffffff"))
    assert_throws(ValueError, || _unpack("S", "0300000061620a"))
    assert_throws(ValueError, || _unpack("S", "0200000061ff"))
    assert_throws(ValueError, || _unpack("S", "00000000"))
    assert_throws(ValueError, || _unpack("S", "05000000616200"))
    assert_eq(_unpack("S", "03000000616200")[0], "ab")
}

fn test_arrays_reject_huge_counts_and_truncation() -> void {
    assert_throws(ValueError, || _unpack("*d", "ffffffff"))
    assert_throws(ValueError, || _unpack("*B", "ffffffff"))
    assert_throws(ValueError, || _unpack("*S", "ffffff7f"))
    assert_throws(ValueError, || _unpack("*i", "0300000001000000"))
    assert_throws(ValueError, || _unpack("3d", "0000000000000000"))
    assert_throws(ValueError, || _unpack("d", ""))
}

fn test_packing_checks_values() -> void {
    __prim__.bytes_wbegin(0)
    assert_throws(ValueError, || __prim__.bytes_wpack("B", [256]))
    assert_throws(ValueError, || __prim__.bytes_wpack("2d", [[1.0]]))
    assert_throws(TypeError, || __prim__.bytes_wpack("d", ["x"]))
    assert_throws(ValueError, || __prim__.bytes_wpack("dd", [1.0]))
}
