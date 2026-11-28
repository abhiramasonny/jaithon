#: `jaitoml.decoder` against Python 3.13's `tomllib`, which produced every
#: expected value and every expected error message here. The messages are
#: compared whole, position suffix included, because a decoder that raises
#: at the wrong column is a decoder that will send someone to the wrong line
#: of their config file.
import std.math as math

from std.io import open, write_file
from std.test import assert_eq, assert_false, assert_throws, assert_true
from jaitoml.datetime import Date, DateTime, Time
from jaitoml.decoder import TOMLDecodeError, load, loads

fn fails_with(text: str, message: str) -> void {
    let error = assert_throws(TOMLDecodeError, fn() -> void { let _ = loads(text) }, message)
    assert_eq(error.message, message, "message for " + repr(text))
}

fn test_malformed_strings_report_their_position() -> void {
    fails_with("s = \"abc", "Unterminated string (at end of document)")
    fails_with("s = \"abc\ndef\"", "Illegal character '\\n' (at line 1, column 9)")
    fails_with("s = \"\\q\"", "Unescaped '\\' in a string (at line 1, column 8)")
    fails_with("s = \"\\x41\"", "Unescaped '\\' in a string (at line 1, column 8)")
    fails_with("s = \"\\u12\"", "Invalid hex value (at line 1, column 8)")
    fails_with(
        "s = \"\\uD800\"",
        "Escaped character is not a Unicode scalar value (at line 1, column 12)"
    )
    fails_with(
        "s = \"\\U00110000\"",
        "Escaped character is not a Unicode scalar value (at line 1, column 16)"
    )
    fails_with("s = 'abc", "Expected \"'\" (at end of document)")
    fails_with("s = 'a\x00b'", "Found invalid character '\\x00' (at line 1, column 7)")
    fails_with("s = '''abc", "Expected \"'''\" (at end of document)")
    fails_with("s = \"\"\"abc", "Unterminated string (at end of document)")
    fails_with("s = \"\"\"a \\ b\"\"\"", "Unescaped '\\' in a string (at line 1, column 12)")
    fails_with("s = \"\"\"a\x01\"\"\"", "Illegal character '\\x01' (at line 1, column 9)")
    fails_with("s = \"\\\"", "Unterminated string (at end of document)")
}
