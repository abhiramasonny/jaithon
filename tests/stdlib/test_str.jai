#: `std.str` — text transformation and distance. Indexing is by scalar, not by
#: byte, so every case here has a unicode counterpart: a helper that is right
#: for ASCII and wrong for the rest is worse than no helper.
import std.str as str

from std.test import assert_eq, assert_true, assert_false, assert_near, assert_throws

fn test_case_conversions_round_trip_through_words() -> void {
    assert_eq(str.to_snake("HTTPServerError"), "http_server_error")
    assert_eq(str.to_kebab("someValue"), "some-value")
    assert_eq(str.to_pascal("some_value"), "SomeValue")
    assert_eq(str.to_camel("some_value"), "someValue")
    assert_eq(str.to_screaming_snake("someValue"), "SOME_VALUE")
    assert_eq(str.to_snake(""), "")
}
