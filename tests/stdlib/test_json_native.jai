#: `json.parse`'s native fast path against the Jai `Parser`: same values, same errors.
import std.json as json
from std.json.reader import Parser
from std.test import assert_eq, assert_true

var _seed = 4242

fn _rnd(n: int) -> int {
    _seed = _seed *% 6364136223846793005 +% 1442695040888963407
    return (_seed >> 33 & 0x7FFFFFFF) % n
}

fn _reference(doc: str) -> str {
    try {
        return "ok " + repr(Parser(doc).parse_document())
    } catch e: ParseError {
        return "err " + str(e)
    }
}

fn _same(doc: str) -> void {
    let expected = _reference(doc)
    var actual = ""
    try {
        actual = "ok " + repr(json.parse(doc))
    } catch e: ParseError {
        actual = "err " + str(e)
    }
    assert_eq(actual, expected, repr(doc))
}

fn test_zero_mantissa_with_huge_exponents() -> void {
    for doc in ["0e-400", "-0e999", "0.0000e+500", "0e400", "-0.0e-99999", "[0e-23]"] {
        _same(doc)
    }
    assert_eq(repr(json.parse("-0e999")), "-0.0")
    assert_eq(repr(json.parse("0.0000e+500")), "0.0")
}

fn test_numbers_match_the_reader() -> void {
    let nums = [
        "0",
        "-0",
        "-0.0",
        "1e400",
        "-1e400",
        "1e-400",
        "123456789012345678901234567890",
        "9223372036854775807",
        "9223372036854775808",
        "-9223372036854775808",
        "-9223372036854775809",
        "0.1",
        "1.7976931348623157e308",
        "4.9e-324",
        "1E5",
        "1e+5",
        "123.456e-7",
        "00",
        "01",
        "-",
        "1.",
        ".5",
        "1e",
        "+1",
        "9007199254740993.0",
        "2.4703282292062328e-324",
        "1e22",
        "1e23",
        "1234567890123456.7",
    ]
    for n in nums {
        _same(n)
        _same("[" + n + "]")
    }
}

fn test_strings_match_the_reader() -> void {
    let strs = [
        "\"\"",
        "\"a\\\"b\"",
        "\"\\u0000\"",
        "\"\\uD83D\\uDE00\"",
        "\"\\uD83D\"",
        "\"\\uDE00\"",
        "\"\\uD83D\\u0041\"",
        "\"\\u12\"",
        "\"\x01\"",
        "\"é😀\"",
        "\"open",
        "\"a\\",
        "\"a string longer than sixteen bytes with an escape \\t inside it\"",
    ]
    for s in strs {
        _same(s)
        _same("{" + s + ":1}")
    }
}

fn test_empty_containers_at_every_depth() -> void {
    _same("[]")
    _same("{}")
    for depth in 1..300 {
        _same("[" * depth + "[]" + "]" * depth)
        _same("[" * depth + "{}" + "]" * depth)
        _same("{\"a\":" * depth + "[]" + "}" * depth)
        _same("{\"a\":" * depth + "{}" + "}" * depth)
    }
    for count in 60..140 {
        _same("[" + "1," * count + "[]]")
        _same("[" + "1," * count + "{}]")
    }
    assert_eq(json.parse("[" * 512 + "]" * 512).len(), 1)
}

fn test_structure_errors_match_the_reader() -> void {
    for doc in ["", " ", "{\"a\":1,\"a\":2}", "[1,]", "{\"a\":1,}", "[1] [2]", "[1]\u{00A0}", "{1:2}"] {
        _same(doc)
    }
}

fn test_parsed_dicts_keep_str_keys() -> void {
    let d = json.parse("{\"a\":1}")
    var message = ""
    try { d[1] = 2 } catch e: TypeError { message = str(e) }
    assert_eq(message, "cannot put int into a key of str")
}

fn _gen(depth: int) -> str {
    let k = depth > 3 ? _rnd(4) : _rnd(6)
    if k == 0 { return str(_rnd(100000) - 50000) }
    if k == 1 { return str(float(_rnd(1000000)) / float(1 + _rnd(1000))) }
    if k == 2 { return ["true", "false", "null", "\"s\\n\"", "\"plain\"", "1e5"][_rnd(6)] }
    if k == 3 { return "\"k" + str(_rnd(50)) + "\"" }
    var parts: list[str] = []
    for _i in 0.._rnd(4) {
        if k == 4 {
            parts.push("\"k" + str(_rnd(4)) + "\": " + _gen(depth + 1))
        } else {
            parts.push(_gen(depth + 1))
        }
    }
    return k == 4 ? "{" + ",".join(parts) + "}" : "[" + ", ".join(parts) + "]"
}

fn test_random_and_mutated_documents() -> void {
    let marks = ["{", "}", "[", "]", ",", ":", "\"", "\\", "0", " "]
    for _i in 0..1500 {
        let doc = _gen(0)
        _same(doc)
        if doc.len() > 0 {
            let at = _rnd(doc.len())
            _same(doc[0:at] + doc[at + 1:])
            _same(doc[0:at] + marks[_rnd(marks.len())] + doc[at:])
            _same(doc[0:at])
        }
    }
    assert_true(true)
}
