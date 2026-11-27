from std.str.builder import StringBuilder
from std.str.chars import _is_digit

const _INT_MIN = -9223372036854775807 - 1

let _ACCENT_FROM = "àáâãäåçèéêëìíîïñòóôõöùúûüýÿÀÁÂÃÄÅÇÈÉÊËÌÍÎÏÑÒÓÔÕÖÙÚÛÜÝŸ"
let _ACCENT_TO = "aaaaaaceeeeiiiinooooouuuuyyAAAAAACEEEEIIIINOOOOOUUUUYY"

let _ACCENT_MAP: dict[str, str] = {source: target for (source, target) in zip(_ACCENT_FROM, _ACCENT_TO)}

let _SYMBOL_MAP: dict[str, str] = {
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "ß": "ss",
    "ø": "o",
    "Ø": "O",
    "đ": "d",
    "Đ": "D",
    "ð": "d",
    "Ð": "D",
    "þ": "th",
    "Þ": "Th",
    "ł": "l",
    "Ł": "L",
    "–": "-",
    "—": "-",
    "‑": "-",
    "…": "...",
    "•": "*",
    "·": ".",
    "“": "\"",
    "”": "\"",
    "„": "\"",
    "«": "\"",
    "»": "\"",
    "‘": "'",
    "’": "'",
    "‚": "'",
    "×": "x",
    "÷": "/",
    "°": "deg",
    "©": "(c)",
    "®": "(r)",
    "™": "(tm)",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "¢": "c",
    "\u{00A0}": " ",
}

#: Parse `text` as an integer, or return null when it is not one.
#:
#: Whitespace is trimmed and a sign may precede the digits. Digit-group
#: separators are rejected — input from a user isn't source code — and an
#: out-of-range value returns null rather than wrapping. Failure here is
#: ordinary, so this returns an optional and `??` supplies the fallback.
#:
#: ```
#: to_int("42")       # 42
#: to_int(" -7 ")     # -7
#: to_int("ff", 16)   # 255
#: to_int("12.5")     # null
#: ```
pub fn to_int(text: str, base: int = 10) -> int? {
    if base < 2 or base > 36 { throw ValueError(f"base must be 2 to 36, got {base}") }
    let trimmed = text.strip()
    if trimmed.len() == 0 { return null }
    var index = 0
    var negative = false
    if trimmed[0] == "-" or trimmed[0] == "+" {
        negative = trimmed[0] == "-"
        index = 1
    }
    if index >= trimmed.len() { return null }
    var value = 0
    try {
        while index < trimmed.len() {
            let digit = _digit_value(trimmed[index])
            if digit < 0 or digit >= base { return null }
            value = value * base - digit
            index += 1
        }
    } catch _overflow: OverflowError {
        return null
    }
    if negative { return value }
    if value == _INT_MIN { return null }
    return -value
}

#: Parse `text` as a float, or return null when it is not one.
#:
#: Accepts an optional sign, decimal digits with an optional point, and an
#: optional `e` exponent. Named values such as `inf` and `nan` are rejected.
#:
#: ```
#: to_float("3.5")     # 3.5
#: to_float("1e-3")    # 0.001
#: to_float("hello")   # null
#: ```
pub fn to_float(text: str) -> float? {
    let trimmed = text.strip()
    if not _looks_numeric(trimmed) { return null }
    return float(trimmed)
}

#: Whether every character of `text` is in the ASCII range.
#:
#: ```
#: is_ascii("café")   # false
#: ```
pub fn is_ascii(text: str) -> bool {
    for ch in text {
        if ord(ch) > 127 { return false }
    }
    return true
}

#: Fold `text` down to ASCII, transliterating what it can.
#:
#: Accented letters lose their accents, ligatures expand, and anything with
#: no sensible ASCII spelling becomes `replacement`. For filenames, slugs and
#: identifiers — never for display, since the fold is lossy.
#:
#: ```
#: to_ascii("Crème brûlée")   # "Creme brulee"
#: to_ascii("naïve — ok")     # "naive - ok"
#: ```
pub fn to_ascii(text: str, replacement: str = "?") -> str {
    let out = StringBuilder()
    for ch in text {
        if ord(ch) < 128 {
            out.push(ch)
        } elif ch in _ACCENT_MAP {
            out.push(_ACCENT_MAP[ch])
        } elif ch in _SYMBOL_MAP {
            out.push(_SYMBOL_MAP[ch])
        } else {
            out.push(replacement)
        }
    }
    return out.build()
}

fn _digit_value(ch: str) -> int {
    let code = ord(ch)
    if code >= 48 and code <= 57 { return code - 48 }
    if code >= 97 and code <= 122 { return code - 87 }
    if code >= 65 and code <= 90 { return code - 55 }
    return -1
}

fn _looks_numeric(text: str) -> bool {
    let length = text.len()
    var index = 0
    var mantissa_digits = 0
    if index < length and (text[index] == "-" or text[index] == "+") { index += 1 }
    while index < length and _is_digit(text[index]) {
        index += 1
        mantissa_digits += 1
    }
    if index < length and text[index] == "." {
        index += 1
        while index < length and _is_digit(text[index]) {
            index += 1
            mantissa_digits += 1
        }
    }
    if mantissa_digits == 0 { return false }
    if index < length and (text[index] == "e" or text[index] == "E") {
        index += 1
        if index < length and (text[index] == "-" or text[index] == "+") { index += 1 }
        var exponent_digits = 0
        while index < length and _is_digit(text[index]) {
            index += 1
            exponent_digits += 1
        }
        if exponent_digits == 0 { return false }
    }
    return index == length
}
