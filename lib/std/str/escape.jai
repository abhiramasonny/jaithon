from std.str.builder import StringBuilder
from std.str.chars import _is_ascii_alnum
from std.str.convert import to_int

const _HEX_DIGITS = "0123456789ABCDEF"

let _ESCAPES: dict[str, str] = {
    "\\": "\\\\",
    "\"": "\\\"",
    "\n": "\\n",
    "\t": "\\t",
    "\r": "\\r",
    "\0": "\\0",
}

let _UNESCAPES: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "0": "\0",
    "\\": "\\",
    "\"": "\"",
    "'": "'",
}

let _HTML_ESCAPES: dict[str, str] = {
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "\"": "&quot;",
    "'": "&#39;",
}

#: Escape `text` for pasting inside a double-quoted Jaithon literal.
#:
#: Backslash, double quote and the control characters become escapes; every
#: other character, non-ASCII included, is left alone.
#:
#: ```
#: escape("tab\there")   # "tab\\there"
#: ```
pub fn escape(text: str) -> str {
    let out = StringBuilder()
    for ch in text {
        let mapped = _ESCAPES.get(ch, "")
        let code = ord(ch)
        if mapped.len() > 0 {
            out.push(mapped)
        } elif code < 32 or code == 127 {
            out.push("\\x" + _hex_byte(code))
        } else {
            out.push(ch)
        }
    }
    return out.build()
}

#: Interpret the Jaithon escape sequences in `text`.
#:
#: Understands `\n \t \r \\ \" \' \0 \xNN \u{...}`. Raises `ValueError` on an
#: unknown or truncated escape rather than passing it through, because silently
#: keeping a bad escape hides the typo that produced it.
#:
#: ```
#: unescape("a\\nb")        # "a\nb"
#: unescape("\\u{1F600}")   # "😀"
#: ```
pub fn unescape(text: str) -> str {
    let out = StringBuilder()
    let length = text.len()
    var index = 0
    while index < length {
        let ch = text[index]
        if ch != "\\" {
            out.push(ch)
            index += 1
            continue
        }
        if index + 1 >= length { throw ValueError("text ends with a lone backslash") }
        let marker = text[index + 1]
        index += 2
        if marker in _UNESCAPES {
            out.push(_UNESCAPES[marker])
        } elif marker == "x" {
            if index + 2 > length { throw ValueError("truncated '\\xNN' escape") }
            let digits = text[index:index + 2]
            let code = to_int(digits, 16) ?? -1
            if code < 0 { throw ValueError(f"invalid hex escape '\\x{digits}'") }
            out.push(chr(code))
            index += 2
        } elif marker == "u" {
            if index >= length or text[index] != "{" {
                throw ValueError("expected '{' after '\\u'")
            }
            var close = index + 1
            while close < length and text[close] != "}" { close += 1 }
            if close >= length { throw ValueError("unterminated '\\u{...}' escape") }
            let digits = text[index + 1:close]
            let code = to_int(digits, 16) ?? -1
            if code < 0 { throw ValueError(f"invalid unicode escape '\\u{{{digits}}}'") }
            out.push(chr(code))
            index = close + 1
        } else {
            throw ValueError(f"unknown escape '\\{marker}'")
        }
    }
    return out.build()
}

#: Return `text` escaped and wrapped in double quotes.
#:
#: ```
#: quote("a\"b")   # "\"a\\\"b\""
#: ```
pub fn quote(text: str) -> str {
    return "\"" + escape(text) + "\""
}

#: Escape the five characters that are unsafe in HTML text and attributes.
#:
#: ```
#: escape_html("<a href='x'>")   # "&lt;a href=&#39;x&#39;&gt;"
#: ```
pub fn escape_html(text: str) -> str {
    let out = StringBuilder()
    for ch in text { out.push(_HTML_ESCAPES.get(ch, ch)) }
    return out.build()
}

#: Quote `text` so a POSIX shell passes it through as one argument.
#:
#: Text built only from characters no shell treats specially comes back as
#: is; anything else is single-quoted, with embedded quotes spliced out and
#: back in. The result carries its own quotes — never add more around it.
#:
#: ```
#: escape_shell("simple")   # "simple"
#: escape_shell("a b")      # "'a b'"
#: escape_shell("it's")     # "'it'\\''s'"
#: ```
pub fn escape_shell(text: str) -> str {
    if text.len() == 0 { return "''" }
    for ch in text {
        if not _is_ascii_alnum(ch) and ch not in "@%+=:,./-_" {
            return "'" + text.replace("'", "'\\''") + "'"
        }
    }
    return text
}

#: Escape the regular-expression metacharacters in `text`.
#:
#: The result matches `text` literally when compiled by `std.re`.
#:
#: ```
#: escape_regex("a.b*c")   # "a\\.b\\*c"
#: ```
pub fn escape_regex(text: str) -> str {
    let out = StringBuilder()
    for ch in text {
        if ch in "\\^$.|?*+()[]{}" { out.push("\\") }
        out.push(ch)
    }
    return out.build()
}

fn _hex_byte(code: int) -> str {
    let high = code // 16
    let low = code % 16
    return _HEX_DIGITS[high:high + 1] + _HEX_DIGITS[low:low + 1]
}
