from std.str.builder import StringBuilder
from std.str.chars import _chars, _is_space, _is_word_char

#: Return `text` repeated `times` times, using O(log times) concatenations.
#:
#: ```
#: repeat("ab", 3)   # "ababab"
#: ```
pub fn repeat(text: str, times: int) -> str {
    if times < 0 { throw ValueError(f"times must be non-negative, got {times}") }
    if times == 0 or text.len() == 0 { return "" }
    var result = ""
    var chunk = text
    var remaining = times
    while remaining > 0 {
        if remaining % 2 == 1 { result = result + chunk }
        remaining = remaining // 2
        if remaining > 0 { chunk = chunk + chunk }
    }
    return result
}

#: Break `text` into lines of at most `width` characters, splitting on spaces.
#:
#: Width counts characters; for terminal output measured in display cells use
#: `std.fmt.display_width`.
#:
#: ```
#: wrap("the quick brown fox", 10)   # ["the quick", "brown fox"]
#: ```
pub fn wrap(text: str, width: int) -> list[str] {
    if width <= 0 { throw ValueError(f"width must be positive, got {width}") }
    if text.strip().len() == 0 { return [] }
    let lines: list[str] = []
    for paragraph in text.split("\n") {
        let pieces = _split_whitespace(paragraph)
        if pieces.len() == 0 {
            lines.push("")
            continue
        }
        var current = ""
        for word in pieces {
            var piece = word
            while piece.len() > width {
                if current.len() > 0 {
                    lines.push(current)
                    current = ""
                }
                lines.push(piece[0:width])
                piece = piece[width:piece.len()]
            }
            if current.len() == 0 {
                current = piece
            } elif current.len() + 1 + piece.len() <= width {
                current = current + " " + piece
            } else {
                lines.push(current)
                current = piece
            }
        }
        if current.len() > 0 { lines.push(current) }
    }
    return lines
}

#: Prefix every non-blank line of `text` with `prefix`.
#:
#: Pass `blank_lines: true` to prefix whitespace-only lines too, which is wrong
#: for most output because it leaves trailing whitespace behind.
#:
#: ```
#: indent("a\nb", "  ")   # "  a\n  b"
#: ```
pub fn indent(text: str, prefix: str, blank_lines: bool = false) -> str {
    let out: list[str] = []
    for line in text.split("\n") {
        if line.strip().len() == 0 and not blank_lines {
            out.push(line)
        } else {
            out.push(prefix + line)
        }
    }
    return "\n".join(out)
}

#: Remove the whitespace prefix that every non-blank line of `text` shares.
#:
#: Blank lines become empty and do not constrain the common prefix, so a
#: triple-quoted block written inside a function comes back flush left.
#:
#: ```
#: dedent("    a\n      b")   # "a\n  b"
#: ```
pub fn dedent(text: str) -> str {
    var margin = ""
    var seen = false
    for line in text.split("\n") {
        if line.strip().len() == 0 { continue }
        let leading = _leading_whitespace(line)
        if not seen {
            margin = leading
            seen = true
        } else {
            margin = common_prefix(margin, leading)
        }
    }
    if margin.len() == 0 { return text }
    let out: list[str] = []
    for line in text.split("\n") {
        if line.strip().len() == 0 {
            out.push("")
        } else {
            out.push(line[margin.len():line.len()])
        }
    }
    return "\n".join(out)
}

#: Return the longest string that both `a` and `b` start with.
#:
#: ```
#: common_prefix("prefix", "president")   # "pre"
#: ```
pub fn common_prefix(a: str, b: str) -> str {
    let limit = min(a.len(), b.len())
    var index = 0
    while index < limit and a[index] == b[index] { index += 1 }
    return a[0:index]
}

#: Return the longest string that both `a` and `b` end with.
#:
#: ```
#: common_suffix("running", "jumping")   # "ing"
#: ```
pub fn common_suffix(a: str, b: str) -> str {
    let limit = min(a.len(), b.len())
    var index = 0
    while index < limit and a[a.len() - 1 - index] == b[b.len() - 1 - index] { index += 1 }
    return a[a.len() - index:a.len()]
}

#: Whether `text` reads the same forwards and backwards.
#:
#: With `ignore_punctuation` only letters and digits are compared.
#:
#: ```
#: is_palindrome("racecar")                                      # true
#: is_palindrome("A man, a plan, a canal: Panama", true, true)   # true
#: ```
pub fn is_palindrome(
    text: str,
    ignore_case: bool = false,
    ignore_punctuation: bool = false
) -> bool {
    let kept: list[str] = []
    for ch in text {
        if ignore_punctuation and not _is_word_char(ch) { continue }
        kept.push(ignore_case ? ch.lower() : ch)
    }
    var left = 0
    var right = kept.len() - 1
    while left < right {
        if kept[left] != kept[right] { return false }
        left += 1
        right -= 1
    }
    return true
}

#: Rotate `text` left by `count` characters; a negative `count` rotates right.
#:
#: ```
#: rotate("abcdef", 2)    # "cdefab"
#: rotate("abcdef", -1)   # "fabcde"
#: ```
pub fn rotate(text: str, count: int) -> str {
    let length = text.len()
    if length == 0 { return text }
    var shift = count % length
    if shift < 0 { shift += length }
    if shift == 0 { return text }
    return text[shift:length] + text[0:shift]
}

#: Shuffle the characters of `text` reproducibly for a given `seed`.
#:
#: A Fisher-Yates shuffle driven by an internal linear congruential generator,
#: so one seed always yields one permutation regardless of platform or of any
#: state in `std.random`. Do not use it where unpredictability matters.
#:
#: ```
#: shuffle_deterministic("abc", 1) == shuffle_deterministic("abc", 1)   # true
#: ```
pub fn shuffle_deterministic(text: str, seed: int) -> str {
    let letters = _chars(text)
    var state = seed
    var index = letters.len() - 1
    while index > 0 {
        state = state *% 6364136223846793005 +% 1442695040888963407
        let pick = (state >> 33 & 0x7FFFFFFF) % (index + 1)
        let spare = letters[index]
        letters[index] = letters[pick]
        letters[pick] = spare
        index -= 1
    }
    return "".join(letters)
}

#: Substitute `{name}` placeholders in `template` from `vars`.
#:
#: An unknown name raises `KeyError` unless `default` is given. This is
#: deliberately not the `std.fmt` format language: with no format specs, a
#: template supplied by a user cannot reach anything but the values in `vars`.
#:
#: ```
#: expand("Hello, {name}!", {"name": "Ada"})   # "Hello, Ada!"
#: expand("{a}-{b}", {"a": "1"}, "?")          # "1-?"
#: ```
pub fn expand(template: str, vars: dict[str, str], default: str? = null) -> str {
    let has_default = default != null
    let fallback = default ?? ""
    let out = StringBuilder()
    let length = template.len()
    var index = 0
    while index < length {
        let ch = template[index]
        if ch == "{" and index + 1 < length and template[index + 1] == "{" {
            out.push("{")
            index += 2
        } elif ch == "{" {
            var close = index + 1
            while close < length and template[close] != "}" { close += 1 }
            if close >= length {
                throw ValueError(f"unterminated '{{' in template at index {index}")
            }
            let name = template[index + 1:close]
            if name in vars {
                out.push(vars[name])
            } elif has_default {
                out.push(fallback)
            } else {
                throw KeyError(f"template variable '{name}' has no value")
            }
            index = close + 1
        } elif ch == "}" {
            if index + 1 >= length or template[index + 1] != "}" {
                throw ValueError(f"unmatched '}}' in template at index {index}")
            }
            out.push("}")
            index += 2
        } else {
            out.push(ch)
            index += 1
        }
    }
    return out.build()
}

#: Collapse every run of whitespace in `text` to one space and trim the ends.
#:
#: ```
#: normalize_whitespace("  a \n\t b  ")   # "a b"
#: ```
pub fn normalize_whitespace(text: str) -> str {
    return " ".join(_split_whitespace(text))
}

fn _split_whitespace(text: str) -> list[str] {
    let out: list[str] = []
    let current = StringBuilder()
    for ch in text {
        if not _is_space(ch) {
            current.push(ch)
        } elif current.len() > 0 {
            out.push(current.build())
            current.clear()
        }
    }
    if current.len() > 0 { out.push(current.build()) }
    return out
}

fn _leading_whitespace(line: str) -> str {
    var index = 0
    while index < line.len() and _is_space(line[index]) { index += 1 }
    return line[0:index]
}
