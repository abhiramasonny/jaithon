from std.str.chars import _chars, _is_word_char

#: Split `text` into words, honouring separators and camel-case humps.
#:
#: ```
#: words("parseHTTPResponse")   # ["parse", "HTTP", "Response"]
#: words("user_id-2")           # ["user", "id", "2"]
#: ```
pub fn words(text: str) -> list[str] {
    let letters = _chars(text)
    let out: list[str] = []
    var start = -1
    var index = 0
    while index < letters.len() {
        if not _is_word_char(letters[index]) {
            if start >= 0 {
                out.push("".join(letters[start:index]))
                start = -1
            }
            index += 1
            continue
        }
        if start < 0 {
            start = index
        } elif _word_boundary(letters, index) {
            out.push("".join(letters[start:index]))
            start = index
        }
        index += 1
    }
    if start >= 0 { out.push("".join(letters[start:letters.len()])) }
    return out
}

#: Convert `text` to `snake_case`.
#:
#: ```
#: to_snake("parseHTTPResponse")   # "parse_http_response"
#: ```
pub fn to_snake(text: str) -> str {
    return "_".join([word.lower() for word in words(text)])
}

#: Convert `text` to `SCREAMING_SNAKE_CASE`.
#:
#: ```
#: to_screaming_snake("maxRetries")   # "MAX_RETRIES"
#: ```
pub fn to_screaming_snake(text: str) -> str {
    return "_".join([word.upper() for word in words(text)])
}

#: Convert `text` to `kebab-case`.
#:
#: ```
#: to_kebab("XMLHttpRequest")   # "xml-http-request"
#: ```
pub fn to_kebab(text: str) -> str {
    return "-".join([word.lower() for word in words(text)])
}

#: Convert `text` to `PascalCase`.
#:
#: ```
#: to_pascal("user-id")   # "UserId"
#: ```
pub fn to_pascal(text: str) -> str {
    return "".join([_capitalize(word) for word in words(text)])
}

#: Convert `text` to `camelCase`.
#:
#: ```
#: to_camel("user_id")   # "userId"
#: ```
pub fn to_camel(text: str) -> str {
    let parts = words(text)
    if parts.len() == 0 { return "" }
    let out = [parts[0].lower()]
    var index = 1
    while index < parts.len() {
        out.push(_capitalize(parts[index]))
        index += 1
    }
    return "".join(out)
}

fn _is_upper(ch: str) -> bool { return ch != ch.lower() }

fn _is_lower(ch: str) -> bool { return ch != ch.upper() }

fn _word_boundary(letters: list[str], index: int) -> bool {
    if not _is_upper(letters[index]) { return false }
    if not _is_upper(letters[index - 1]) { return true }
    return index + 1 < letters.len() and _is_lower(letters[index + 1])
}

fn _capitalize(word: str) -> str {
    if word.len() == 0 { return word }
    return word[0:1].upper() + word[1:word.len()].lower()
}
