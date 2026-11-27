pub fn _chars(text: str) -> list[str] {
    let out: list[str] = []
    for ch in text { out.push(ch) }
    return out
}

pub fn _is_space(ch: str) -> bool { return ch in " \t\n\r\x0B\x0C" }

pub fn _is_digit(ch: str) -> bool {
    let code = ord(ch)
    return code >= 48 and code <= 57
}

pub fn _is_ascii_alnum(ch: str) -> bool {
    let code = ord(ch)
    if code >= 48 and code <= 57 { return true }
    if code >= 65 and code <= 90 { return true }
    return code >= 97 and code <= 122
}

pub fn _is_word_char(ch: str) -> bool {
    if _is_digit(ch) { return true }
    if ch.lower() != ch.upper() { return true }
    return ord(ch) >= 0x3041
}
