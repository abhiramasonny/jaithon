from std.str import StringBuilder, repeat, to_float, to_int

#: The deepest nesting the reader and writer accept.
#:
#: Recursion is bounded so that an adversarial document of ten thousand `[`
#: characters raises `ParseError` instead of exhausting the call stack.
pub const MAX_DEPTH: int = 512

const _OBJECT = 0
const _ARRAY = 1

let _HEX = "0123456789abcdef"

#: What a `Parser` event announces.
#:
#: There is no event for the end of the document: the parser returns null
#: instead.
pub enum EventKind {
    #: An object opened. Every following `Key` belongs to it until the
    #: matching `ObjectEnd`.
    ObjectStart,
    #: The object opened by the last unmatched `ObjectStart` closed.
    ObjectEnd,
    #: An array opened. Its elements arrive as bare `Value` events with no
    #: `Key` between them.
    ArrayStart,
    #: The array opened by the last unmatched `ArrayStart` closed.
    ArrayEnd,
    #: A member name inside an object, carried in `value` as a `str`. The
    #: member's own value is the event after it.
    Key,
    #: A scalar: a string, a number, a bool or null, carried in `value` as
    #: itself. A null member is a `Value` whose `value` is null, which is why
    #: `kind` and not `value` is what a reader switches on.
    Value,
}

#: One structural event from a streaming `Parser`.
pub class Event {
    #: Which kind of event this is.
    pub let kind: EventKind

    #: The member name for `Key`, the scalar for `Value`, null otherwise.
    pub let value: any

    #: The 1-based line the event's first character sits on.
    pub let line: int

    #: The 1-based column the event's first character sits on.
    pub let column: int

    #: Record an event at `line` and `column`.
    pub fn init(self, kind: EventKind, value: any, line: int, column: int) {
        self.kind = kind
        self.value = value
        self.line = line
        self.column = column
    }

    fn __str__(self) -> str {
        return f"Event({self.kind}, {repr(self.value)}, {self.line}:{self.column})"
    }
}

#: A pull parser over one JSON document.
#:
#: `parse_document` builds the whole tree; `next_event` walks it one bracket,
#: name or scalar at a time. Mixing them is the point: read events until a
#: `Key` you care about, then `read_value` to materialise that subtree or
#: `skip_value` to step over it.
#:
#: ```
#: let parser = Parser("{\"small\": 1, \"huge\": [0, 1, 2]}")
#: parser.next_event().kind          # EventKind.ObjectStart
#: parser.next_event().value         # "small"
#: parser.read_value()               # 1
#: parser.next_event().value         # "huge"
#: parser.skip_value()
#: parser.next_event().kind          # EventKind.ObjectEnd
#: ```
pub class Parser {
    let text: str
    let length: int
    var index: int
    var line: int
    var line_start: int
    var stack: list[int]
    var counts: list[int]
    var wants_value: bool
    var done: bool

    #: Create a parser positioned at the start of `text`.
    pub fn init(self, text: str) {
        self.text = text
        self.length = text.len()
        self.index = 0
        self.line = 1
        self.line_start = 0
        self.stack = []
        self.counts = []
        self.wants_value = false
        self.done = false
    }

    #: Parse the one value the document holds and require nothing to follow it.
    #:
    #: ```
    #: Parser("[1, 2]").parse_document()    # [1, 2]
    #: ```
    pub fn parse_document(self) -> any {
        let value = self._read(0, true)
        self.done = true
        self._skip_whitespace()
        if self.index < self.length {
            throw self._error("unexpected content after the top-level value")
        }
        return value
    }

    #: Return the next structural event, or null once the document is complete.
    #:
    #: Raises `ParseError` when anything follows the top-level value.
    pub fn next_event(self) -> Event? {
        self._skip_whitespace()
        if self.wants_value {
            self.wants_value = false
            return self._item_event()
        }
        if self.stack.len() == 0 {
            if self.done {
                if self.index < self.length {
                    throw self._error("unexpected content after the top-level value")
                }
                return null
            }
            return self._item_event()
        }
        return self._container_event()
    }

    #: Parse the value the parser is positioned at and return it whole.
    #:
    #: Valid at the start of the document, after a `Key` event, or at an array
    #: element; raises `ValueError` anywhere else.
    pub fn read_value(self) -> any {
        self._prepare_value()
        let value = self._read(0, true)
        self._value_done()
        return value
    }

    #: Step over the value the parser is positioned at, building nothing.
    #:
    #: Accepts the same positions as `read_value`. The value is still scanned in
    #: full (a malformed subtree is an error whether or not you wanted it) but
    #: no list or dict is allocated for it.
    pub fn skip_value(self) -> void {
        self._prepare_value()
        self._read(0, false)
        self._value_done()
    }

    #: Report whether only whitespace remains.
    #:
    #: Skips that whitespace, which is insignificant in JSON.
    pub fn at_end(self) -> bool {
        self._skip_whitespace()
        return self.index >= self.length
    }

    #: Return the 1-based line and column the parser is stopped at.
    pub fn position(self) -> tuple[int, int] { return (self.line, self._column()) }

    fn _prepare_value(self) -> void {
        if self.wants_value {
            self.wants_value = false
            return
        }
        if self.stack.len() == 0 {
            if self.done { throw ValueError("the document has already been read to its end") }
            return
        }
        let top = self.stack.len() - 1
        if self.stack[top] == _OBJECT {
            throw ValueError("inside an object, read_value must follow a Key event")
        }
        self._skip_whitespace()
        self._separator(top, "]", "an array element")
        if self._at("]") { throw ValueError("the array has no further element to read") }
    }

    fn _item_event(self) -> Event {
        self._skip_whitespace()
        if self.index >= self.length {
            throw self._error("unexpected end of input: expected a JSON value")
        }
        let line = self.line
        let column = self._column()
        if self._at("{") {
            self._advance()
            self._push(_OBJECT)
            return Event(EventKind.ObjectStart, null, line, column)
        }
        if self._at("[") {
            self._advance()
            self._push(_ARRAY)
            return Event(EventKind.ArrayStart, null, line, column)
        }
        let value = self._scan_scalar()
        self._value_done()
        return Event(EventKind.Value, value, line, column)
    }

    fn _container_event(self) -> Event {
        let top = self.stack.len() - 1
        let is_object = self.stack[top] == _OBJECT
        let closing = is_object ? "}" : "]"
        if self._at(closing) {
            let end_line = self.line
            let end_column = self._column()
            self._advance()
            self._pop()
            let kind = is_object ? EventKind.ObjectEnd : EventKind.ArrayEnd
            return Event(kind, null, end_line, end_column)
        }
        self._separator(top, closing, is_object ? "an object member" : "an array element")
        if not is_object { return self._item_event() }
        let line = self.line
        let column = self._column()
        let key = self._scan_member_name()
        self._expect(":", "expected ':' after a member name")
        self.wants_value = true
        return Event(EventKind.Key, key, line, column)
    }

    fn _separator(self, top: int, closing: str, what: str) -> void {
        if self.counts[top] == 0 { return }
        self._expect(",", f"expected ',' or '{closing}' after {what}")
        self._skip_whitespace()
        if self._at(closing) { throw self._error(f"trailing comma before '{closing}'") }
    }

    fn _push(self, kind: int) -> void {
        if self.stack.len() >= MAX_DEPTH {
            throw self._error(f"nested deeper than the {MAX_DEPTH} level limit")
        }
        self.stack.push(kind)
        self.counts.push(0)
    }

    fn _pop(self) -> void {
        self.stack.pop()
        self.counts.pop()
        self._value_done()
    }

    fn _value_done(self) -> void {
        if self.stack.len() == 0 {
            self.done = true
            return
        }
        self.counts[self.counts.len() - 1] += 1
    }

    fn _read(self, depth: int, build: bool) -> any {
        self._skip_whitespace()
        if self.index >= self.length {
            throw self._error("unexpected end of input: expected a JSON value")
        }
        if self._at("{") { return self._read_object(depth, build) }
        if self._at("[") { return self._read_array(depth, build) }
        return self._scan_scalar()
    }

    fn _read_object(self, depth: int, build: bool) -> any {
        if depth >= MAX_DEPTH {
            throw self._error(f"nested deeper than the {MAX_DEPTH} level limit")
        }
        self._advance()
        let members: dict[str, any] = {}
        self._skip_whitespace()
        if self._at("}") {
            self._advance()
            return members
        }
        loop {
            let key = self._scan_member_name()
            self._expect(":", "expected ':' after a member name")
            let value = self._read(depth + 1, build)
            if build {
                if key in members { throw self._error(f"duplicate member name {repr(key)}") }
                members[key] = value
            }
            if self._tail("}", "an object member") { return members }
        }
    }

    fn _read_array(self, depth: int, build: bool) -> any {
        if depth >= MAX_DEPTH {
            throw self._error(f"nested deeper than the {MAX_DEPTH} level limit")
        }
        self._advance()
        let items: list[any] = []
        self._skip_whitespace()
        if self._at("]") {
            self._advance()
            return items
        }
        loop {
            let value = self._read(depth + 1, build)
            if build { items.push(value) }
            if self._tail("]", "an array element") { return items }
        }
    }

    fn _tail(self, closing: str, what: str) -> bool {
        self._skip_whitespace()
        if self._at(closing) {
            self._advance()
            return true
        }
        self._expect(",", f"expected ',' or '{closing}' after {what}")
        self._skip_whitespace()
        if self._at(closing) { throw self._error(f"trailing comma before '{closing}'") }
        return false
    }

    fn _scan_member_name(self) -> str {
        self._skip_whitespace()
        if self.index >= self.length {
            throw self._error("unexpected end of input: expected a member name")
        }
        if not self._at("\"") {
            throw self._error(
                f"expected a double-quoted member name, got {_show(self.text[self.index])}"
            )
        }
        return self._scan_string()
    }

    fn _scan_scalar(self) -> any {
        let ch = self.text[self.index]
        if ch == "\"" { return self._scan_string() }
        if ch == "-" or _is_digit(ch) { return self._scan_number() }
        if ch == "t" {
            self._expect_word("true")
            return true
        }
        if ch == "f" {
            self._expect_word("false")
            return false
        }
        if ch == "n" {
            self._expect_word("null")
            return null
        }
        if ch == "N" or ch == "I" {
            throw self._error("JSON has no NaN or Infinity literal")
        }
        if ch == "'" { throw self._error("JSON strings are double-quoted, never single-quoted") }
        if ch == "/" or ch == "#" { throw self._error("JSON has no comments") }
        if ch == "+" or ch == "." {
            throw self._error(f"a JSON number may not begin with {_show(ch)}")
        }
        throw self._error(f"unexpected character {_show(ch)}")
    }

    fn _scan_string(self) -> str {
        self._advance()
        let out = StringBuilder()
        loop {
            if self.index >= self.length { throw self._error("unterminated string") }
            let ch = self.text[self.index]
            if ch == "\"" {
                self._advance()
                return out.build()
            }
            if ch == "\\" {
                self._advance()
                out.push(self._scan_escape())
                continue
            }
            if ord(ch) < 0x20 {
                throw self._error(
                    f"a raw control character {_show(ch)} must be escaped inside a string"
                )
            }
            out.push(ch)
            self._advance()
        }
    }

    fn _scan_escape(self) -> str {
        if self.index >= self.length { throw self._error("the string ends with a lone backslash") }
        let marker = self.text[self.index]
        self._advance()
        if marker == "\"" { return "\"" }
        if marker == "\\" { return "\\" }
        if marker == "/" { return "/" }
        if marker == "b" { return "\x08" }
        if marker == "f" { return "\x0C" }
        if marker == "n" { return "\n" }
        if marker == "r" { return "\r" }
        if marker == "t" { return "\t" }
        if marker != "u" { throw self._error(f"unknown escape '\\{marker}'") }
        let first = self._scan_hex4()
        if first < 0xD800 or first > 0xDFFF { return chr(first) }
        if first >= 0xDC00 {
            throw self._error(
                f"lone low surrogate \\u{_hex4(first)}; a pair starts with \\uD800-\\uDBFF"
            )
        }
        let paired = self.index + 1 < self.length and
            self.text[self.index] == "\\" and
            self.text[self.index + 1] == "u"
        if not paired {
            throw self._error(
                f"high surrogate \\u{_hex4(first)} is not followed by \\uDC00-\\uDFFF"
            )
        }
        self._advance()
        self._advance()
        let second = self._scan_hex4()
        if second < 0xDC00 or second > 0xDFFF {
            throw self._error(
                f"high surrogate \\u{_hex4(first)} is followed by \\u{_hex4(second)}, " +
                    "which is not a low surrogate"
            )
        }
        return chr(0x10000 + (first - 0xD800 << 10) + (second - 0xDC00))
    }

    fn _scan_hex4(self) -> int {
        if self.index + 4 > self.length {
            throw self._error("a '\\u' escape needs four hexadecimal digits")
        }
        let digits = self.text[self.index:self.index + 4]
        var value = 0
        for digit in digits {
            let nibble = _hex_value(digit)
            if nibble < 0 {
                throw self._error(f"'\\u{digits}' is not four hexadecimal digits")
            }
            value = value * 16 + nibble
        }
        self.index += 4
        return value
    }

    fn _scan_number(self) -> any {
        let start = self.index
        if self._at("-") { self._advance() }
        if self.index >= self.length {
            throw self._error("a JSON number needs at least one digit")
        }
        let first = self.text[self.index]
        if first == "0" {
            self._advance()
            if self.index < self.length and _is_digit(self.text[self.index]) {
                throw self._error("a JSON number may not have a leading zero")
            }
        } elif _is_digit(first) {
            self._digits()
        } else {
            throw self._error(f"expected a digit, got {_show(first)}")
        }
        var is_float = false
        if self._at(".") {
            is_float = true
            self._advance()
            if not self._at_digit() {
                throw self._error("a JSON number needs at least one digit after '.'")
            }
            self._digits()
        }
        if self._at("e") or self._at("E") {
            is_float = true
            self._advance()
            if self._at("+") or self._at("-") { self._advance() }
            if not self._at_digit() {
                throw self._error("a JSON number needs at least one digit in its exponent")
            }
            self._digits()
        }
        let literal = self.text[start:self.index]
        if not is_float {
            let whole = to_int(literal)
            if whole is not null { return whole }
        }
        let value = to_float(literal)
        if value is null { throw self._error(f"malformed number '{literal}'") }
        return value
    }

    fn _digits(self) -> void {
        while self._at_digit() { self._advance() }
    }

    fn _at_digit(self) -> bool {
        return self.index < self.length and _is_digit(self.text[self.index])
    }

    fn _at(self, ch: str) -> bool {
        return self.index < self.length and self.text[self.index] == ch
    }

    fn _expect(self, expected: str, message: str) -> void {
        self._skip_whitespace()
        if not self._at(expected) { throw self._error(message) }
        self._advance()
    }

    fn _expect_word(self, word: str) -> void {
        let stop = self.index + word.len()
        if stop > self.length or self.text[self.index:stop] != word {
            throw self._error(f"expected '{word}'")
        }
        self.index = stop
    }

    fn _skip_whitespace(self) -> void {
        while self.index < self.length {
            let ch = self.text[self.index]
            if ch != " " and ch != "\t" and ch != "\n" and ch != "\r" { return }
            self._advance()
        }
    }

    fn _advance(self) -> void {
        if self.text[self.index] == "\n" {
            self.line += 1
            self.line_start = self.index + 1
        }
        self.index += 1
    }

    fn _column(self) -> int { return self.index - self.line_start + 1 }

    fn _error(self, message: str) -> ParseError {
        let line = self.line
        let column = self._column()
        var stop = self.line_start
        while stop < self.length and self.text[stop] != "\n" { stop += 1 }
        let source = self.text[self.line_start:stop].replace("\t", " ")
        let (excerpt, caret_column) = _window(source, column)
        let number = str(line)
        let gutter = repeat(" ", number.len())
        return ParseError(
            f"invalid JSON at line {line}, column {column}: {message}\n" +
                f"{gutter} |\n" +
                f"{number} | {excerpt}\n" +
                f"{gutter} | " +
                repeat(" ", caret_column - 1) +
                "^"
        )
    }
}

#: Parse `text` as one JSON document and return the value it holds.
#:
#: Objects become `dict[str, any]`, arrays become `list[any]`, and the three
#: literals become null, bool and the numbers. A number with no fraction and no
#: exponent is an `int`; anything else is a `float`.
#:
#: Raises `ParseError`, with the line, column and a caret excerpt, on anything
#: RFC 8259 does not allow.
#:
#: ```
#: parse("[1, 2.5, \"x\", true, null]")   # [1, 2.5, "x", true, null]
#: parse("{\"n\": 1}")["n"]               # 1
#: parse("\"\\uD83D\\uDE00\"")            # "😀"
#: ```
pub fn parse(text: str) -> any {
    let fast = __prim__.json_parse(text)
    if fast is not null { return fast[0] }
    return Parser(text).parse_document()
}

fn _is_digit(ch: str) -> bool {
    let code = ord(ch)
    return code >= 0x30 and code <= 0x39
}

fn _hex_value(ch: str) -> int {
    let code = ord(ch)
    if code >= 0x30 and code <= 0x39 { return code - 0x30 }
    if code >= 0x61 and code <= 0x66 { return code - 0x61 + 10 }
    if code >= 0x41 and code <= 0x46 { return code - 0x41 + 10 }
    return -1
}

pub fn _hex4(code: int) -> str {
    var out = ""
    var shift = 12
    while shift >= 0 {
        out = out + _HEX[code >> shift & 0xF]
        shift -= 4
    }
    return out
}

fn _show(ch: str) -> str {
    let code = ord(ch)
    if code < 0x20 or code == 0x7F { return "U+" + _hex4(code).upper() }
    return "'" + ch + "'"
}

fn _window(source: str, column: int) -> tuple[str, int] {
    let width = 72
    if source.len() <= width { return (source, column) }
    var start = column - 1 - width // 2
    if start < 0 { start = 0 }
    var stop = start + width
    if stop > source.len() {
        stop = source.len()
        start = stop - width
    }
    var piece = source[start:stop]
    var shift = start
    if start > 0 {
        piece = "..." + piece
        shift -= 3
    }
    if stop < source.len() { piece = piece + "..." }
    return (piece, column - shift)
}
