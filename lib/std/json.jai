#: Read and write JSON, strictly, with positions on every error.
#:
#: The reader implements RFC 8259 and nothing more — extensions like trailing
#: commas or unquoted names are rejected rather than silently accepted, since
#: that would turn a malformed document into a silently different one.
#:
#: Every syntax error raises `ParseError` with the line, column and a caret
#: excerpt: a minified document is one long line, and "expected ','" alone
#: doesn't say which of the four thousand commas is missing.
#:
#: ```
#: parse("{\"a\": [1, 2]}")           # {"a": [1, 2]}
#: stringify({"a": 1})                # "{\"a\":1}"
#: get_path(parse("{\"a\":[7]}"), "a[0]")   # 7
#: ```
#:
#: `parse` builds the whole document in memory; for larger inputs, drive a
#: `Parser` event by event instead.
from std.json.mapping import from_class, to_class
from std.json.path import get_path
from std.json.reader import Event, EventKind, MAX_DEPTH, Parser, parse
from std.json.writer import JsonSerializable, stringify

export { from_class, to_class }
export { get_path }
export { Event, EventKind, MAX_DEPTH, Parser, parse }
export { JsonSerializable, stringify }
