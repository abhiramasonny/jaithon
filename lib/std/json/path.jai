from std.str import to_int
from std.json.reader import parse

#: Follow a dotted path into a parsed document, or return `default`.
#:
#: A path is member names joined by `.`, with `[i]` for array elements and a
#: negative subscript counting from the end. A step that is missing, out of
#: range, or the wrong container type yields `default` — probing an optional
#: corner of a document is ordinary — but a malformed path raises
#: `ValueError`, since that's a bug in the caller, not the data.
#:
#: A member name containing `.` or `[` cannot be addressed this way; index the
#: dict directly for those.
#:
#: ```
#: let document = parse("{\"a\": {\"b\": [10, 20]}}")
#: get_path(document, "a.b[1]")           # 20
#: get_path(document, "a.b[-1]")          # 20
#: get_path(document, "a.missing", 0)     # 0
#: ```
pub fn get_path(value: any, path: str, default: any = null) -> any {
    var current = value
    for step in _path_steps(path) {
        if isinstance(step, int) {
            if not isinstance(current, list) { return default }
            var position = step
            if position < 0 { position += current.len() }
            if position < 0 or position >= current.len() { return default }
            current = current[position]
        } else {
            if not isinstance(current, dict) { return default }
            if step not in current { return default }
            current = current[step]
        }
    }
    return current
}

fn _path_steps(path: str) -> list[any] {
    if path.len() == 0 { throw ValueError("a path must not be empty") }
    let steps: list[any] = []
    let length = path.len()
    var index = 0
    while index < length {
        if path[index] == "[" {
            var close = index + 1
            while close < length and path[close] != "]" { close += 1 }
            if close >= length { throw ValueError(f"unterminated '[' in path {repr(path)}") }
            let digits = path[index + 1:close]
            let subscript = to_int(digits)
            if subscript is null {
                throw ValueError(f"path {repr(path)} has a non-integer subscript {repr(digits)}")
            }
            steps.push(subscript)
            index = close + 1
        } else {
            var stop = index
            while stop < length and path[stop] != "." and path[stop] != "[" { stop += 1 }
            if stop == index { throw ValueError(f"empty segment in path {repr(path)}") }
            steps.push(path[index:stop])
            index = stop
        }
        if index < length and path[index] == "." {
            index += 1
            if index >= length { throw ValueError(f"path {repr(path)} ends with '.'") }
        }
    }
    return steps
}
