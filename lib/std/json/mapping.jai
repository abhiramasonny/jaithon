from std.json.reader import MAX_DEPTH, parse
from std.json.writer import JsonSerializable, stringify

#: Build an instance of `cls` from `data`, checking each field as it goes.
#:
#: A member naming no declared field raises `ValueError` — a typo in a config
#: file should be reported, not ignored. The instance is built via `cls()`
#: rather than raw allocation so a field absent from `data` keeps its declared
#: default instead of going null; a class whose `init` demands arguments is
#: allocated raw instead, defaults unset.
#:
#: Each value is checked against the expected type, taken from `types[name]`
#: or else the field's declared default. An `int` is promoted to `float`
#: because JSON writes `1.0` as `1`, and a `dict` against a class type
#: recurses into nested classes.
#:
#: ```
#: class Port {
#:     pub var number: int = 0
#:     pub var host: str = "localhost"
#:     pub fn init(self) { }
#: }
#: let port = to_class(Port, parse("{\"number\": 8080}"))
#: port.number   # 8080
#: port.host     # "localhost"
#: ```
pub fn to_class(cls: any, data: dict[str, any], types: dict[str, any]? = null) -> any {
    let instance = _blank(cls)
    let fields = _field_names(instance)
    if fields.len() == 0 {
        throw TypeError(f"{cls} declares no readable fields to fill from JSON")
    }
    let declared: dict[str, any] = types ?? {}
    for key in data.keys() {
        if key not in fields {
            throw ValueError(f"unknown member {repr(key)}; {cls} declares {fields}")
        }
    }
    for name in fields {
        if name not in data { continue }
        let expected = declared.get(name, null) ?? _type_of(_field_of(instance, name))
        __prim__.obj_set_field(instance, name, _fit(data[name], expected, name))
    }
    return instance
}

#: Convert `instance` into a dict of its fields, ready for `stringify`.
#:
#: Every field `dir` reports whose name does not begin with `_` is included,
#: and nested instances become nested dicts. Raises `ValueError` on a
#: structure that contains itself.
#:
#: ```
#: class Point {
#:     pub var x: int = 1
#:     pub var y: int = 2
#:     pub fn init(self) { }
#: }
#: stringify(from_class(Point()), sort_keys: true)   # "{\"x\":1,\"y\":2}"
#: ```
pub fn from_class(instance: any) -> dict[str, any] { return _from_class(instance, 0) }

fn _from_class(instance: any, depth: int) -> dict[str, any] {
    if depth >= MAX_DEPTH {
        throw ValueError(f"nested deeper than the {MAX_DEPTH} level limit")
    }
    let out: dict[str, any] = {}
    for name in _field_names(instance) {
        out[name] = _jsonable(_field_of(instance, name), depth + 1)
    }
    return out
}

fn _jsonable(value: any, depth: int) -> any {
    if _is_scalar(value) { return value }
    if depth >= MAX_DEPTH {
        throw ValueError(f"nested deeper than the {MAX_DEPTH} level limit")
    }
    if isinstance(value, list) or isinstance(value, tuple) {
        return [_jsonable(item, depth + 1) for item in value]
    }
    if isinstance(value, dict) {
        return {key: _jsonable(item, depth + 1) for (key, item) in value.items()}
    }
    if isinstance(value, JsonSerializable) { return _jsonable(value.to_json(), depth + 1) }
    if isinstance(value, set) {
        throw TypeError("JSON has no set type; convert the set to a list first")
    }
    return _from_class(value, depth + 1)
}

fn _blank(cls: any) -> any {
    try {
        return cls()
    } catch _error: TypeError {
        return __prim__.obj_new(cls)
    }
}

fn _field_names(value: any) -> list[str] {
    let names: list[str] = []
    for name in dir(value) {
        if name.len() == 0 or name[0] == "_" { continue }
        if callable(_field_of(value, name)) { continue }
        names.push(name)
    }
    return names
}

fn _field_of(value: any, name: str) -> any {
    try {
        return __prim__.obj_get_field(value, name)
    } catch _missing: AttributeError {
        return null
    }
}

fn _type_of(sample: any) -> any {
    if sample is null { return null }
    return type_of(sample)
}

# `expected` arrives either as a type name — which is what `type_of()` on a
# declared default hands back — or as the type itself, when the caller listed it
# in `types`. Both are accepted, and the two are told apart by their own type.
fn _fit(value: any, expected: any, name: str) -> any {
    if expected is null { return value }
    if isinstance(expected, str) {
        if type_of(value) == expected { return value }
        if expected == "float" and isinstance(value, int) { return float(value) }
        throw TypeError(_mismatch(name, expected, value))
    }
    if isinstance(value, expected) { return value }
    if isinstance(value, int) and isinstance(0.0, expected) { return float(value) }
    if isinstance(value, dict) { return to_class(expected, value) }
    throw TypeError(_mismatch(name, expected, value))
}

fn _mismatch(name: str, expected: any, value: any) -> str {
    return f"field {repr(name)} expects {expected}, got {type_of(value)} ({repr(value)})"
}

fn _is_scalar(value: any) -> bool {
    if value is null { return true }
    if isinstance(value, bool) or isinstance(value, str) { return true }
    return isinstance(value, int) or isinstance(value, float)
}
