#: Parameters: types, values and descriptors (ranges with steps), the per-node store with its
#: pre-set, on-set and post-set stages, and overrides from `-p` and ROS YAML parameter files.
from std.io import read_file
from .yaml import parse_yaml, dump_yaml, YamlError
import jairos.msg.rcl_interfaces as rcl

#: The type of a parameter value, numbered like `rcl_interfaces/ParameterType`.
pub enum ParameterType {
    NOT_SET,
    BOOL,
    INTEGER,
    DOUBLE,
    STRING,
    BYTE_ARRAY,
    BOOL_ARRAY,
    INTEGER_ARRAY,
    DOUBLE_ARRAY,
    STRING_ARRAY,
}

let _TYPES: list[ParameterType] = [
    ParameterType.NOT_SET,
    ParameterType.BOOL,
    ParameterType.INTEGER,
    ParameterType.DOUBLE,
    ParameterType.STRING,
    ParameterType.BYTE_ARRAY,
    ParameterType.BOOL_ARRAY,
    ParameterType.INTEGER_ARRAY,
    ParameterType.DOUBLE_ARRAY,
    ParameterType.STRING_ARRAY,
]

let _TYPE_NAMES: list[str] = [
    "NOT_SET",
    "BOOL",
    "INTEGER",
    "DOUBLE",
    "STRING",
    "BYTE_ARRAY",
    "BOOL_ARRAY",
    "INTEGER_ARRAY",
    "DOUBLE_ARRAY",
    "STRING_ARRAY",
]

fn _tname(t: ParameterType) -> str { return _TYPE_NAMES[t.ordinal()] }

#: The `ParameterType` numbered `n` in `rcl_interfaces/ParameterType`.
pub fn parameter_type_from_int(n: int) -> ParameterType {
    if n < 0 or n >= _TYPES.len() { throw ValueError(f"{n} is not a parameter type number (0..9)") }
    return _TYPES[n]
}

#: Raised when getting or setting a parameter that was never declared.
pub class ParameterNotDeclaredError extends KeyError {
    pub fn init(self, message: str) { super(message) }
}

#: Raised when declaring a parameter twice.
pub class ParameterAlreadyDeclaredError extends KeyError {
    pub fn init(self, message: str) { super(message) }
}

#: Raised when a value does not fit the parameter's type, range, constraints or read-only flag.
pub class InvalidParameterValueError extends ValueError {
    pub fn init(self, message: str) { ValueError.init(self, message) }
}

#: A value of the wrong type for a statically typed parameter (for example a double for an integer).
pub class InvalidParameterTypeError extends InvalidParameterValueError { }

#: A change to a read-only parameter.
pub class ParameterImmutableError extends InvalidParameterValueError { }

#: Reading a parameter declared with a type but no value and no override.
pub class ParameterUninitializedError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: A parameter file that cannot be applied: bad YAML, a bad structure or mixed-type arrays.
pub class ParameterFileError extends ValueError {
    pub fn init(self, message: str) { super(message) }
}

fn _element_type(items: list[any]) -> ParameterType {
    var has_bool = false
    var has_int = false
    var has_float = false
    var has_str = false
    for x in items {
        if x is bool {
            has_bool = true
        } elif x is int {
            has_int = true
        } elif x is float {
            has_float = true
        } elif x is str {
            has_str = true
        } else {
            throw InvalidParameterTypeError(
                f"a parameter array cannot hold {type_of(x)} ({repr(x)}); arrays of arrays and maps are not parameters"
            )
        }
    }
    let kinds = (if has_bool {
        1
    } else {
        0
    }) + (if has_str {
        1
    } else {
        0
    }) + (if has_int or has_float {
        1
    } else {
        0
    })
    if kinds > 1 {
        throw InvalidParameterTypeError(f"a parameter array must hold one type, got {repr(items)}")
    }
    if has_bool { return ParameterType.BOOL_ARRAY }
    if has_float { return ParameterType.DOUBLE_ARRAY }
    if has_int { return ParameterType.INTEGER_ARRAY }
    return ParameterType.STRING_ARRAY
}

#: The parameter type of a Jaithon value. Integer and float items together make a DOUBLE_ARRAY; an
#: empty list is a STRING_ARRAY until a declared type says otherwise.
pub fn parameter_type_of(value: any) -> ParameterType {
    if value == null { return ParameterType.NOT_SET }
    if value is bool { return ParameterType.BOOL }
    if value is int { return ParameterType.INTEGER }
    if value is float { return ParameterType.DOUBLE }
    if value is str { return ParameterType.STRING }
    if value is bytes { return ParameterType.BYTE_ARRAY }
    if value is list or value is tuple { return _element_type(list(value)) }
    throw InvalidParameterTypeError(f"{type_of(value)} ({repr(value)}) is not a parameter type")
}

fn _is_array(t: ParameterType) -> bool { return t.ordinal() >= ParameterType.BYTE_ARRAY.ordinal() }

fn _normalize(value: any, t: ParameterType) -> any {
    if value == null { return null }
    if t == ParameterType.DOUBLE and value is int and not value is bool { return float(value) }
    if t == ParameterType.DOUBLE_ARRAY { return list(value).map(|x| float(x)) }
    if t == ParameterType.BYTE_ARRAY and value is list { return bytes(value) }
    if value is tuple { return list(value) }
    return value
}

fn _scalar_text(v: any, t: ParameterType) -> str {
    if t == ParameterType.BOOL { return if v { "true" } else { "false" } }
    if t == ParameterType.DOUBLE {
        let d: float = float(v)
        return f"{d:.6f}"
    }
    if t == ParameterType.BYTE_ARRAY {
        let b: int = v
        return f"0x{b:02x}"
    }
    return str(v)
}

#: A named parameter value.
pub class Parameter {
    pub let name: str
    pub let value: any
    pub let type_: ParameterType

    #: `type_` defaults to the type of `value`; giving it checks the value against it.
    pub fn init(self, name: str, value: any = null, type_: ParameterType? = null) {
        let t = type_ ?? parameter_type_of(value)
        if type_ != null and value != null {
            let got = parameter_type_of(value)
            let ok = got == t or
                t == ParameterType.DOUBLE and got == ParameterType.INTEGER or
                t == ParameterType.DOUBLE_ARRAY and got == ParameterType.INTEGER_ARRAY or
                _is_array(t) and value is list and value.len() == 0 or
                t == ParameterType.BYTE_ARRAY and got == ParameterType.INTEGER_ARRAY
            if not ok {
                throw InvalidParameterTypeError(
                    f"parameter '{name}': {repr(value)} is {_tname(got)}, not {_tname(t)}"
                )
            }
        }
        self.name = name
        self.type_ = t
        self.value = _normalize(value, t)
    }

    #: The value as an `rcl_interfaces/ParameterValue`.
    pub fn get_parameter_value(self) -> any { return value_to_msg(self.value, self.type_) }

    #: The parameter as an `rcl_interfaces/Parameter`.
    pub fn to_parameter_msg(self) -> any {
        return rcl.Parameter(self.name, self.get_parameter_value())
    }

    #: A parameter from an `rcl_interfaces/Parameter`.
    pub static fn from_parameter_msg(msg: any) -> Parameter {
        let pv = msg.value
        return Parameter(msg.name, value_from_msg(pv), parameter_type_from_int(pv.type_))
    }

    #: rclcpp's type name: "integer", "double", "bool_array", "not set", ...
    pub fn get_type_name(self) -> str {
        if self.type_ == ParameterType.NOT_SET { return "not set" }
        return _tname(self.type_).lower()
    }

    #: rclcpp's `value_to_string`: doubles as `%f`, byte arrays as `0x%02x`, arrays in brackets.
    pub fn value_to_string(self) -> str {
        if self.type_ == ParameterType.NOT_SET { return "not set" }
        if not (self.value is list or self.value is bytes) {
            return _scalar_text(self.value, self.type_)
        }
        let items: list[any] = list(self.value)
        let one = if self.type_ == ParameterType.BOOL_ARRAY {
            ParameterType.BOOL
        } elif self.type_ == ParameterType.DOUBLE_ARRAY {
            ParameterType.DOUBLE
        } elif self.type_ == ParameterType.BYTE_ARRAY {
            ParameterType.BYTE_ARRAY
        } else {
            ParameterType.STRING
        }
        return "[" + ", ".join(items.map(|v| _scalar_text(v, one))) + "]"
    }

    fn __eq__(self, other: any) -> bool {
        return other is Parameter and
            other.name == self.name and
            other.value == self.value and
            other.type_ == self.type_
    }

    fn __repr__(self) -> str { return f"Parameter({self.name}={repr(self.value)})" }
}

#: `value` as an `rcl_interfaces/ParameterValue` of type `t` (default: its own type).
pub fn value_to_msg(value: any, t: ParameterType? = null) -> any {
    let ty = t ?? parameter_type_of(value)
    let v = _normalize(value, ty)
    let m = rcl.ParameterValue(type_: ty.ordinal())
    if v == null { return m }
    if ty == ParameterType.BOOL {
        m.bool_value = v
    } elif ty == ParameterType.INTEGER {
        m.integer_value = v
    } elif ty == ParameterType.DOUBLE {
        m.double_value = v
    } elif ty == ParameterType.STRING {
        m.string_value = v
    } elif ty == ParameterType.BYTE_ARRAY {
        m.byte_array_value = v
    } elif ty == ParameterType.BOOL_ARRAY {
        m.bool_array_value = v
    } elif ty == ParameterType.INTEGER_ARRAY {
        m.integer_array_value = v
    } elif ty == ParameterType.DOUBLE_ARRAY {
        m.double_array_value = v
    } elif ty == ParameterType.STRING_ARRAY {
        m.string_array_value = v
    }
    return m
}

#: The Jaithon value an `rcl_interfaces/ParameterValue` holds (null for NOT_SET).
pub fn value_from_msg(pv: any) -> any {
    let t = pv.type_
    if t == 1 { return pv.bool_value }
    if t == 2 { return pv.integer_value }
    if t == 3 { return pv.double_value }
    if t == 4 { return pv.string_value }
    if t == 5 { return pv.byte_array_value }
    if t == 6 { return pv.bool_array_value }
    if t == 7 { return pv.integer_array_value }
    if t == 8 { return pv.double_array_value }
    if t == 9 { return pv.string_array_value }
    return null
}

#: Describes a parameter, like `rcl_interfaces/ParameterDescriptor`. `range` is a `(from, to)`
#: shorthand with an optional `step`; it becomes an integer or floating point range once the
#: parameter's type is known.
pub class ParameterDescriptor {
    pub var name: str
    pub var type_: ParameterType
    pub var description: str
    pub var additional_constraints: str
    pub var read_only: bool
    pub var dynamic_typing: bool
    #: At most one `rcl_interfaces/FloatingPointRange`.
    pub var floating_point_range: list[any]
    #: At most one `rcl_interfaces/IntegerRange`.
    pub var integer_range: list[any]
    pub var range: any
    pub var step: any

    pub fn init(
        self,
        description: str = "",
        read_only: bool = false,
        dynamic_typing: bool = false,
        range: any = null,
        step: any = null,
        additional_constraints: str = "",
        type_: ParameterType = ParameterType.NOT_SET,
        name: str = "",
        floating_point_range: list[any] = [],
        integer_range: list[any] = []
    ) {
        self.name = name
        self.type_ = type_
        self.description = description
        self.additional_constraints = additional_constraints
        self.read_only = read_only
        self.dynamic_typing = dynamic_typing
        self.floating_point_range = floating_point_range
        self.integer_range = integer_range
        self.range = range
        self.step = step
        if floating_point_range.len() > 0 and integer_range.len() > 0 {
            throw InvalidParameterValueError(
                "a parameter descriptor takes a floating point range or an integer range, not both"
            )
        }
        if floating_point_range.len() > 1 or integer_range.len() > 1 {
            throw InvalidParameterValueError("a parameter descriptor takes at most one range")
        }
    }

    #: A copy with the same fields.
    pub fn copy(self) -> ParameterDescriptor {
        return ParameterDescriptor(
            self.description,
            self.read_only,
            self.dynamic_typing,
            self.range,
            self.step,
            self.additional_constraints,
            self.type_,
            self.name,
            self.floating_point_range,
            self.integer_range
        )
    }

    #: Turn the `range` shorthand into a typed range for parameter type `t`.
    pub fn resolve_range(self, t: ParameterType) -> void {
        let r = self.range
        if r == null { return }
        let step = self.step
        if t == ParameterType.INTEGER or t == ParameterType.INTEGER_ARRAY {
            if not (r[0] is int and r[1] is int) {
                throw InvalidParameterValueError(
                    f"parameter '{self.name}' is an integer; its range ({r[0]}, {r[1]}) must be integers"
                )
            }
            self.integer_range = [rcl.IntegerRange(r[0], r[1], if step == null {
                0
            } else {
                int(step)
            })]
        } elif t == ParameterType.DOUBLE or t == ParameterType.DOUBLE_ARRAY {
            self.floating_point_range = [rcl.FloatingPointRange(float(r[0]), float(r[1]), if step == null {
                0.0
            } else {
                float(step)
            })]
        } else {
            throw InvalidParameterValueError(
                f"parameter '{self.name}' is {_tname(t)}; only integer and double parameters take a range"
            )
        }
        self.range = null
    }

    #: As an `rcl_interfaces/ParameterDescriptor`.
    pub fn to_msg(self) -> any {
        return rcl.ParameterDescriptor(
            self.name,
            self.type_.ordinal(),
            self.description,
            self.additional_constraints,
            self.read_only,
            self.dynamic_typing,
            self.floating_point_range,
            self.integer_range
        )
    }

    #: From an `rcl_interfaces/ParameterDescriptor`.
    pub static fn from_msg(m: any) -> ParameterDescriptor {
        return ParameterDescriptor(
            m.description,
            m.read_only,
            m.dynamic_typing,
            null,
            null,
            m.additional_constraints,
            parameter_type_from_int(m.type_),
            m.name,
            m.floating_point_range,
            m.integer_range
        )
    }

    fn __repr__(self) -> str {
        return f"ParameterDescriptor({self.name}, {_tname(self.type_)}, read_only={self.read_only})"
    }
}

fn _as_descriptor(d: any) -> ParameterDescriptor {
    if d == null { return ParameterDescriptor() }
    if d is ParameterDescriptor { return d.copy() }
    return ParameterDescriptor.from_msg(d)
}

#: The outcome of setting parameters.
pub class SetParametersResult {
    pub let successful: bool
    pub let reason: str

    pub fn init(self, successful: bool, reason: str = "") {
        self.successful = successful
        self.reason = reason
    }

    #: As an `rcl_interfaces/SetParametersResult`.
    pub fn to_msg(self) -> any { return rcl.SetParametersResult(self.successful, self.reason) }

    fn __repr__(self) -> str {
        return f"SetParametersResult({self.successful}, {repr(self.reason)})"
    }
}

#: A registered parameter callback; pass it back to the matching `remove_*` call.
pub class ParameterCallbackHandle {
    pub let callback: any

    pub fn init(self, callback: any) { self.callback = callback }
}

fn _doubles_close(a: float, b: float) -> bool {
    let scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) <= 1e-9 * scale
}

fn _check_one(name: str, d: ParameterDescriptor, v: any) -> str? {
    for r in d.integer_range {
        if v is int and not v is bool {
            if v < r.from_value or v > r.to_value {
                return f"parameter '{name}' = {v} is outside its range [{r.from_value}, {r.to_value}]"
            }
            if r.step > 0 and v != r.to_value and (v - r.from_value) % r.step != 0 {
                return f"parameter '{name}' = {v} is not on the step {r.step} from {r.from_value}"
            }
        }
    }
    for r in d.floating_point_range {
        if v is float or v is int and not v is bool {
            let x = float(v)
            let inside = x >= r.from_value and x <= r.to_value or
                _doubles_close(x, r.from_value) or
                _doubles_close(x, r.to_value)
            if not inside {
                return f"parameter '{name}' = {x} is outside its range [{r.from_value}, {r.to_value}]"
            }
            if r.step > 0.0 and not _doubles_close(x, r.to_value) {
                let k = (x - r.from_value) / r.step
                if not _doubles_close(float(int(k + 0.5)) * r.step + r.from_value, x) {
                    return f"parameter '{name}' = {x} is not on the step {r.step} from {r.from_value}"
                }
            }
        }
    }
    return null
}

#: Why `value` breaks the ranges of `d`, or null when it fits.
pub fn range_violation(name: str, d: ParameterDescriptor, value: any) -> str? {
    if value == null { return null }
    if value is list {
        for x in value {
            let why = _check_one(name, d, x)
            if why != null { return why }
        }
        return null
    }
    return _check_one(name, d, value)
}

fn _type_hint(want: ParameterType, got: ParameterType) -> str {
    if want == ParameterType.INTEGER and got == ParameterType.DOUBLE {
        return "; write it without a fractional part, or declare the parameter as a double"
    }
    if want == ParameterType.STRING and got != ParameterType.STRING {
        return "; quote it to keep it a string (YAML reads 1, 1.0 and true as numbers and booleans)"
    }
    if want == ParameterType.BOOL and got == ParameterType.STRING {
        return "; write true or false without quotes"
    }
    return "; declare it with dynamic_typing to allow changing its type"
}

#: The value `value` takes in a parameter of type `want`: integers widen to doubles (also inside
#: arrays) and an empty list fits any array type; any other difference raises a typed error.
pub fn conform(name: str, want: ParameterType, value: any, what: str) -> any {
    if value == null or want == ParameterType.NOT_SET {
        return _normalize(value, parameter_type_of(value))
    }
    let got = parameter_type_of(value)
    if got == want { return _normalize(value, want) }
    if want == ParameterType.DOUBLE and got == ParameterType.INTEGER { return float(value) }
    if want == ParameterType.DOUBLE_ARRAY and got == ParameterType.INTEGER_ARRAY {
        return _normalize(value, want)
    }
    if _is_array(want) and value is list and value.len() == 0 { return _normalize(value, want) }
    if want == ParameterType.BYTE_ARRAY and got == ParameterType.INTEGER_ARRAY {
        return bytes(value)
    }
    throw InvalidParameterTypeError(
        f"parameter '{name}' is {_tname(want)} but {what} is {_tname(got)} ({repr(value)}){_type_hint(want, got)}"
    )
}

class _Change {
    pub let name: str
    pub let value: any
    pub let type_: ParameterType
    pub let kind: str

    pub fn init(self, name: str, value: any, type_: ParameterType, kind: str) {
        self.name = name
        self.value = value
        self.type_ = type_
        self.kind = kind
    }
}

#: One node's parameters: values, declared types and descriptors, overrides, the three callback
#: stages, and change notification. A node owns one; its parameter methods delegate here.
#:
#: Callback stages, as in rclcpp and rclpy: pre-set callbacks may rewrite the list being set,
#: on-set callbacks validate it (the most recently added runs first) and post-set callbacks run
#: after the change is committed. `listener(new, changed, deleted)` (lists of `Parameter`) runs
#: after every committed change; the node publishes `/parameter_events` from it.
pub class ParameterStore {
    pub var values: dict[str, any]
    pub var types: dict[str, ParameterType]
    pub var descriptors: dict[str, ParameterDescriptor]
    pub var overrides: dict[str, any]
    pub let allow_undeclared: bool
    pub let owner_name: str
    pub var listener: any
    pub var pre_set: list[any]
    pub var on_set: list[any]
    pub var post_set: list[any]

    pub fn init(self, owner_name: str, overrides: dict[str, any], allow_undeclared: bool) {
        self.owner_name = owner_name
        self.overrides = overrides
        self.allow_undeclared = allow_undeclared
        self.values = {}
        self.types = {}
        self.descriptors = {}
        self.listener = null
        self.pre_set = []
        self.on_set = []
        self.post_set = []
    }

    #: Declare `name`. `value` is a default value, a `ParameterType` (typed, no default) or null
    #: (dynamically typed). An override wins over the default unless `ignore_override`. On-set and
    #: post-set callbacks run for the initial value. Returns the parameter.
    pub fn declare(
        self,
        name: str,
        value: any = null,
        descriptor: any = null,
        ignore_override: bool = false
    ) -> Parameter {
        if name == "" or name.starts_with(".") or name.ends_with(".") or name.contains("..") {
            throw InvalidParameterValueError(f"'{name}' is not a valid parameter name")
        }
        if self.values.has(name) or self.types.has(name) {
            throw ParameterAlreadyDeclaredError(
                f"parameter '{name}' is already declared on {self.owner_name}"
            )
        }
        let d = _as_descriptor(descriptor)
        d.name = name
        var t = ParameterType.NOT_SET
        var v: any = value
        if value is ParameterType {
            t = value
            v = null
        } elif value != null {
            t = parameter_type_of(value)
        }
        if d.type_ != ParameterType.NOT_SET {
            if t != ParameterType.NOT_SET and value != null {
                v = conform(name, d.type_, v, "its default")
            }
            t = d.type_
        }
        if not ignore_override and self.overrides.has(name) {
            let o = self.overrides[name]
            v = if d.dynamic_typing {
                _normalize(o, parameter_type_of(o))
            } else {
                conform(name, t, o, "the override")
            }
        } else {
            v = conform(name, t, v, "its default")
        }
        if t == ParameterType.NOT_SET {
            if v == null { d.dynamic_typing = true } else { t = parameter_type_of(v) }
        }
        d.type_ = if d.dynamic_typing and v != null { parameter_type_of(v) } else { t }
        d.resolve_range(t)
        let why = range_violation(name, d, v)
        if why != null { throw InvalidParameterValueError(why) }
        let p = Parameter(name, v, if v == null {
            ParameterType.NOT_SET
        } else {
            parameter_type_of(v)
        })
        let r = self.validate([p])
        if not r.successful {
            throw InvalidParameterValueError(
                f"parameter '{name}' was rejected by an on-set callback: {r.reason}"
            )
        }
        self.descriptors[name] = d
        self.types[name] = t
        if v != null { self.values[name] = v }
        self.notify([p], [], [], [p])
        return p
    }

    #: Is `name` declared?
    pub fn has(self, name: str) -> bool { return self.types.has(name) }

    #: The parameter `name`. Undeclared names raise unless undeclared parameters are allowed (then
    #: they read NOT_SET); a typed parameter without a value raises `ParameterUninitializedError`.
    pub fn get(self, name: str) -> Parameter {
        if not self.types.has(name) {
            if self.allow_undeclared { return Parameter(name, null) }
            throw ParameterNotDeclaredError(
                f"parameter '{name}' is not declared on {self.owner_name}"
            )
        }
        if not self.values.has(name) {
            let t = self.types[name]
            if t != ParameterType.NOT_SET and not self.descriptors[name].dynamic_typing {
                throw ParameterUninitializedError(
                    f"parameter '{name}' on {self.owner_name} is declared as {_tname(t)} without a default and was not overridden; pass -p {name}:=<value> or set it first"
                )
            }
            return Parameter(name, null)
        }
        let v = self.values[name]
        return Parameter(name, v, parameter_type_of(v))
    }

    #: Every declared name, sorted.
    pub fn names(self) -> list[str] { return sorted(self.types.keys()) }

    #: The descriptor of `name`.
    pub fn describe(self, name: str) -> ParameterDescriptor {
        if not self.types.has(name) {
            if self.allow_undeclared {
                return ParameterDescriptor(name: name, dynamic_typing: true)
            }
            throw ParameterNotDeclaredError(
                f"parameter '{name}' is not declared on {self.owner_name}"
            )
        }
        return self.descriptors[name]
    }

    #: The current type of `name` (NOT_SET when it has no value).
    pub fn type_of(self, name: str) -> ParameterType {
        if not self.types.has(name) {
            if self.allow_undeclared { return ParameterType.NOT_SET }
            throw ParameterNotDeclaredError(
                f"parameter '{name}' is not declared on {self.owner_name}"
            )
        }
        if not self.values.has(name) { return ParameterType.NOT_SET }
        return parameter_type_of(self.values[name])
    }

    #: Remove `name`. Read-only and statically typed parameters cannot be undeclared.
    pub fn undeclare(self, name: str) -> void {
        if not self.types.has(name) {
            throw ParameterNotDeclaredError(
                f"parameter '{name}' is not declared on {self.owner_name}"
            )
        }
        let d = self.descriptors[name]
        if d.read_only {
            throw ParameterImmutableError(
                f"parameter '{name}' is read-only and cannot be undeclared"
            )
        }
        if not d.dynamic_typing {
            throw InvalidParameterTypeError(
                f"parameter '{name}' is statically typed ({_tname(self.types[name])}) and cannot be undeclared; declare it with dynamic_typing to allow it"
            )
        }
        let old = self.get(name)
        self.values.remove(name)
        self.types.remove(name)
        self.descriptors.remove(name)
        self.notify([], [], [old], [])
    }

    fn validate(self, params: list[Parameter]) -> SetParametersResult {
        for cb in self.on_set {
            let r = cb(params)
            if r == null {
                throw TypeError(
                    "an on-set parameters callback returned null; return a SetParametersResult"
                )
            }
            if not r.successful { return r }
        }
        return SetParametersResult(true)
    }

    fn plan(self, p: Parameter) -> _Change {
        if not self.types.has(p.name) {
            if not self.allow_undeclared {
                throw ParameterNotDeclaredError(
                    f"parameter '{p.name}' is not declared on {self.owner_name}"
                )
            }
            if p.value == null { return _Change(p.name, null, ParameterType.NOT_SET, "none") }
            return _Change(p.name, p.value, parameter_type_of(p.value), "new")
        }
        let d = self.descriptors[p.name]
        if d.read_only { throw ParameterImmutableError(f"parameter '{p.name}' is read-only") }
        if p.value == null {
            if not d.dynamic_typing {
                throw InvalidParameterTypeError(
                    f"parameter '{p.name}' is statically typed ({_tname(self.types[p.name])}); setting it to NOT_SET would undeclare it"
                )
            }
            return _Change(p.name, null, ParameterType.NOT_SET, "deleted")
        }
        let want = self.types[p.name]
        let v = if d.dynamic_typing {
            p.value
        } else {
            conform(p.name, want, p.value, "the new value")
        }
        let why = range_violation(p.name, d, v)
        if why != null { throw InvalidParameterValueError(why) }
        return _Change(p.name, v, parameter_type_of(v), if self.values.has(p.name) {
            "changed"
        } else {
            "new_value"
        })
    }

    #: Set every parameter in `params` or none of them. Returns one result.
    pub fn set_atomically(self, params: list[Parameter]) -> SetParametersResult {
        var list_: list[Parameter] = params
        for cb in self.pre_set {
            let out = cb(list_)
            if out != null { list_ = out }
        }
        if list_.len() == 0 {
            return SetParametersResult(
                false,
                "the parameter list is empty after the pre-set callbacks"
            )
        }
        var changes: list[_Change] = []
        for p in list_ {
            try {
                changes.push(self.plan(p))
            } catch e: InvalidParameterValueError {
                return SetParametersResult(false, e.message)
            }
        }
        let normalized = changes.map(|c| Parameter(c.name, c.value, c.type_))
        let r = self.validate(normalized)
        if not r.successful { return r }
        var new_: list[Parameter] = []
        var changed: list[Parameter] = []
        var deleted: list[Parameter] = []
        for c in changes {
            let p = Parameter(c.name, c.value, c.type_)
            if c.kind == "deleted" {
                deleted.push(self.get(c.name))
                self.values.remove(c.name)
                self.types.remove(c.name)
                self.descriptors.remove(c.name)
            } elif c.kind == "new" {
                self.types[c.name] = c.type_
                self.descriptors[c.name] = ParameterDescriptor(
                    name: c.name,
                    type_: c.type_,
                    dynamic_typing: true
                )
                self.values[c.name] = c.value
                new_.push(p)
            } elif c.kind != "none" {
                self.values[c.name] = c.value
                if self.descriptors[c.name].dynamic_typing {
                    self.descriptors[c.name].type_ = c.type_
                }
                changed.push(p)
            }
        }
        self.notify(new_, changed, deleted, normalized)
        return SetParametersResult(true)
    }

    #: Set each parameter on its own (each one atomically). Returns one result per parameter.
    pub fn set(self, params: list[Parameter]) -> list[SetParametersResult] {
        var out: list[SetParametersResult] = []
        for p in params {
            if not self.types.has(p.name) and not self.allow_undeclared {
                throw ParameterNotDeclaredError(
                    f"parameter '{p.name}' is not declared on {self.owner_name}"
                )
            }
            out.push(self.set_atomically([p]))
        }
        return out
    }

    fn notify(
        self,
        new_: list[Parameter],
        changed: list[Parameter],
        deleted: list[Parameter],
        set_list: list[Parameter]
    ) -> void {
        if set_list.len() > 0 {
            for cb in self.post_set { cb(set_list) }
        }
        let l = self.listener
        if l != null and new_.len() + changed.len() + deleted.len() > 0 {
            l(new_, changed, deleted)
        }
    }

    #: rclcpp's `list_parameters(prefixes, depth)`: names under the prefixes (all with none), at
    #: most `depth` levels below them (0 means any), and the prefixes of the names found.
    pub fn list(self, prefixes: list[str] = [], depth: int = 0) -> (list[str], list[str]) {
        var names: list[str] = []
        var found: list[str] = []
        for name in self.names() {
            var take = prefixes.len() == 0 and (depth == 0 or name.count(".") < depth)
            for prefix in prefixes {
                if name == prefix {
                    take = true
                } elif name.starts_with(prefix + ".") {
                    let rest = name.slice(prefix.len() + 1, name.len())
                    if depth == 0 or rest.count(".") < depth { take = true }
                }
            }
            if not take { continue }
            names.push(name)
            let dot = name.rfind(".")
            if dot > 0 {
                let pre = name.slice(0, dot)
                if not found.contains(pre) { found.push(pre) }
            }
        }
        return (names, found)
    }

    #: Every parameter whose name starts with `prefix.`, keyed by the rest of the name (rclpy's
    #: `get_parameters_by_prefix`).
    pub fn by_prefix(self, prefix: str) -> dict[str, Parameter] {
        var out: dict[str, Parameter] = {}
        let p = if prefix == "" { "" } else { prefix + "." }
        for name in self.names() {
            if name.starts_with(p) and self.values.has(name) {
                out[name.slice(p.len(), name.len())] = self.get(name)
            }
        }
        return out
    }

    #: The parameters as the nested dict a parameter file holds under `ros__parameters`.
    pub fn as_tree(self) -> dict[str, any] {
        var out: dict[str, any] = {}
        for name in self.names() {
            if not self.values.has(name) { continue }
            let parts = name.split(".")
            var level = out
            for i in 0..parts.len() - 1 {
                let key = parts[i]
                if not level.has(key) or not level[key] is dict { level[key] = {} }
                level = level[key]
            }
            level[parts[parts.len() - 1]] = self.values[name]
        }
        return out
    }
}

#: One node entry of a parameter file: the node name pattern and its flattened parameters.
pub class ParamFileEntry {
    #: A fully qualified node name, possibly with `*` (one name token) and `**` (any number).
    pub let pattern: str
    pub let params: dict[str, any]

    pub fn init(self, pattern: str, params: dict[str, any]) {
        self.pattern = pattern
        self.params = params
    }
}

fn _flatten(prefix: str, tree: dict[str, any], out: dict[str, any], where: str) -> void {
    for (k, v) in tree.items() {
        let name = if prefix == "" { k } else { prefix + "." + k }
        if v is dict {
            _flatten(name, v, out, where)
        } elif v is list {
            try {
                let t = _element_type(v)
                out[name] = _normalize(v, t)
            } catch e: InvalidParameterTypeError {
                throw ParameterFileError(f"{where}: parameter '{name}': {e.message}")
            }
        } elif v == null {
            throw ParameterFileError(f"{where}: parameter '{name}' has no value")
        } else {
            out[name] = v
        }
    }
}

fn _collect(path: str, tree: dict[str, any], out: list[ParamFileEntry], where: str) -> void {
    for (k, v) in tree.items() {
        if k == "ros__parameters" {
            if not v is dict {
                throw ParameterFileError(f"{where}: ros__parameters of {path} must be a mapping")
            }
            var params: dict[str, any] = {}
            _flatten("", v, params, where)
            let pattern = if path.starts_with("/") { path } else { "/" + path }
            out.push(ParamFileEntry(pattern, params))
        } elif v is dict {
            let sub = if path == "" {
                k
            } elif path.ends_with("/") or k.starts_with("/") {
                path + k
            } else {
                path + "/" + k
            }
            _collect(sub, v, out, where)
        } else {
            throw ParameterFileError(
                f"{where}: '{k}' under {if path == "" { "the top level" } else { path }} is not a node; parameters go under <node name>: ros__parameters:"
            )
        }
    }
}

#: Read parameter file text in the ROS format: node names (or `/**`, `/ns/**`, `/*/node`) as keys,
#: possibly split over nested keys, each with a `ros__parameters` mapping; nested mappings become
#: dotted names.
pub fn parse_params_text(text: str, source: str = "<params>") -> list[ParamFileEntry] {
    var tree: any = null
    try {
        tree = parse_yaml(text, source)
    } catch e: YamlError {
        throw ParameterFileError(e.message)
    }
    var out: list[ParamFileEntry] = []
    if tree == null { return out }
    if not tree is dict {
        throw ParameterFileError(f"{source}: a parameter file is a mapping of node names")
    }
    _collect("", tree, out, source)
    return out
}

#: Read the parameter file at `path`.
pub fn load_params_file(path: str) -> list[ParamFileEntry] {
    var text = ""
    try {
        text = read_file(path)
    } catch e: Error {
        throw ParameterFileError(f"cannot read parameter file {path}: {e.message}")
    }
    return parse_params_text(text, path)
}

fn _match_tokens(pat: list[str], pi: int, name: list[str], ni: int) -> bool {
    if pi == pat.len() { return ni == name.len() }
    let p = pat[pi]
    if p == "**" {
        for k in ni..name.len() + 1 { if _match_tokens(pat, pi + 1, name, k) { return true } }
        return false
    }
    if ni == name.len() { return false }
    if p == "*" or p == name[ni] { return _match_tokens(pat, pi + 1, name, ni + 1) }
    return false
}

#: Does node name pattern `pattern` match the fully qualified node name `fqn`?
pub fn node_pattern_matches(pattern: str, fqn: str) -> bool {
    let pat = pattern.split("/").filter(|t| t != "")
    let name = fqn.split("/").filter(|t| t != "")
    return _match_tokens(pat, 0, name, 0)
}

#: The overrides for node `fqn` from `entries`, in order (later entries win).
pub fn overrides_for(entries: list[ParamFileEntry], fqn: str) -> dict[str, any] {
    var out: dict[str, any] = {}
    for e in entries {
        if node_pattern_matches(e.pattern, fqn) {
            for (k, v) in e.params.items() { out[k] = v }
        }
    }
    return out
}

#: The YAML parameter file text for one node: `fqn: ros__parameters: ...`.
pub fn dump_params(fqn: str, tree: dict[str, any]) -> str {
    var top: dict[str, any] = {}
    top[fqn] = {"ros__parameters": tree}
    return dump_yaml(top)
}
