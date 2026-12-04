#: The IDL front ends: `.msg`, `.srv` and `.action` text, the `.idl` subset rosidl generates (checked
#: against the `.msg` definition of the same type), and the file:line errors both raise.
from jairos.idl.model import IdlError, InterfaceSet, MessageDef, FieldType
from jairos.idl.model import ARRAY_NONE, ARRAY_FIXED, ARRAY_BOUNDED, ARRAY_UNBOUNDED
from jairos.idl.msg import parse_msg, parse_srv, parse_action, load_interfaces, check_references
from jairos.idl.idl import parse_idl
from std.io import read_file, Path
from std.test import assert_eq, assert_true, assert_false

let _INTERFACES = "packages/jairos/interfaces"
let _IDL = "packages/jairos/tests/golden/idl"

let _ALL_KINDS = """# a comment
bool b true
byte by 255
char c 65
float32 f32 1.5
float64 f64 -2.5e3
int8 i8 -128
uint8 u8 255
int16 i16 -300
uint16 u16 65535
int32 i32 5
uint32 u32 4000000000
int64 i64 -9000000000
uint64 u64 9000000000
string s "hi there"
wstring w 'single'
string<=8 bounded "abc"
wstring<=4 wbounded
float64[3] fixed [1.0, 2.0, 3.0]
int32[<=4] limited [1, 2]
int8[] open
string[] names ["a, b", 'c']
geometry_msgs/Vector3 nested
Vector3 same_package
builtin_interfaces/Time stamp
Header header
uint8 FLAG=0x1F
string GREETING="hello world"
float64 LIMIT = 2.5
bool YES=true  # trailing comment
"""

fn _field(m: MessageDef, name: str) -> any {
    for f in m.fields {
        if f.name == name { return f }
    }
    throw KeyError(name)
}

fn _constant(m: MessageDef, name: str) -> any {
    for c in m.constants {
        if c.name == name { return c }
    }
    throw KeyError(name)
}

fn _message(run: fn() -> any) -> str {
    try {
        run()
    } catch e: IdlError {
        return e.message
    }
    return ""
}

fn test_every_field_type_and_default() -> void {
    let m = parse_msg(_ALL_KINDS, "demo_msgs", "Everything", "all.msg")
    assert_eq(m.fields.len(), 25)
    assert_eq(m.constants.len(), 4)
    assert_eq(_field(m, "b").default, true)
    assert_eq(_field(m, "by").default, 255)
    assert_eq(_field(m, "c").default, 65)
    assert_eq(_field(m, "f32").default, 1.5)
    assert_eq(_field(m, "f64").default, -2500.0)
    assert_eq(_field(m, "i8").default, -128)
    assert_eq(_field(m, "u16").default, 65535)
    assert_eq(_field(m, "u32").default, 4000000000)
    assert_eq(_field(m, "i64").default, -9000000000)
    assert_eq(_field(m, "s").default, "hi there")
    assert_eq(_field(m, "w").default, "single")
    assert_eq(_field(m, "bounded").default, "abc")
    assert_eq(_field(m, "bounded").ftype.string_bound, 8)
    assert_eq(_field(m, "wbounded").ftype.string_bound, 4)
    assert_eq(_field(m, "wbounded").ftype.base, "wstring")
    assert_true(_field(m, "wbounded").default == null)
    assert_eq(_field(m, "fixed").ftype.array, ARRAY_FIXED)
    assert_eq(_field(m, "fixed").ftype.size, 3)
    assert_eq(_field(m, "fixed").default, [1.0, 2.0, 3.0])
    assert_eq(_field(m, "limited").ftype.array, ARRAY_BOUNDED)
    assert_eq(_field(m, "limited").ftype.size, 4)
    assert_eq(_field(m, "limited").default, [1, 2])
    assert_eq(_field(m, "open").ftype.array, ARRAY_UNBOUNDED)
    assert_eq(_field(m, "names").default, ["a, b", "c"])
    assert_eq(_field(m, "nested").ftype.nested_name(), "geometry_msgs/msg/Vector3")
    assert_eq(_field(m, "same_package").ftype.nested_name(), "demo_msgs/msg/Vector3")
    assert_eq(_field(m, "stamp").ftype.nested_name(), "builtin_interfaces/msg/Time")
    assert_eq(_field(m, "header").ftype.nested_name(), "std_msgs/msg/Header")
    assert_eq(_constant(m, "FLAG").value, 31)
    assert_eq(_constant(m, "GREETING").value, "hello world")
    assert_eq(_constant(m, "LIMIT").value, 2.5)
    assert_eq(_constant(m, "YES").value, true)
    assert_eq(str(_field(m, "limited").ftype), "int32[<=4]")
}

fn test_services_and_actions_split_on_separators() -> void {
    let s = parse_srv("int64 a\nint64 b\n---\nint64 sum\n", "demo_msgs", "Add", "add.srv")
    assert_eq(s.request.full_name(), "demo_msgs/srv/Add_Request")
    assert_eq(s.response.full_name(), "demo_msgs/srv/Add_Response")
    assert_eq(s.request.fields.len(), 2)
    assert_eq(s.event().full_name(), "demo_msgs/srv/Add_Event")
    let a = parse_action(
        "int32 order\n---\nint32[] sequence\n---\nint32[] partial\n",
        "demo_msgs",
        "Count",
        "count.action"
    )
    assert_eq(a.goal.name, "Count_Goal")
    assert_eq(a.send_goal().full_name(), "demo_msgs/action/Count_SendGoal")
    assert_eq(a.feedback_message().fields.len(), 2)
    assert_eq(a.messages().len(), 10)
}

fn test_errors_name_file_and_line() -> void {
    assert_eq(
        _message(|| parse_msg("int32 ok\nint32 Bad\n", "p", "M", "f.msg")),
        "f.msg:2: 'Bad' is an invalid field name. It should have the pattern '^(?!.*__)(?!.*_$)[a-z][a-z0-9_]*$'"
    )
    assert_eq(
        _message(|| parse_msg("\n\nfoo\n", "p", "M", "f.msg")),
        "f.msg:3: 'foo' needs a type and a name"
    )
    assert_true(
        _message(|| parse_msg("uint8 x 300\n", "p", "M", "f.msg")).starts_with(
            "f.msg:1: invalid value '300' for type uint8"
        )
    )
    assert_true(
        _message(|| parse_msg("# c\nfloat64[0] x\n", "p", "M", "f.msg")).starts_with(
            "f.msg:2: the size of array type"
        )
    )
    assert_true(
        _message(|| parse_msg("string<=0 s\n", "p", "M", "f.msg")).starts_with(
            "f.msg:1: the upper bound of the string type"
        )
    )
    assert_eq(
        _message(|| parse_msg("int32 a\nint32 a\n", "p", "M", "f.msg")),
        "f.msg:2: duplicate field name 'a'"
    )
    assert_eq(
        _message(|| parse_msg("int32 X=1\nint32 X=2\n", "p", "M", "f.msg")),
        "f.msg:2: duplicate constant name 'X'"
    )
    assert_true(
        _message(|| parse_msg("string[2] s [\"a\"]\n", "p", "M", "f.msg")).contains(
            "array must have exactly 2 elements, not 1"
        )
    )
    assert_true(
        _message(|| parse_msg("pkg/lower x\n", "p", "M", "f.msg")).contains("invalid message name")
    )
    assert_true(
        _message(|| parse_msg("Thing/Other/Deep x\n", "p", "M", "f.msg")).contains(
            "not a valid type name"
        )
    )
    assert_true(
        _message(|| parse_msg("int32 lower=1\n", "p", "M", "f.msg")).contains(
            "invalid constant name"
        )
    )
    assert_true(
        _message(|| parse_msg("Foo bar=1\n", "p", "M", "f.msg")).contains(
            "must be a primitive type"
        )
    )
    assert_true(
        _message(|| parse_msg("bool b maybe\n", "p", "M", "f.msg")).contains(
            "must be either 'true'"
        )
    )
    assert_true(
        _message(|| parse_srv("int32 a\n", "p", "S", "s.srv")).starts_with(
            "s.srv:1: expected 1 '---'"
        )
    )
    assert_true(
        _message(|| parse_action("int32 a\n---\nint32 b\n", "p", "A", "a.action")).contains(
            "expected 2 '---'"
        )
    )
    assert_true(
        _message(|| parse_srv("int32 a\n---\nint32 b\nbad\n", "p", "S", "s.srv")).starts_with(
            "s.srv:4: 'bad' needs"
        )
    )
}

fn test_unknown_nested_type_is_reported_at_its_field() -> void {
    let set = InterfaceSet()
    set.add_message(parse_msg("int32 a\nmissing_pkg/Missing m\n", "p", "M", "m.msg"))
    assert_eq(
        _message(|| check_references(set)),
        "m.msg:2: p/msg/M refers to unknown message type missing_pkg/msg/Missing"
    )
}

fn test_vendored_set_loads_whole() -> void {
    let set = load_interfaces(_INTERFACES)
    assert_eq(set.messages.len(), 728)
    assert_eq(set.services.len(), 119)
    assert_eq(set.actions.len(), 20)
    assert_eq(set.lookup("geometry_msgs/msg/Quaternion").fields[3].default, 1.0)
}

fn _same(a: MessageDef, b: MessageDef) -> str {
    if a.fields.len() != b.fields.len() {
        return f"{a.full_name()}: field count {a.fields.len()} vs {b.fields.len()}"
    }
    for i in 0..a.fields.len() {
        let x = a.fields[i]
        let y = b.fields[i]
        if x.name != y.name or x.ftype != y.ftype or x.default != y.default {
            return f"{a.full_name()}.{x.name}: {x.ftype} {x.default} vs {y.ftype} {y.default}"
        }
    }
    if a.constants.len() != b.constants.len() { return f"{a.full_name()}: constant count" }
    for i in 0..a.constants.len() {
        let x = a.constants[i]
        let y = b.constants[i]
        if x.name != y.name or x.ctype != y.ctype or x.value != y.value {
            return f"{a.full_name()}.{x.name}: {x.value} vs {y.value}"
        }
    }
    return ""
}

fn test_idl_files_match_the_msg_definitions() -> void {
    let reference = load_interfaces(_INTERFACES)
    var seen = 0
    for path in Path(_IDL).glob("*/*/*.idl") {
        let parsed = parse_idl(read_file(path.to_str()), path.to_str())
        for name in parsed.messages.keys() {
            if not reference.messages.has(name) { continue }
            assert_eq(_same(reference.messages[name], parsed.messages[name]), "", path.to_str())
            seen += 1
        }
        for name in parsed.services.keys() {
            if reference.services.has(name) { seen += 1 }
        }
    }
    assert_true(seen >= 40, f"compared only {seen} structs")
}

fn test_idl_groups_services_and_actions() -> void {
    let fib = parse_idl(read_file(_IDL + "/example_interfaces/action/Fibonacci.idl"))
    assert_eq(fib.actions.len(), 1)
    assert_eq(fib.actions["example_interfaces/action/Fibonacci"].goal.fields[0].name, "order")
    let add = parse_idl(read_file(_IDL + "/example_interfaces/srv/AddTwoInts.idl"))
    assert_eq(add.services.len(), 1)
    assert_eq(add.services["example_interfaces/srv/AddTwoInts"].response.fields[0].name, "sum")
}

fn test_idl_typedef_arrays_and_empty_structs() -> void {
    let gid = parse_idl(read_file(_IDL + "/rmw_dds_common/msg/Gid.idl"))
    let data = gid.messages["rmw_dds_common/msg/Gid"].fields[0].ftype
    assert_eq(data.array, ARRAY_FIXED)
    assert_eq(data.size, 16)
    assert_eq(data.base, "uint8")
    let empty = parse_idl(read_file(_IDL + "/std_msgs/msg/Empty.idl"))
    assert_eq(empty.messages["std_msgs/msg/Empty"].fields.len(), 0)
}

fn test_idl_small_forms() -> void {
    let text = """
// line comment
/* block
   comment */
#include "other/msg/Thing.idl"
module demo {
  module msg {
    module Thing_Constants {
      const int8 LOW = -5;
      const string NAME = "a" "b";
    };
    @verbatim (language="comment", text="doc")
    struct Thing {
      @default (value=7)
      unsigned long count;
      sequence<double, 3> few;
      sequence<string<4>> tags;
      long long big;
      boolean flag;
      demo::msg::Other other;
      @key octet raw[2];
      @default (value="(1, 2, 3)")
      sequence<int32> numbers;
    };
    struct Other { double v; };
  };
};
"""
    let set = parse_idl(text, "thing.idl")
    let m = set.messages["demo/msg/Thing"]
    assert_eq(m.fields[0].ftype.base, "uint32")
    assert_eq(m.fields[0].default, 7)
    assert_eq(m.fields[1].ftype.array, ARRAY_BOUNDED)
    assert_eq(m.fields[1].ftype.size, 3)
    assert_eq(m.fields[2].ftype.string_bound, 4)
    assert_eq(m.fields[3].ftype.base, "int64")
    assert_eq(m.fields[5].ftype.nested_name(), "demo/msg/Other")
    assert_eq(m.fields[6].ftype.array, ARRAY_FIXED)
    assert_eq(m.fields[7].default, [1, 2, 3])
    assert_eq(m.constants[0].value, -5)
    assert_eq(m.constants[1].value, "ab")
}

fn test_idl_errors_name_file_and_line() -> void {
    assert_eq(
        _message(
            || parse_idl("module a {\n  module msg {\n    struct S {\n      int32 x\n    };\n  };\n};\n", "bad.idl")
        ),
        "bad.idl:5: expected ';', found '}'"
    )
    assert_eq(
        _message(|| parse_idl("struct S { int32 x; };\n", "bad.idl")),
        "bad.idl:1: struct S must be inside a package::msg, package::srv or package::action module"
    )
    assert_eq(
        _message(
            || parse_idl("module a { module msg { struct S { int32 x[2][3]; }; }; };\n", "bad.idl")
        ),
        "bad.idl:1: x: multi-dimensional arrays are not supported"
    )
    assert_eq(
        _message(|| parse_idl("/* never closed\n", "bad.idl")),
        "bad.idl:1: unterminated comment"
    )
    assert_eq(
        _message(
            || parse_idl("module a {\n  module msg {\n    struct S { $ };\n  };\n};\n", "bad.idl")
        ),
        "bad.idl:3: unexpected character '$'"
    )
    assert_eq(
        _message(
            || parse_idl("module a { module msg { struct S { long double x; }; }; };\n", "bad.idl")
        ),
        "bad.idl:1: long double is not supported"
    )
}
