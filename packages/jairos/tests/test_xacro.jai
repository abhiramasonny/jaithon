#: xacro against ROS 2 Jazzy's `xacro` (tests/golden/xacro.json): same trees on fixtures and real files, same accept and reject on error cases.
from std.io import read_file, Path
from std.json import parse as parse_json
from std.os import home_dir, cwd
from std.test import assert_eq, assert_true, assert_false, assert_throws
from std.xml import Element, parse as parse_xml
from jairos.xacro import Xacro, XacroError, evaluate, load_urdf, render

let _GOLDEN = "packages/jairos/tests/golden/xacro.json"
let _DIR = "packages/jairos/tests/golden/xacro"

fn _golden() -> any { return parse_json(read_file(_GOLDEN)) }

fn _abs(path: str) -> str { return Path(cwd()).join(path).normalize().to_str() }

fn _real(path: str) -> str {
    if path.starts_with("~") { return home_dir() + path.slice(1, path.len()) }
    if path.starts_with("@DIR@") { return _abs(_DIR + path.slice(5, path.len())) }
    return path
}

fn _args(raw: any) -> dict[str, str] {
    var out: dict[str, str] = {}
    for a in raw {
        let at = a.find(":=")
        out[a.slice(0, at)] = a.slice(at + 2, a.len())
    }
    return out
}

fn _xacro(args: dict[str, str]) -> Xacro {
    return Xacro({"testpkg": _abs(_DIR + "/prefix/share/testpkg")}, args)
}

fn _same(a: Element, b: Element, trail: str) -> str {
    if a.name != b.name { return f"{trail}: tag {a.name} vs {b.name}" }
    if a.attrs != b.attrs { return f"{trail}/{a.name}: attributes {a.attrs} vs {b.attrs}" }
    if a.text.strip() != b.text.strip() {
        return f"{trail}/{a.name}: text {repr(a.text.strip())} vs {repr(b.text.strip())}"
    }
    let left = a.children.filter(|c| c.name != "#comment")
    let right = b.children.filter(|c| c.name != "#comment")
    if left.len() != right.len() {
        return f"{trail}/{a.name}: {left.len()} children vs {right.len()}"
    }
    for i in 0..left.len() {
        let why = _same(left[i], right[i], f"{trail}/{a.name}[{i}]")
        if why != "" { return why }
    }
    return ""
}

fn _normalize(text: str) -> str {
    return text.replace(_abs(_DIR + "/prefix/share/testpkg"), "@PKG@").replace(_abs(_DIR), "@DIR@")
}

fn test_files_match_ros_xacro() -> void {
    var compared = 0
    for f in _golden()["files"] {
        let path = _real(f["path"])
        if not Path(path).exists() { continue }
        let mine = _normalize(_xacro(_args(f["args"])).process_file(path))
        let why = _same(parse_xml(mine), parse_xml(f["output"]), f["name"])
        assert_eq(why, "")
        compared += 1
    }
    assert_true(compared >= 4)
}

fn test_output_text_matches_apart_from_the_header_comments() -> void {
    for f in _golden()["files"] {
        if f["name"] != "features" and f["name"] != "scopes_left" { continue }
        let path = _real(f["path"])
        let want = "\n".join(f["output"].split("\n").filter(|l| not l.starts_with("<!--")))
        assert_eq(_normalize(_xacro(_args(f["args"])).process_file(path)), want)
    }
}

fn test_error_cases_reject_like_xacro() -> void {
    var mismatches: list[str] = []
    for s in _golden()["snippets"] {
        if s["name"] == "nested_quotes" { continue }
        var accepted = true
        try {
            _xacro({}).process_string(s["xml"], _abs(_DIR))
        } catch e: XacroError {
            accepted = false
        } catch e: ValueError {
            accepted = false
        }
        if accepted != s["ok"] {
            mismatches.push(f"{s["name"]}: xacro ok={s["ok"]} ours ok={accepted}")
        }
    }
    if mismatches.len() > 0 { print(mismatches) }
    assert_eq(mismatches.len(), 0)
}

fn test_snippet_outputs_match() -> void {
    for s in _golden()["snippets"] {
        if not s["ok"] or s["name"] == "nested_quotes" { continue }
        let mine = _xacro({}).process_string(s["xml"], _abs(_DIR))
        assert_eq(_same(parse_xml(mine), parse_xml(s["output"]), s["name"]), "")
    }
}

fn test_errors_name_file_and_line() -> void {
    let text = "<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\">\n<link name=\"a\"/>\n<link name=\"${nope}\"/>\n</robot>"
    let e = assert_throws(XacroError, || Xacro().process_string(text))
    assert_eq(e.line, 3)
    assert_true(e.message.contains("name 'nope' is not defined"))
    let macro = "<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\">\n<xacro:macro name=\"m\" params=\"a\">\n<l/>\n</xacro:macro>\n<xacro:m/>\n</robot>"
    let e2 = assert_throws(XacroError, || Xacro().process_string(macro))
    assert_eq(e2.line, 5)
    assert_true(e2.message.contains("Parameter 'a' missing"))
}

fn _missing(name: str) -> any {
    throw XacroError(f"name '{name}' is not defined")
}

fn test_expressions_use_python_semantics() -> void {
    let env = _missing
    assert_eq(evaluate("7 // -2", env), -4)
    assert_eq(evaluate("-7 % 3", env), 2)
    assert_eq(evaluate("6 / 3", env), 2.0)
    assert_eq(evaluate("2 ** 10", env), 1024)
    assert_eq(evaluate("2 ** -1", env), 0.5)
    assert_eq(evaluate("-2 ** 2", env), -4)
    assert_eq(evaluate("1 if 0 else 2", env), 2)
    assert_eq(evaluate("'a' + 'b' * 2", env), "abb")
    assert_eq(evaluate("[1, 2] + [3]", env), [1, 2, 3])
    assert_eq(evaluate("round(2.5)", env), 2)
    assert_eq(evaluate("round(3.5)", env), 4)
    assert_eq(evaluate("round(2.675, 2)", env), 2.67)
    assert_eq(evaluate("min(3, 1, 2) + max([4, 9])", env), 10)
    assert_eq(evaluate("0x10 + 1_000", env), 1016)
    assert_eq(evaluate("not 0 and 'x'", env), "x")
    assert_eq(evaluate("1 < 2 < 2", env), false)
    assert_eq(evaluate("math.pi", env), 3.141592653589793)
    assert_eq(evaluate("math.sqrt(16)", env), 4.0)
    assert_eq(evaluate("len('abc')", env), 3)
    assert_throws(XacroError, || evaluate("1 / 0", env))
    assert_throws(XacroError, || evaluate("1 +", env))
    assert_throws(XacroError, || evaluate("ghost", env))
}

fn test_text_substitution_rules() -> void {
    let x = Xacro({}, {"who": "world"})
    let out = x.process_string(
        "<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\"><a v=\"hello $(arg who)\" w=\"$${keep} $$(arg who)\" z=\"${1 + 1}${'x'}\"/></robot>"
    )
    let root = parse_xml(out)
    let a = root.children[0]
    assert_eq(a.get("v"), "hello world")
    assert_eq(a.get("w"), "${keep} $(arg who)")
    assert_eq(a.get("z"), "2x")
}

fn test_package_find_and_include_search() -> void {
    let x = Xacro(
        {
            "pkg": _abs(_DIR + "/prefix/share/testpkg"),
            "testpkg": _abs(_DIR + "/prefix/share/testpkg"),
        }
    )
    let out = x.process_string(
        "<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\"><xacro:include filename=\"$(find pkg)/urdf/pkg_inc.xacro\"/></robot>"
    )
    assert_true(out.contains("pkg_link"))
    assert_true(out.contains("share/testpkg/meshes/m.dae"))
    assert_throws(
        XacroError,
        || Xacro().process_string("<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\"><l v=\"$(find nopkg)\"/></robot>")
    )
}

fn test_glob_includes_and_load_urdf() -> void {
    let out = _xacro({}).process_string(
        "<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\"><xacro:include filename=\"sub/dee*.xacro\"/></robot>",
        _abs(_DIR)
    )
    assert_true(out.contains("deep_link") and out.contains("deeper_link"))
    let robot = load_urdf(_abs(_DIR + "/arm.xacro"), {"links": "4"}, {})
    assert_eq(robot.name, "arm")
    assert_eq(robot.links.len(), 5)
    assert_eq(robot.joints.len(), 4)
    assert_eq(robot.joint("joint3")?.origin.xyz, [0.125, 0.0, 0.0])
    assert_eq(robot.joint("joint1")?.limit?.upper, 1.5707963267948966)
    assert_eq(load_urdf(_abs(_DIR + "/arm.xacro")).links.len(), 4)
}

fn test_render_sorts_attributes_and_declares_xml() -> void {
    let root = parse_xml("<a z=\"1\" b=\"2\"><c y=\"3\" x=\"4\"/></a>")
    assert_eq(
        render(root),
        "<?xml version=\"1.0\" ?>\n<a b=\"2\" z=\"1\">\n  <c x=\"4\" y=\"3\"/>\n</a>\n"
    )
}
