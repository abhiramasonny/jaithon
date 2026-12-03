#: ROS 2 Python launch files (`*.launch.py`) translated statically into the launch model: the
#: Python subset launch files use is parsed and evaluated symbolically, never run.
from std.io import read_file
from std.str import StringBuilder
from .model import Action, Cond, Description, LaunchError, ParamValue, Sub, SubCall, as_sub
from .model import arg_action, exec_action, include_action, let_action, on_event_action
from .model import group_action, timer_action

let _STATIC = "jaiROS translates Python launch files statically, without running Python"
let _FIX = "express it with launch substitutions and conditions, or write the launch file as XML or YAML launch or as a ros.App"
let _STR_PREFIXES = ["r", "u", "b", "f", "br", "rb", "fr", "rf"]
let _OPS3 = ["**=", "//=", ">>=", "<<=", "..."]
let _OPS2 = [
    "**",
    "//",
    "==",
    "!=",
    "<=",
    ">=",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "->",
    ":=",
    "<<",
    ">>",
    "|=",
    "&=",
    "^=",
    "@=",
]
let _OPS1 = "+-*/%()[]{},:.;=<>@|&^~"
let _AUG = ["+=", "-=", "*=", "/=", "//=", "%=", "**="]
let _SIMPLE_UNSUPPORTED = [
    "global",
    "nonlocal",
    "del",
    "raise",
    "assert",
    "break",
    "continue",
    "yield",
]
let _BUILTINS = [
    "str",
    "int",
    "float",
    "bool",
    "len",
    "list",
    "tuple",
    "dict",
    "range",
    "enumerate",
    "zip",
    "sorted",
    "print",
    "open",
    "isinstance",
    "min",
    "max",
]
let _LAUNCH_ROOTS = ["launch", "launch_ros", "launch_xml", "launch_yaml"]
let _NODE_KW = [
    "package",
    "executable",
    "name",
    "namespace",
    "exec_name",
    "parameters",
    "remappings",
    "arguments",
    "ros_arguments",
    "output",
    "respawn",
    "respawn_delay",
    "respawn_max_retries",
    "additional_env",
    "prefix",
    "sigterm_timeout",
    "sigkill_timeout",
    "on_exit",
    "condition",
    "emulate_tty",
    "log_cmd",
    "cached_output",
]
let _EXEC_KW = [
    "cmd",
    "cwd",
    "name",
    "env",
    "additional_env",
    "shell",
    "output",
    "respawn",
    "respawn_delay",
    "respawn_max_retries",
    "prefix",
    "on_exit",
    "sigterm_timeout",
    "sigkill_timeout",
    "condition",
    "emulate_tty",
    "log_cmd",
    "cached_output",
]
let _IGNORED_KW = ["emulate_tty", "log_cmd", "cached_output", "condition"]
let _SCALAR_KW = [
    "package",
    "executable",
    "plugin",
    "name",
    "namespace",
    "exec_name",
    "output",
    "respawn",
    "respawn_delay",
    "respawn_max_retries",
    "prefix",
    "sigterm_timeout",
    "sigkill_timeout",
    "autostart",
    "cwd",
    "shell",
]
let _TRANSITIONS: dict[str, int] = {
    "TRANSITION_CREATE": 0,
    "TRANSITION_CONFIGURE": 1,
    "TRANSITION_CLEANUP": 2,
    "TRANSITION_ACTIVATE": 3,
    "TRANSITION_DEACTIVATE": 4,
    "TRANSITION_UNCONFIGURED_SHUTDOWN": 5,
    "TRANSITION_INACTIVE_SHUTDOWN": 6,
    "TRANSITION_ACTIVE_SHUTDOWN": 7,
    "TRANSITION_DESTROY": 8,
}
let _TRANSITION_LABELS = [
    "create",
    "configure",
    "cleanup",
    "activate",
    "deactivate",
    "shutdown",
    "shutdown",
    "shutdown",
    "destroy",
]
let _HANDLERS: dict[str, list[str]] = {
    "OnProcessStart": ["process_start", "target_action", "on_start"],
    "OnProcessExit": ["process_exit", "target_action", "on_exit"],
    "OnProcessIO": ["process_io", "target_action", "on_stdout"],
    "OnShutdown": ["shutdown", "", "on_shutdown"],
    "OnExecutionComplete": ["execution_complete", "target_action", "on_completion"],
}
let _SUBST_CALLS: dict[str, list[str]] = {
    "FindPackageShare": ["find-pkg-share", "package"],
    "FindPackagePrefix": ["find-pkg-prefix", "package"],
    "FindExecutable": ["find-exec", "name"],
    "ExecutableInPackage": ["exec-in-package", "executable", "package"],
    "ThisLaunchFileDir": ["dirname"],
    "ThisLaunchFile": ["filename"],
    "AnonName": ["anon", "name"],
    "NotSubstitution": ["not", "value"],
    "AndSubstitution": ["and", "left", "right"],
    "OrSubstitution": ["or", "left", "right"],
    "EqualsSubstitution": ["equals", "left", "right"],
    "NotEqualsSubstitution": ["not-equals", "left", "right"],
    "LaunchLogDir": ["launch-log-dir"],
}
let _SIMPLE_ACTIONS: dict[str, list[str]] = {
    "PushRosNamespace": ["push_ros_namespace", "namespace:namespace"],
    "PushROSNamespace": ["push_ros_namespace", "namespace:namespace"],
    "SetRemap": ["set_remap", "src:from", "dst:to"],
    "SetParametersFromFile": ["set_parameters_from_file", "filename:file"],
    "SetUseSimTime": ["set_use_sim_time", "value:value"],
    "SetEnvironmentVariable": ["set_env", "name:name", "value:value"],
    "UnsetEnvironmentVariable": ["unset_env", "name:name"],
    "ResetEnvironment": ["reset_env"],
}
let _SOURCES = [
    "PythonLaunchDescriptionSource",
    "FrontendLaunchDescriptionSource",
    "AnyLaunchDescriptionSource",
    "XMLLaunchDescriptionSource",
    "YAMLLaunchDescriptionSource",
]

class _PyTok {
    pub let kind: str
    pub let value: any
    pub let line: int

    pub fn init(self, kind: str, value: any, line: int) {
        self.kind = kind
        self.value = value
        self.line = line
    }
}

fn _py_digit(c: str) -> bool { return c >= "0" and c <= "9" }

fn _py_name_start(c: str) -> bool {
    return c >= "a" and c <= "z" or c >= "A" and c <= "Z" or c == "_"
}

fn _unescape(s: str) -> str {
    if not s.contains("\\") { return s }
    let sb = StringBuilder()
    var i = 0
    while i < s.len() {
        let c = s[i]
        if c != "\\" or i + 1 >= s.len() {
            sb.push(c)
            i += 1
            continue
        }
        let e = s[i + 1]
        i += 2
        if e == "n" {
            sb.push("\n")
        } elif e == "t" {
            sb.push("\t")
        } elif e == "r" {
            sb.push("\r")
        } elif e == "\\" or e == "'" or e == "\"" {
            sb.push(e)
        } elif e != "\n" {
            sb.push("\\")
            sb.push(e)
        }
    }
    return sb.build()
}

fn _fparts(body: str, raw: bool, path: str, line: int) -> list[any] {
    var parts: list[any] = []
    var lit = ""
    var i = 0
    let n = body.len()
    while i < n {
        let c = body[i]
        if c == "{" and i + 1 < n and body[i + 1] == "{" {
            lit = lit + "{"
            i += 2
        } elif c == "}" and i + 1 < n and body[i + 1] == "}" {
            lit = lit + "}"
            i += 2
        } elif c == "{" {
            if lit != "" {
                parts.push(if raw { lit } else { _unescape(lit) })
                lit = ""
            }
            var depth = 0
            var quote = ""
            var j = i + 1
            while j < n {
                let d = body[j]
                if quote != "" {
                    if d == quote { quote = "" }
                } elif d == "'" or d == "\"" {
                    quote = d
                } elif d == "(" or d == "[" or d == "{" {
                    depth += 1
                } elif d == ")" or d == "]" or d == "}" {
                    if depth == 0 { break }
                    depth -= 1
                } elif depth == 0 and (d == ":" or d == "!" and j + 1 < n and body[j + 1] != "=") {
                    break
                }
                j += 1
            }
            let expr = body.slice(i + 1, j)
            var conv = ""
            var spec = ""
            if j < n and body[j] == "!" {
                conv = if j + 1 < n { body[j + 1] } else { "" }
                j += 2
            }
            if j < n and body[j] == ":" {
                var k = j + 1
                while k < n and body[k] != "}" { k += 1 }
                spec = body.slice(j + 1, k)
                j = k
            }
            if j >= n or body[j] != "}" {
                throw LaunchError(
                    [f"{path}:{line}: invalid Python launch file: f-string is missing '}}'"]
                )
            }
            parts.push([expr, conv, spec])
            i = j + 1
        } else {
            lit = lit + c
            i += 1
        }
    }
    if lit != "" { parts.push(if raw { lit } else { _unescape(lit) }) }
    return parts
}

class _PyLexer {
    pub let text: str
    pub let path: str
    pub var pos: int
    pub var line: int
    pub var depth: int
    pub var out: list[_PyTok]

    pub fn init(self, text: str, path: str, line: int = 1) {
        self.text = text
        self.path = path
        self.pos = 0
        self.line = line
        self.depth = 0
        self.out = []
    }

    pub fn fail(self, why: str) -> LaunchError {
        return LaunchError([f"{self.path}:{self.line}: invalid Python launch file: {why}"])
    }

    pub fn push(self, kind: str, value: any) -> void {
        self.out.push(_PyTok(kind, value, self.line))
    }

    pub fn run(self) -> list[_PyTok] {
        var indents: list[int] = [0]
        var line_start = true
        let n = self.text.len()
        while self.pos < n {
            if line_start and self.depth == 0 {
                var col = 0
                var j = self.pos
                while j < n and
                    (self.text[j] == " " or self.text[j] == "\t" or self.text[j] == "\x0c") {
                    col = if self.text[j] == "\t" { col + 8 - col % 8 } else { col + 1 }
                    j += 1
                }
                if j >= n {
                    self.pos = j
                    break
                }
                let c = self.text[j]
                if c == "\n" or c == "\r" or c == "#" {
                    while j < n and self.text[j] != "\n" { j += 1 }
                    if j < n {
                        j += 1
                        self.line += 1
                    }
                    self.pos = j
                    continue
                }
                self.pos = j
                line_start = false
                if col > indents[indents.len() - 1] {
                    indents.push(col)
                    self.push("indent", null)
                } else {
                    while col < indents[indents.len() - 1] {
                        indents.pop()
                        self.push("dedent", null)
                    }
                    if col != indents[indents.len() - 1] {
                        throw self.fail("inconsistent indentation")
                    }
                }
                continue
            }
            let c = self.text[self.pos]
            if c == "\n" {
                if self.depth == 0 {
                    self.push("nl", null)
                    line_start = true
                }
                self.line += 1
                self.pos += 1
            } elif c == " " or c == "\t" or c == "\r" or c == "\x0c" {
                self.pos += 1
            } elif c == "#" {
                while self.pos < n and self.text[self.pos] != "\n" { self.pos += 1 }
            } elif c == "\\" {
                var j = self.pos + 1
                if j < n and self.text[j] == "\r" { j += 1 }
                if j >= n or self.text[j] != "\n" { throw self.fail("unexpected '\\'") }
                self.pos = j + 1
                self.line += 1
            } elif c == "\"" or c == "'" {
                self.string("")
            } elif _py_name_start(c) {
                var j = self.pos
                while j < n and (_py_name_start(self.text[j]) or _py_digit(self.text[j])) { j += 1 }
                let word = self.text.slice(self.pos, j)
                if j < n and
                    (self.text[j] == "\"" or self.text[j] == "'") and
                    _STR_PREFIXES.contains(word.lower()) {
                    self.pos = j
                    self.string(word.lower())
                } else {
                    self.push("name", word)
                    self.pos = j
                }
            } elif _py_digit(c) or
                c == "." and self.pos + 1 < n and _py_digit(self.text[self.pos + 1]) {
                self.number()
            } else {
                self.op()
            }
        }
        if self.out.len() > 0 and self.out[self.out.len() - 1].kind != "nl" {
            self.push("nl", null)
        }
        while indents.len() > 1 {
            indents.pop()
            self.push("dedent", null)
        }
        self.push("end", null)
        return self.out
    }

    pub fn string(self, prefix: str) -> void {
        let start = self.line
        let raw = prefix.contains("r")
        let n = self.text.len()
        let q = self.text[self.pos]
        let triple = self.pos + 2 < n and
            self.text[self.pos + 1] == q and
            self.text[self.pos + 2] == q
        let qlen = if triple { 3 } else { 1 }
        var j = self.pos + qlen
        let body_start = j
        loop {
            if j >= n {
                throw LaunchError(
                    [f"{self.path}:{start}: invalid Python launch file: unterminated string"]
                )
            }
            let c = self.text[j]
            if c == "\\" {
                if j + 1 < n and self.text[j + 1] == "\n" { self.line += 1 }
                j += 2
                continue
            }
            if c == "\n" {
                if not triple {
                    throw LaunchError(
                        [
                            f"{self.path}:{start}: invalid Python launch file: unterminated string",
                        ]
                    )
                }
                self.line += 1
            }
            if c == q and
                (not triple or j + 2 < n and self.text[j + 1] == q and self.text[j + 2] == q) {
                break
            }
            j += 1
        }
        let body = self.text.slice(body_start, j)
        self.pos = j + qlen
        if prefix.contains("f") {
            self.out.push(_PyTok("fstr", _fparts(body, raw, self.path, start), start))
        } else {
            self.out.push(_PyTok("str", if raw { body } else { _unescape(body) }, start))
        }
    }

    pub fn number(self) -> void {
        let text = self.text
        let n = text.len()
        let i = self.pos
        if text[i] == "0" and i + 1 < n and "xXoObB".contains(text[i + 1]) {
            let base = if "xX".contains(text[i + 1]) {
                16
            } elif "oO".contains(text[i + 1]) {
                8
            } else {
                2
            }
            var j = i + 2
            var v = 0
            while j < n and ("0123456789abcdefABCDEF".contains(text[j]) or text[j] == "_") {
                if text[j] != "_" { v = v * base + "0123456789abcdef".find(text[j].lower()) }
                j += 1
            }
            self.push("num", v)
            self.pos = j
            return
        }
        var j = i
        var is_float = false
        while j < n and (_py_digit(text[j]) or text[j] == "_") { j += 1 }
        if j < n and text[j] == "." {
            is_float = true
            j += 1
            while j < n and (_py_digit(text[j]) or text[j] == "_") { j += 1 }
        }
        if j < n and (text[j] == "e" or text[j] == "E") {
            var k = j + 1
            if k < n and (text[k] == "+" or text[k] == "-") { k += 1 }
            if k < n and _py_digit(text[k]) {
                is_float = true
                j = k
                while j < n and _py_digit(text[j]) { j += 1 }
            }
        }
        if j < n and (text[j] == "j" or text[j] == "J") { throw self.fail("complex numbers") }
        let digits = text.slice(i, j).replace("_", "")
        if is_float {
            let v: any = digits.to_float() ?? 0.0
            self.push("num", v)
        } else {
            let v: any = digits.to_int() ?? 0
            self.push("num", v)
        }
        self.pos = j
    }

    pub fn op(self) -> void {
        let n = self.text.len()
        if self.pos + 3 <= n and _OPS3.contains(self.text.slice(self.pos, self.pos + 3)) {
            self.push("op", self.text.slice(self.pos, self.pos + 3))
            self.pos += 3
            return
        }
        if self.pos + 2 <= n and _OPS2.contains(self.text.slice(self.pos, self.pos + 2)) {
            self.push("op", self.text.slice(self.pos, self.pos + 2))
            self.pos += 2
            return
        }
        let c = self.text[self.pos]
        if not _OPS1.contains(c) { throw self.fail(f"unexpected character '{c}'") }
        if c == "(" or c == "[" or c == "{" { self.depth += 1 }
        if (c == ")" or c == "]" or c == "}") and self.depth > 0 { self.depth -= 1 }
        self.push("op", c)
        self.pos += 1
    }
}

class _PyParser {
    pub let toks: list[_PyTok]
    pub let path: str
    pub var pos: int

    pub fn init(self, toks: list[_PyTok], path: str) {
        self.toks = toks
        self.path = path
        self.pos = 0
    }

    pub fn tok(self) -> _PyTok { return self.toks[self.pos] }

    pub fn fail(self, why: str) -> LaunchError {
        return LaunchError([f"{self.path}:{self.tok().line}: invalid Python launch file: {why}"])
    }

    pub fn at_op(self, op: str) -> bool {
        let t = self.tok()
        return t.kind == "op" and t.value == op
    }

    pub fn at_name(self, name: str) -> bool {
        let t = self.tok()
        return t.kind == "name" and t.value == name
    }

    pub fn at_kind(self, kind: str) -> bool { return self.tok().kind == kind }

    pub fn eat_op(self, op: str) -> void {
        if not self.at_op(op) { throw self.fail(f"expected '{op}' but found {self.shown()}") }
        self.pos += 1
    }

    pub fn shown(self) -> str {
        let t = self.tok()
        if t.kind == "nl" { return "the end of the line" }
        if t.kind == "end" { return "the end of the file" }
        if t.kind == "indent" or t.kind == "dedent" { return "a change of indentation" }
        if t.kind == "str" or t.kind == "fstr" { return "a string" }
        return f"'{t.value}'"
    }

    pub fn advance(self) -> _PyTok {
        let t = self.tok()
        if t.kind != "end" { self.pos += 1 }
        return t
    }

    pub fn name(self) -> str {
        let t = self.tok()
        if t.kind != "name" { throw self.fail(f"expected a name but found {self.shown()}") }
        self.pos += 1
        return t.value
    }

    pub fn parse_module(self) -> list[any] {
        var out: list[any] = []
        while not self.at_kind("end") {
            if self.at_kind("nl") {
                self.pos += 1
                continue
            }
            self.statement(out)
        }
        return out
    }

    pub fn statement(self, out: list[any]) -> void {
        let t = self.tok()
        if t.kind == "indent" { throw self.fail("unexpected indentation") }
        if t.kind == "name" {
            let w: str = t.value
            if w == "def" {
                out.push(self.def_stmt())
                return
            }
            if w == "if" {
                out.push(self.if_stmt())
                return
            }
            if w == "for" {
                out.push(self.for_stmt())
                return
            }
            if w == "class" {
                let name: str = self.toks[self.pos + 1].value
                self.skip_compound()
                out.push(["opaque", t.line, name, "a class definition"])
                return
            }
            if w == "while" or w == "with" or w == "try" or w == "async" {
                self.skip_compound()
                while self.at_name("except") or self.at_name("finally") or self.at_name("else") {
                    self.skip_compound()
                }
                var what = if w == "async" { "async code" } else { f"a `{w}` block" }
                if w == "with" { what = "a `with` block (such as open() reading a file)" }
                out.push(["unsupported", t.line, what])
                return
            }
            if w == "elif" or w == "else" or w == "except" or w == "finally" {
                throw self.fail(f"'{w}' without a matching statement")
            }
        }
        if t.kind == "op" and t.value == "@" {
            while self.at_op("@") {
                while not self.at_kind("nl") and not self.at_kind("end") { self.pos += 1 }
                if self.at_kind("nl") { self.pos += 1 }
            }
            var inner: list[any] = []
            self.statement(inner)
            let first = inner[0]
            if first[0] == "def" or first[0] == "opaque" {
                out.push(["opaque", t.line, first[2], "a decorated definition"])
            } else {
                out.push(["unsupported", t.line, "a decorator"])
            }
            return
        }
        self.simple_line(out)
    }

    pub fn skip_compound(self) -> void {
        var depth = 0
        loop {
            let t = self.tok()
            if t.kind == "end" { throw self.fail("unexpected end of file") }
            if t.kind == "op" {
                if t.value == "(" or t.value == "[" or t.value == "{" { depth += 1 }
                if t.value == ")" or t.value == "]" or t.value == "}" { depth -= 1 }
                if depth == 0 and t.value == ":" {
                    self.pos += 1
                    break
                }
            }
            self.pos += 1
        }
        if self.at_kind("nl") {
            self.pos += 1
            if not self.at_kind("indent") { throw self.fail("expected an indented block") }
            self.pos += 1
            var level = 1
            while level > 0 and not self.at_kind("end") {
                if self.at_kind("indent") { level += 1 }
                if self.at_kind("dedent") { level -= 1 }
                self.pos += 1
            }
        } else {
            while not self.at_kind("nl") and not self.at_kind("end") { self.pos += 1 }
            if self.at_kind("nl") { self.pos += 1 }
        }
    }

    pub fn block(self) -> list[any] {
        self.eat_op(":")
        var out: list[any] = []
        if self.at_kind("nl") {
            self.pos += 1
            if not self.at_kind("indent") { throw self.fail("expected an indented block") }
            self.pos += 1
            while not self.at_kind("dedent") and not self.at_kind("end") {
                if self.at_kind("nl") {
                    self.pos += 1
                    continue
                }
                self.statement(out)
            }
            if self.at_kind("dedent") { self.pos += 1 }
        } else {
            self.simple_line(out)
        }
        return out
    }

    pub fn simple_line(self, out: list[any]) -> void {
        loop {
            out.push(self.simple())
            if not self.at_op(";") { break }
            self.pos += 1
            if self.at_kind("nl") or self.at_kind("end") { break }
        }
        if self.at_kind("nl") {
            self.pos += 1
        } elif not self.at_kind("end") {
            throw self.fail(f"unexpected {self.shown()}")
        }
    }

    pub fn simple(self) -> any {
        let t = self.tok()
        let line = t.line
        if t.kind == "name" {
            let w: str = t.value
            if w == "pass" {
                self.pos += 1
                return ["pass", line]
            }
            if w == "return" {
                self.pos += 1
                if self.at_kind("nl") or self.at_kind("end") or self.at_op(";") {
                    return ["return", line, null]
                }
                return ["return", line, self.exprlist()]
            }
            if w == "import" { return self.import_stmt() }
            if w == "from" { return self.from_stmt() }
            if _SIMPLE_UNSUPPORTED.contains(w) {
                while not self.at_kind("nl") and not self.at_kind("end") and not self.at_op(";") {
                    self.pos += 1
                }
                return ["unsupported", line, f"a `{w}` statement"]
            }
        }
        let first = self.exprlist()
        if self.at_op("=") {
            var targets: list[any] = [first]
            while self.at_op("=") {
                self.pos += 1
                targets.push(self.exprlist())
            }
            let value = targets.pop()
            return ["assign", line, targets, value]
        }
        if self.at_op(":") {
            self.pos += 1
            self.test()
            if self.at_op("=") {
                self.pos += 1
                return ["assign", line, [first], self.exprlist()]
            }
            return ["pass", line]
        }
        if self.tok().kind == "op" and _AUG.contains(self.tok().value) {
            let op: str = self.tok().value
            self.pos += 1
            return ["augassign", line, op.slice(0, op.len() - 1), first, self.exprlist()]
        }
        return ["expr", line, first]
    }

    pub fn ends_expr(self) -> bool {
        let t = self.tok()
        if t.kind == "nl" or t.kind == "end" or t.kind == "dedent" { return true }
        if t.kind != "op" { return false }
        return ["=", ")", "]", "}", ";", ":"].contains(t.value) or _AUG.contains(t.value)
    }

    pub fn exprlist(self) -> any {
        let line = self.tok().line
        let first = self.test_or_star()
        if not self.at_op(",") { return first }
        var items: list[any] = [first]
        while self.at_op(",") {
            self.pos += 1
            if self.ends_expr() { break }
            items.push(self.test_or_star())
        }
        return ["tuple", line, items]
    }

    pub fn test_or_star(self) -> any {
        if self.at_op("*") {
            let line = self.tok().line
            self.pos += 1
            return ["star", line, self.bit_or()]
        }
        return self.test()
    }

    pub fn dotted(self) -> str {
        var out = self.name()
        while self.at_op(".") {
            self.pos += 1
            out = out + "." + self.name()
        }
        return out
    }

    pub fn import_stmt(self) -> any {
        let line = self.tok().line
        self.pos += 1
        var names: list[any] = []
        loop {
            let mod_name = self.dotted()
            var alias: any = null
            if self.at_name("as") {
                self.pos += 1
                alias = self.name()
            }
            names.push([mod_name, alias])
            if not self.at_op(",") { break }
            self.pos += 1
        }
        return ["import", line, names]
    }

    pub fn from_stmt(self) -> any {
        let line = self.tok().line
        self.pos += 1
        var mod_name = ""
        while self.at_op(".") or self.at_op("...") {
            mod_name = mod_name + self.tok().value
            self.pos += 1
        }
        if not self.at_name("import") { mod_name = mod_name + self.dotted() }
        if not self.at_name("import") { throw self.fail("expected 'import'") }
        self.pos += 1
        if self.at_op("*") {
            self.pos += 1
            return ["unsupported", line, f"`from {mod_name} import *`"]
        }
        let paren = self.at_op("(")
        if paren { self.pos += 1 }
        var names: list[any] = []
        loop {
            if paren and self.at_op(")") { break }
            let name = self.name()
            var alias = name
            if self.at_name("as") {
                self.pos += 1
                alias = self.name()
            }
            names.push([name, alias])
            if not self.at_op(",") { break }
            self.pos += 1
        }
        if paren { self.eat_op(")") }
        return ["from", line, mod_name, names]
    }

    pub fn def_stmt(self) -> any {
        let line = self.tok().line
        self.pos += 1
        let name = self.name()
        self.eat_op("(")
        var params: list[any] = []
        while not self.at_op(")") {
            var star = ""
            if self.at_op("*") {
                star = "*"
                self.pos += 1
                if self.at_op(",") {
                    self.pos += 1
                    continue
                }
            } elif self.at_op("**") {
                star = "**"
                self.pos += 1
            } elif self.at_op("/") {
                self.pos += 1
                if self.at_op(",") { self.pos += 1 }
                continue
            }
            let pname = self.name()
            if self.at_op(":") {
                self.pos += 1
                self.test()
            }
            var default: any = null
            if self.at_op("=") {
                self.pos += 1
                default = self.test()
            }
            params.push([pname, default, star])
            if not self.at_op(",") { break }
            self.pos += 1
        }
        self.eat_op(")")
        if self.at_op("->") {
            self.pos += 1
            self.test()
        }
        let body = self.block()
        return ["def", line, name, params, body]
    }

    pub fn if_stmt(self) -> any {
        let line = self.tok().line
        self.pos += 1
        let cond = self.test()
        var branches: list[any] = [[cond, self.block()]]
        var other: any = null
        while self.at_name("elif") {
            self.pos += 1
            let c = self.test()
            branches.push([c, self.block()])
        }
        if self.at_name("else") {
            self.pos += 1
            other = self.block()
        }
        return ["if", line, branches, other]
    }

    pub fn for_stmt(self) -> any {
        let line = self.tok().line
        self.pos += 1
        let target = self.target_list()
        if not self.at_name("in") { throw self.fail("expected 'in'") }
        self.pos += 1
        let iter = self.exprlist()
        let body = self.block()
        var other: any = null
        if self.at_name("else") {
            self.pos += 1
            other = self.block()
        }
        return ["for", line, target, iter, body, other]
    }

    pub fn target_list(self) -> any {
        let line = self.tok().line
        let first = self.bit_or()
        if not self.at_op(",") { return first }
        var items: list[any] = [first]
        while self.at_op(",") {
            self.pos += 1
            if self.at_name("in") { break }
            items.push(self.bit_or())
        }
        return ["tuple", line, items]
    }

    pub fn test(self) -> any {
        let t = self.tok()
        if self.at_name("lambda") {
            self.pos += 1
            var depth = 0
            while not (depth == 0 and self.at_op(":")) {
                if self.at_kind("end") or self.at_kind("nl") {
                    throw self.fail("unterminated lambda")
                }
                if self.at_op("(") or self.at_op("[") or self.at_op("{") { depth += 1 }
                if self.at_op(")") or self.at_op("]") or self.at_op("}") { depth -= 1 }
                self.pos += 1
            }
            self.pos += 1
            self.test()
            return ["lambda", t.line]
        }
        let value = self.or_test()
        if self.at_name("if") {
            self.pos += 1
            let cond = self.or_test()
            if not self.at_name("else") {
                throw self.fail("expected 'else' in a conditional expression")
            }
            self.pos += 1
            let other = self.test()
            return ["cond", t.line, cond, value, other]
        }
        if self.at_op(":=") {
            self.pos += 1
            self.test()
            return ["walrus", t.line]
        }
        return value
    }

    pub fn or_test(self) -> any {
        var left = self.and_test()
        while self.at_name("or") {
            let line = self.tok().line
            self.pos += 1
            left = ["or", line, left, self.and_test()]
        }
        return left
    }

    pub fn and_test(self) -> any {
        var left = self.not_test()
        while self.at_name("and") {
            let line = self.tok().line
            self.pos += 1
            left = ["and", line, left, self.not_test()]
        }
        return left
    }

    pub fn not_test(self) -> any {
        if self.at_name("not") {
            let line = self.tok().line
            self.pos += 1
            return ["not", line, self.not_test()]
        }
        return self.comparison()
    }

    pub fn comparison(self) -> any {
        let line = self.tok().line
        let first = self.bit_or()
        var rest: list[any] = []
        loop {
            let t = self.tok()
            var op = ""
            if t.kind == "op" and ["<", ">", "<=", ">=", "==", "!="].contains(t.value) {
                op = t.value
                self.pos += 1
            } elif self.at_name("in") {
                op = "in"
                self.pos += 1
            } elif self.at_name("not") and
                self.toks[self.pos + 1].kind == "name" and
                self.toks[self.pos + 1].value == "in" {
                op = "not in"
                self.pos += 2
            } elif self.at_name("is") {
                self.pos += 1
                op = "is"
                if self.at_name("not") {
                    self.pos += 1
                    op = "is not"
                }
            } else {
                break
            }
            rest.push([op, self.bit_or()])
        }
        if rest.len() == 0 { return first }
        return ["cmp", line, first, rest]
    }

    pub fn binary_level(self, ops: list[str], level: int) -> any {
        var left = self.binary_next(level)
        while self.tok().kind == "op" and ops.contains(self.tok().value) {
            let line = self.tok().line
            let op: str = self.tok().value
            self.pos += 1
            left = ["bin", line, op, left, self.binary_next(level)]
        }
        return left
    }

    pub fn binary_next(self, level: int) -> any {
        if level == 0 { return self.binary_level(["^"], 1) }
        if level == 1 { return self.binary_level(["&"], 2) }
        if level == 2 { return self.binary_level(["<<", ">>"], 3) }
        if level == 3 { return self.binary_level(["+", "-"], 4) }
        if level == 4 { return self.binary_level(["*", "/", "//", "%", "@"], 5) }
        return self.factor()
    }

    pub fn bit_or(self) -> any { return self.binary_level(["|"], 0) }

    pub fn factor(self) -> any {
        if self.at_op("-") or self.at_op("+") or self.at_op("~") {
            let line = self.tok().line
            let op: str = self.tok().value
            self.pos += 1
            return ["un", line, op, self.factor()]
        }
        let base = self.primary()
        if self.at_op("**") {
            let line = self.tok().line
            self.pos += 1
            return ["bin", line, "**", base, self.factor()]
        }
        return base
    }

    pub fn primary(self) -> any {
        var node = self.atom()
        loop {
            if self.at_op("(") {
                self.pos += 1
                node = self.call_args(node)
            } elif self.at_op("[") {
                self.pos += 1
                let idx = self.subscript()
                self.eat_op("]")
                node = ["index", node[1], node, idx]
            } elif self.at_op(".") {
                self.pos += 1
                node = ["attr", node[1], node, self.name()]
            } else {
                break
            }
        }
        return node
    }

    pub fn call_args(self, callee: any) -> any {
        var args: list[any] = []
        var kwargs: list[any] = []
        while not self.at_op(")") {
            if self.at_op("*") {
                let line = self.tok().line
                self.pos += 1
                args.push(["star", line, self.test()])
            } elif self.at_op("**") {
                self.pos += 1
                kwargs.push(["**", self.test()])
            } elif self.at_kind("name") and
                self.toks[self.pos + 1].kind == "op" and
                self.toks[self.pos + 1].value == "=" {
                let key = self.name()
                self.pos += 1
                kwargs.push([key, self.test()])
            } else {
                let a = self.test()
                if self.at_name("for") {
                    args.push(["comp", a[1], "gen", a, self.comp_clauses()])
                } else {
                    args.push(a)
                }
            }
            if not self.at_op(",") { break }
            self.pos += 1
        }
        self.eat_op(")")
        return ["call", callee[1], callee, args, kwargs]
    }

    pub fn subscript(self) -> any {
        let line = self.tok().line
        var low: any = null
        if not self.at_op(":") { low = self.test() }
        if self.at_op(":") {
            self.pos += 1
            var high: any = null
            if not self.at_op("]") and not self.at_op(":") { high = self.test() }
            if self.at_op(":") { throw self.fail("slice steps are not supported") }
            return ["range", line, low, high]
        }
        if self.at_op(",") {
            var items: list[any] = [low]
            while self.at_op(",") {
                self.pos += 1
                if self.at_op("]") { break }
                items.push(self.test())
            }
            return ["tuple", line, items]
        }
        return low
    }

    pub fn comp_clauses(self) -> list[any] {
        var out: list[any] = []
        while self.at_name("for") or self.at_name("if") {
            if self.at_name("for") {
                self.pos += 1
                let target = self.target_list()
                if not self.at_name("in") { throw self.fail("expected 'in'") }
                self.pos += 1
                out.push(["for", target, self.or_test()])
            } else {
                self.pos += 1
                out.push(["if", self.or_test()])
            }
        }
        return out
    }

    pub fn sub_expr(self, text: str, line: int) -> any {
        let toks = _PyLexer(text.strip(), self.path, line).run()
        let p = _PyParser(toks, self.path)
        let node = p.test()
        while p.at_kind("nl") { p.pos += 1 }
        if not p.at_kind("end") { throw p.fail("invalid expression in f-string") }
        return node
    }

    pub fn atom(self) -> any {
        let t = self.tok()
        let line = t.line
        if t.kind == "num" {
            self.pos += 1
            return ["const", line, t.value]
        }
        if t.kind == "str" or t.kind == "fstr" {
            var parts: list[any] = []
            var has_f = false
            while self.at_kind("str") or self.at_kind("fstr") {
                let s = self.advance()
                if s.kind == "str" {
                    parts.push(s.value)
                } else {
                    has_f = true
                    for p in s.value {
                        if p is str {
                            parts.push(p)
                        } else {
                            parts.push([self.sub_expr(p[0], s.line), p[1], p[2]])
                        }
                    }
                }
            }
            if not has_f {
                let joined: list[str] = parts.map(|p| str(p))
                return ["const", line, "".join(joined)]
            }
            return ["fstr", line, parts]
        }
        if t.kind == "name" {
            self.pos += 1
            let w: str = t.value
            if w == "True" { return ["const", line, true] }
            if w == "False" { return ["const", line, false] }
            if w == "None" { return ["const", line, null] }
            if w == "yield" or w == "await" {
                if not self.ends_expr() { self.test() }
                return ["unsupported", line, f"`{w}`"]
            }
            return ["name", line, w]
        }
        if t.kind == "op" {
            if t.value == "..." {
                self.pos += 1
                return ["const", line, null]
            }
            if t.value == "(" {
                self.pos += 1
                if self.at_op(")") {
                    self.pos += 1
                    return ["tuple", line, []]
                }
                let first = self.test_or_star()
                if self.at_name("for") {
                    let comp = ["comp", line, "gen", first, self.comp_clauses()]
                    self.eat_op(")")
                    return comp
                }
                if self.at_op(",") {
                    var items: list[any] = [first]
                    while self.at_op(",") {
                        self.pos += 1
                        if self.at_op(")") { break }
                        items.push(self.test_or_star())
                    }
                    self.eat_op(")")
                    return ["tuple", line, items]
                }
                self.eat_op(")")
                return first
            }
            if t.value == "[" {
                self.pos += 1
                var items: list[any] = []
                if not self.at_op("]") {
                    let first = self.test_or_star()
                    if self.at_name("for") {
                        let comp = ["comp", line, "list", first, self.comp_clauses()]
                        self.eat_op("]")
                        return comp
                    }
                    items.push(first)
                    while self.at_op(",") {
                        self.pos += 1
                        if self.at_op("]") { break }
                        items.push(self.test_or_star())
                    }
                }
                self.eat_op("]")
                return ["list", line, items]
            }
            if t.value == "{" {
                self.pos += 1
                return self.braces(line)
            }
        }
        throw self.fail(f"unexpected {self.shown()}")
    }

    pub fn braces(self, line: int) -> any {
        if self.at_op("}") {
            self.pos += 1
            return ["dict", line, []]
        }
        var entries: list[any] = []
        if self.at_op("**") {
            self.pos += 1
            entries.push([null, self.bit_or()])
        } else {
            let first = self.test_or_star()
            if not self.at_op(":") {
                if self.at_name("for") {
                    let comp = ["comp", line, "set", first, self.comp_clauses()]
                    self.eat_op("}")
                    return comp
                }
                var items: list[any] = [first]
                while self.at_op(",") {
                    self.pos += 1
                    if self.at_op("}") { break }
                    items.push(self.test_or_star())
                }
                self.eat_op("}")
                return ["list", line, items]
            }
            self.pos += 1
            let value = self.test()
            if self.at_name("for") {
                let comp = ["comp", line, "dict", [first, value], self.comp_clauses()]
                self.eat_op("}")
                return comp
            }
            entries.push([first, value])
        }
        while self.at_op(",") {
            self.pos += 1
            if self.at_op("}") { break }
            if self.at_op("**") {
                self.pos += 1
                entries.push([null, self.bit_or()])
            } else {
                let k = self.test()
                self.eat_op(":")
                entries.push([k, self.test()])
            }
        }
        self.eat_op("}")
        return ["dict", line, entries]
    }
}

class _PyRef {
    pub let qual: str

    pub fn init(self, qual: str) { self.qual = qual }
}

class _PyScope {
    pub var vars: dict[str, any]
    pub let parent: _PyScope?

    pub fn init(self, parent: _PyScope?) {
        self.vars = {}
        self.parent = parent
    }
}

class _PyFunc {
    pub let name: str
    pub let params: list[any]
    pub let defaults: list[any]
    pub let has_default: list[bool]
    pub let body: list[any]
    pub let scope: _PyScope
    pub let line: int

    pub fn init(
        self,
        name: str,
        params: list[any],
        defaults: list[any],
        has_default: list[bool],
        body: list[any],
        scope: _PyScope,
        line: int
    ) {
        self.name = name
        self.params = params
        self.defaults = defaults
        self.has_default = has_default
        self.body = body
        self.scope = scope
        self.line = line
    }
}

class _PyBound {
    pub let target: any
    pub let name: str

    pub fn init(self, target: any, name: str) {
        self.target = target
        self.name = name
    }
}

class _PyLD {
    pub var entities: list[any]

    pub fn init(self, entities: list[any]) { self.entities = entities }
}

class _PySource {
    pub let path: Sub

    pub fn init(self, path: Sub) { self.path = path }
}

class _PyHandler {
    pub let event: str
    pub let target: any
    pub let children: list[Action]
    pub var extra: dict[str, any]

    pub fn init(self, event: str, target: any, children: list[Action]) {
        self.event = event
        self.target = target
        self.children = children
        self.extra = {}
    }
}

class _PyEvent {
    pub let kind: str
    pub let target: any
    pub let transition: str
    pub let reason: any

    pub fn init(self, kind: str, target: any, transition: str, reason: any) {
        self.kind = kind
        self.target = target
        self.transition = transition
        self.reason = reason
    }
}

class _PyMatcher {
    pub let target: any

    pub fn init(self, target: any) { self.target = target }
}

class _PyEager {
    pub let sub: Sub

    pub fn init(self, sub: Sub) { self.sub = sub }
}

class _PyOpaque {
    pub let what: str
    pub let line: int

    pub fn init(self, what: str, line: int) {
        self.what = what
        self.line = line
    }
}

class _PyReturn {
    pub let value: any

    pub fn init(self, value: any) { self.value = value }
}

fn _cat(a: Sub, b: Sub) -> Sub {
    var parts: list[any] = []
    for p in a.parts { parts.push(p) }
    for p in b.parts {
        if p is str {
            if p == "" { continue }
            if parts.len() > 0 and parts[parts.len() - 1] is str {
                parts[parts.len() - 1] = parts[parts.len() - 1] + p
                continue
            }
        }
        parts.push(p)
    }
    return Sub(parts)
}

fn _is_lazy(v: any) -> bool { return v is Sub or v is _PyEager }

fn _is_num(v: any) -> bool { return v is int or v is float }

fn _py_repr(v: any) -> str {
    if v is null { return "None" }
    if v is bool { return if v { "True" } else { "False" } }
    if v is str { return "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'" }
    if v is list {
        let parts: list[str] = v.map(|x| _py_repr(x))
        return "[" + ", ".join(parts) + "]"
    }
    if v is dict {
        var parts: list[str] = []
        for k in v.keys() { parts.push(_py_repr(k) + ": " + _py_repr(v[k])) }
        return "{" + ", ".join(parts) + "}"
    }
    return str(v)
}

fn _py_str(v: any) -> str {
    if v is str { return v }
    return _py_repr(v)
}

fn _os_join(parts: list[str]) -> str {
    var out = ""
    for p in parts {
        if p.starts_with("/") {
            out = p
        } elif out == "" or out.ends_with("/") {
            out = out + p
        } else {
            out = out + "/" + p
        }
    }
    return out
}

fn _single_call(v: Sub, name: str) -> bool {
    return v.parts.len() == 1 and v.parts[0] is SubCall and v.parts[0].name == name
}

class _PyEval {
    pub let path: str
    pub let globals: _PyScope
    pub var names: list[any]
    pub var used_ids: list[str]
    pub var auto_id: int
    pub var depth: int

    pub fn init(self, path: str) {
        self.path = path
        self.globals = _PyScope(null)
        self.names = []
        self.used_ids = []
        self.auto_id = 0
        self.depth = 0
    }

    pub fn fail(self, line: int, why: str) -> LaunchError {
        return LaunchError([f"{self.path}:{line}: {why}"])
    }

    pub fn dynamic(self, line: int, what: str, fix: str = "") -> LaunchError {
        let how = if fix == "" { _FIX } else { fix }
        return self.fail(line, f"{what} cannot be translated: {_STATIC}; {how}")
    }

    pub fn origin(self, line: int) -> str { return f"{self.path}:{line}" }

    pub fn describe(self, v: any) -> str {
        if v is null or v is bool or v is int or v is float or v is str { return _py_repr(v) }
        if v is list { return "a list" }
        if v is dict { return "a dict" }
        if v is Sub { return f"the substitution '{v.source()}'" }
        if v is _PyEager { return f"the value '{v.sub.source()}'" }
        if v is Action { return f"a {v.kind} action" }
        if v is _PyRef { return f"`{v.qual}`" }
        if v is _PyFunc { return f"function {v.name}()" }
        if v is _PyBound { return f"method .{v.name}()" }
        if v is _PyLD { return "a LaunchDescription" }
        if v is _PySource { return "a launch description source" }
        if v is _PyHandler { return "an event handler" }
        if v is _PyEvent { return "an event" }
        if v is _PyMatcher { return "an action matcher" }
        if v is Cond { return "a condition" }
        if v is ParamValue { return "a ParameterValue" }
        if v is _PyOpaque { return v.what }
        return "a value"
    }

    pub fn run(self, tree: list[any]) -> Description {
        self.exec_block(tree, self.globals)
        let gen = self.globals.vars.get("generate_launch_description")
        if not gen is _PyFunc {
            throw LaunchError(
                [
                    f"{self.path}:1: a Python launch file must define generate_launch_description()",
                ]
            )
        }
        let result = self.call_func(gen, [], {}, gen.line)
        if not result is _PyLD {
            throw self.fail(
                gen.line,
                f"generate_launch_description() returned {self.describe(result)}, not a LaunchDescription"
            )
        }
        return Description(self.actions_of(result.entities, gen.line), self.path)
    }

    pub fn exec_block(self, stmts: list[any], scope: _PyScope) -> any {
        for s in stmts {
            let kind: str = s[0]
            let line: int = s[1]
            if kind == "expr" {
                self.eval(s[2], scope)
            } elif kind == "assign" {
                let v = self.eval(s[3], scope)
                for t in s[2] { self.assign(t, v, scope) }
            } elif kind == "augassign" {
                let cur = self.eval(s[3], scope)
                self.assign(s[3], self.binary(s[2], cur, self.eval(s[4], scope), line), scope)
            } elif kind == "return" {
                return _PyReturn(if s[2] == null { null } else { self.eval(s[2], scope) })
            } elif kind == "import" {
                for pair in s[2] {
                    let mod_name: str = pair[0]
                    if pair[1] != null {
                        scope.vars[pair[1]] = _PyRef(mod_name)
                    } else {
                        let root = mod_name.split(".")[0]
                        scope.vars[root] = _PyRef(root)
                    }
                }
            } elif kind == "from" {
                let mod_name: str = s[2]
                for pair in s[3] {
                    if mod_name.starts_with(".") {
                        scope.vars[pair[1]] = _PyOpaque(f"a relative import from {mod_name}", line)
                    } else {
                        scope.vars[pair[1]] = _PyRef(mod_name + "." + pair[0])
                    }
                }
            } elif kind == "def" {
                var defaults: list[any] = []
                var has_default: list[bool] = []
                for p in s[3] {
                    has_default.push(p[1] != null)
                    defaults.push(if p[1] == null { null } else { self.eval(p[1], scope) })
                }
                scope.vars[s[2]] = _PyFunc(s[2], s[3], defaults, has_default, s[4], scope, line)
            } elif kind == "opaque" {
                scope.vars[s[2]] = _PyOpaque(s[3], line)
            } elif kind == "if" {
                var done = false
                for br in s[2] {
                    if self.truth(self.eval(br[0], scope), line, "an `if` statement") {
                        let r = self.exec_block(br[1], scope)
                        if r != null { return r }
                        done = true
                        break
                    }
                }
                if not done and s[3] != null {
                    let r = self.exec_block(s[3], scope)
                    if r != null { return r }
                }
            } elif kind == "for" {
                for item in self.iterate(self.eval(s[3], scope), line, "a `for` loop") {
                    self.assign(s[2], item, scope)
                    let r = self.exec_block(s[4], scope)
                    if r != null { return r }
                }
                if s[5] != null {
                    let r = self.exec_block(s[5], scope)
                    if r != null { return r }
                }
            } elif kind == "unsupported" {
                throw self.dynamic(line, s[2])
            }
        }
        return null
    }

    pub fn remember(self, a: Action, name: str) -> void {
        for pair in self.names {
            if pair[0] == a { return }
        }
        self.names.push([a, name])
    }

    pub fn assign(self, target: any, v: any, scope: _PyScope) -> void {
        let kind: str = target[0]
        let line: int = target[1]
        if kind == "name" {
            scope.vars[target[2]] = v
            if v is Action { self.remember(v, target[2]) }
        } elif kind == "tuple" or kind == "list" {
            let items = self.iterate(v, line, "unpacking")
            if items.len() != target[2].len() {
                throw self.fail(
                    line,
                    f"cannot unpack {items.len()} values into {target[2].len()} names"
                )
            }
            for i in 0..items.len() { self.assign(target[2][i], items[i], scope) }
        } elif kind == "index" {
            let obj = self.eval(target[2], scope)
            let key = self.eval(target[3], scope)
            if obj is dict {
                obj[key] = v
            } elif obj is list and key is int {
                obj[if key < 0 {
                    key + obj.len()
                } else {
                    key
                }] = v
            } else {
                throw self.fail(line, f"cannot assign an item of {self.describe(obj)}")
            }
        } else {
            throw self.dynamic(line, "assigning to an attribute or expression")
        }
    }

    pub fn lookup(self, name: str, scope: _PyScope, line: int) -> any {
        var s: _PyScope? = scope
        while s != null {
            if s.vars.has(name) { return s.vars[name] }
            s = s.parent
        }
        if _BUILTINS.contains(name) { return _PyRef("builtins." + name) }
        if name == "__file__" { return _PyEager(Sub.call("filename", [])) }
        if name == "__name__" { return "__launch__" }
        if name == "context" {
            throw self.dynamic(
                line,
                "the launch context (context.perform_substitution)",
                "it only exists while launching; " + _FIX
            )
        }
        throw self.fail(line, f"name '{name}' is not defined")
    }

    pub fn eval(self, node: any, scope: _PyScope) -> any {
        let kind: str = node[0]
        let line: int = node[1]
        if kind == "const" { return node[2] }
        if kind == "name" { return self.lookup(node[2], scope, line) }
        if kind == "fstr" { return self.fstring(node[2], scope, line) }
        if kind == "list" or kind == "tuple" {
            var out: list[any] = []
            for item in node[2] {
                if item[0] == "star" {
                    for x in self.iterate(self.eval(item[2], scope), line, "unpacking") {
                        out.push(x)
                    }
                } else {
                    out.push(self.eval(item, scope))
                }
            }
            return out
        }
        if kind == "dict" {
            var out: dict[any, any] = {}
            for e in node[2] {
                if e[0] == null {
                    let other = self.eval(e[1], scope)
                    if not other is dict {
                        throw self.fail(line, f"cannot unpack {self.describe(other)} with **")
                    }
                    for k in other.keys() { out[k] = other[k] }
                } else {
                    out[self.key(self.eval(e[0], scope), line)] = self.eval(e[1], scope)
                }
            }
            return out
        }
        if kind == "attr" { return self.attr(self.eval(node[2], scope), node[3], line) }
        if kind == "index" {
            let obj = self.eval(node[2], scope)
            let idx = node[3]
            if idx[0] == "range" {
                let lo = if idx[2] == null { null } else { self.eval(idx[2], scope) }
                let hi = if idx[3] == null { null } else { self.eval(idx[3], scope) }
                return self.slice(obj, lo, hi, line)
            }
            return self.index(obj, self.eval(idx, scope), line)
        }
        if kind == "call" { return self.call(node, scope) }
        if kind == "bin" {
            return self.binary(node[2], self.eval(node[3], scope), self.eval(node[4], scope), line)
        }
        if kind == "un" {
            let v = self.eval(node[3], scope)
            if not _is_num(v) or node[2] == "~" {
                throw self.fail(line, f"unary {node[2]} is not supported on {self.describe(v)}")
            }
            return if node[2] == "-" { -v } else { v }
        }
        if kind == "not" { return not self.truth(self.eval(node[2], scope), line, "`not`") }
        if kind == "and" {
            let left = self.eval(node[2], scope)
            if not self.truth(left, line, "`and`") { return left }
            return self.eval(node[3], scope)
        }
        if kind == "or" {
            let left = self.eval(node[2], scope)
            if self.truth(left, line, "`or`") { return left }
            return self.eval(node[3], scope)
        }
        if kind == "cond" {
            if self.truth(self.eval(node[2], scope), line, "a conditional expression") {
                return self.eval(node[3], scope)
            }
            return self.eval(node[4], scope)
        }
        if kind == "cmp" {
            var left = self.eval(node[2], scope)
            for step in node[3] {
                let right = self.eval(step[1], scope)
                if not self.compare(step[0], left, right, line) { return false }
                left = right
            }
            return true
        }
        if kind == "comp" { return self.comprehension(node, scope) }
        if kind == "lambda" {
            throw self.dynamic(line, "a lambda", "a lambda runs Python at launch time; " + _FIX)
        }
        if kind == "walrus" { throw self.dynamic(line, "an assignment expression (:=)") }
        if kind == "star" { throw self.fail(line, "a starred expression is not allowed here") }
        if kind == "unsupported" { throw self.dynamic(line, node[2]) }
        throw self.fail(line, f"cannot evaluate {kind}")
    }

    pub fn key(self, k: any, line: int) -> any {
        if k is str or k is int or k is float or k is bool or k is null { return k }
        if k is _PyEager or k is Sub {
            throw self.dynamic(line, f"a dict key from {self.describe(k)}")
        }
        throw self.fail(line, f"{self.describe(k)} cannot be a dict key")
    }

    pub fn fstring(self, parts: list[any], scope: _PyScope, line: int) -> any {
        var pieces: list[any] = []
        for p in parts {
            if p is str {
                pieces.push(p)
            } else {
                pieces.push(self.fmt_value(self.eval(p[0], scope), p[1], p[2], line, "an f-string"))
            }
        }
        return self.join_pieces(pieces)
    }

    pub fn join_pieces(self, pieces: list[any]) -> any {
        var eager = false
        for p in pieces {
            if p is Sub { eager = true }
        }
        if not eager {
            let texts: list[str] = pieces.map(|p| str(p))
            return "".join(texts)
        }
        var out = Sub([])
        for p in pieces { out = _cat(out, if p is Sub { p } else { Sub.text(p) }) }
        return _PyEager(out)
    }

    pub fn fmt_value(self, v: any, conv: str, spec: str, line: int, what: str) -> any {
        if v is _PyEager {
            if conv != "" or spec != "" {
                throw self.dynamic(line, f"{what} formatting {self.describe(v)} with a format spec")
            }
            return v.sub
        }
        if v is Sub {
            throw self.dynamic(
                line,
                f"{what} that formats {self.describe(v)}",
                "a Python string cannot hold a substitution; build it as a list such as ['prefix_', LaunchConfiguration('x')], which launch concatenates"
            )
        }
        if not (v is null or v is bool or v is int or v is float or v is str or v is list or v is dict) {
            throw self.fail(line, f"{what} cannot format {self.describe(v)}")
        }
        if conv == "r" { return _py_repr(v) }
        if spec != "" { return ("{:" + spec + "}").format(v) }
        return _py_str(v)
    }

    pub fn format(self, fmt: str, args: list[any], kwargs: dict[str, any], line: int) -> any {
        var pieces: list[any] = []
        var lit = ""
        var auto = 0
        var i = 0
        let n = fmt.len()
        while i < n {
            let c = fmt[i]
            if (c == "{" or c == "}") and i + 1 < n and fmt[i + 1] == c {
                lit = lit + c
                i += 2
                continue
            }
            if c != "{" {
                lit = lit + c
                i += 1
                continue
            }
            var j = i + 1
            while j < n and fmt[j] != "}" { j += 1 }
            if j >= n { throw self.fail(line, "str.format(): unmatched '{'") }
            var field = fmt.slice(i + 1, j)
            var spec = ""
            var conv = ""
            let colon = field.find(":")
            if colon >= 0 {
                spec = field.slice(colon + 1, field.len())
                field = field.slice(0, colon)
            }
            let bang = field.find("!")
            if bang >= 0 {
                conv = field.slice(bang + 1, field.len())
                field = field.slice(0, bang)
            }
            var v: any = null
            if field == "" {
                if auto >= args.len() {
                    throw self.fail(line, "str.format(): not enough arguments")
                }
                v = args[auto]
                auto += 1
            } elif field.to_int() != null {
                let k: int = field.to_int() ?? 0
                if k >= args.len() { throw self.fail(line, f"str.format(): no argument {k}") }
                v = args[k]
            } elif kwargs.has(field) {
                v = kwargs[field]
            } else {
                throw self.fail(line, f"str.format(): no argument named '{field}'")
            }
            pieces.push(lit)
            lit = ""
            pieces.push(self.fmt_value(v, conv, spec, line, "str.format()"))
            i = j + 1
        }
        pieces.push(lit)
        return self.join_pieces(pieces)
    }

    pub fn percent(self, fmt: str, right: any, line: int) -> any {
        let values: list[any] = if right is list { right } else { [right] }
        var pieces: list[any] = []
        var lit = ""
        var k = 0
        var i = 0
        let n = fmt.len()
        while i < n {
            let c = fmt[i]
            if c != "%" {
                lit = lit + c
                i += 1
                continue
            }
            var j = i + 1
            while j < n and "0123456789.-+ #".contains(fmt[j]) { j += 1 }
            if j >= n { throw self.fail(line, "incomplete % format") }
            let code = fmt[j]
            if code == "%" {
                lit = lit + "%"
                i = j + 1
                continue
            }
            if k >= values.len() { throw self.fail(line, "not enough arguments for % format") }
            let v = values[k]
            k += 1
            pieces.push(lit)
            lit = ""
            let flags = fmt.slice(i + 1, j)
            if code == "s" and flags == "" {
                pieces.push(self.fmt_value(v, "", "", line, "a % format"))
            } elif code == "r" and flags == "" {
                pieces.push(self.fmt_value(v, "r", "", line, "a % format"))
            } elif (code == "d" or code == "i") and flags == "" {
                pieces.push(self.fmt_value(v, "", "", line, "a % format"))
            } elif code == "f" or code == "g" or code == "d" or code == "e" {
                pieces.push(self.fmt_value(v, "", flags + code, line, "a % format"))
            } else {
                throw self.fail(line, f"% format code '{code}' is not supported")
            }
            i = j + 1
        }
        pieces.push(lit)
        return self.join_pieces(pieces)
    }

    pub fn attr(self, obj: any, name: str, line: int) -> any {
        if name == "perform" or name == "perform_substitution" {
            throw self.dynamic(
                line,
                f".{name}()",
                "substitutions are resolved by the launch system, not by Python; " + _FIX
            )
        }
        if obj is _PyOpaque { throw self.dynamic(line, f"using {obj.what} (line {obj.line})") }
        if obj is _PyRef {
            let q = obj.qual + "." + name
            if q == "os.pathsep" { return ":" }
            if q == "os.sep" or q == "os.path.sep" { return "/" }
            if q == "os.linesep" { return "\n" }
            if q == "os.curdir" { return "." }
            if obj.qual.starts_with("lifecycle_msgs") and name.starts_with("TRANSITION_") {
                if not _TRANSITIONS.has(name) {
                    throw self.fail(line, f"unsupported lifecycle transition {name}")
                }
                return _TRANSITIONS[name]
            }
            return _PyRef(q)
        }
        return _PyBound(obj, name)
    }

    pub fn index(self, obj: any, k: any, line: int) -> any {
        if obj is _PyRef and obj.qual == "os.environ" {
            return _PyEager(Sub.call("env", [self.sub(k, line)]))
        }
        if obj is dict {
            if not obj.has(k) { throw self.fail(line, f"KeyError: {_py_repr(k)}") }
            return obj[k]
        }
        if (obj is list or obj is str) and k is int {
            let i = if k < 0 { k + obj.len() } else { k }
            if i < 0 or i >= obj.len() { throw self.fail(line, "index out of range") }
            return obj[i]
        }
        if _is_lazy(obj) { throw self.dynamic(line, f"indexing {self.describe(obj)}") }
        throw self.fail(line, f"cannot index {self.describe(obj)}")
    }

    pub fn slice(self, obj: any, lo: any, hi: any, line: int) -> any {
        if not (obj is list or obj is str) {
            throw self.fail(line, f"cannot slice {self.describe(obj)}")
        }
        let n: int = obj.len()
        var a: int = if lo == null { 0 } else { lo }
        var b: int = if hi == null { n } else { hi }
        if a < 0 { a += n }
        if b < 0 { b += n }
        if a < 0 { a = 0 }
        if b > n { b = n }
        if b < a { b = a }
        if obj is str { return obj.slice(a, b) }
        var out: list[any] = []
        for i in a..b { out.push(obj[i]) }
        return out
    }

    pub fn truth(self, v: any, line: int, what: str) -> bool {
        if v is null { return false }
        if v is bool { return v }
        if v is int or v is float { return v != 0 }
        if v is str or v is list or v is dict { return v.len() > 0 }
        if _is_lazy(v) {
            throw self.dynamic(
                line,
                f"{what} on {self.describe(v)}",
                "its value is only known at launch time; put condition=IfCondition(...) or UnlessCondition(...) on the actions instead, or write the launch file as XML or YAML launch or as a ros.App"
            )
        }
        return true
    }

    pub fn iterate(self, v: any, line: int, what: str) -> list[any] {
        if v is list { return v }
        if v is str { return v.chars() }
        if v is dict { return v.keys() }
        if _is_lazy(v) {
            throw self.dynamic(
                line,
                f"{what} over {self.describe(v)}",
                "its value is only known at launch time; " + _FIX
            )
        }
        throw self.fail(line, f"{self.describe(v)} is not iterable")
    }

    pub fn compare(self, op: str, a: any, b: any, line: int) -> bool {
        if op == "is" or op == "is not" {
            let same = if a == null or b == null or a is bool or b is bool {
                a == b
            } else {
                a == b
            }
            return if op == "is" { same } else { not same }
        }
        if _is_lazy(a) or _is_lazy(b) {
            throw self.dynamic(
                line,
                f"comparing {self.describe(if _is_lazy(a) { a } else { b })} with `{op}`",
                "its value is only known at launch time; use EqualsSubstitution, LaunchConfigurationEquals or PythonExpression instead, or write the launch file as XML or YAML launch or as a ros.App"
            )
        }
        if op == "==" { return a == b }
        if op == "!=" { return a != b }
        if op == "in" or op == "not in" {
            var found = false
            if b is str and a is str {
                found = b.contains(a)
            } elif b is list {
                found = b.contains(a)
            } elif b is dict {
                found = b.has(a)
            } else {
                throw self.fail(line, f"`in` is not supported on {self.describe(b)}")
            }
            return if op == "in" { found } else { not found }
        }
        if _is_num(a) and _is_num(b) or a is str and b is str {
            if op == "<" { return a < b }
            if op == ">" { return a > b }
            if op == "<=" { return a <= b }
            return a >= b
        }
        throw self.fail(
            line,
            f"'{op}' is not supported between {self.describe(a)} and {self.describe(b)}"
        )
    }

    pub fn binary(self, op: str, a: any, b: any, line: int) -> any {
        if op == "+" {
            if a is str and b is str { return a + b }
            if _is_num(a) and _is_num(b) { return a + b }
            if a is list and b is list { return a + b }
            let ok_a = a is str or _is_lazy(a)
            let ok_b = b is str or _is_lazy(b)
            if ok_a and ok_b {
                let joined = _cat(self.sub(a, line), self.sub(b, line))
                if a is Sub or b is Sub { return joined }
                return _PyEager(joined)
            }
        } elif op == "%" and a is str {
            return self.percent(a, b, line)
        } elif op == "*" {
            if _is_num(a) and _is_num(b) { return a * b }
            if a is str and b is int { return a * b }
            if a is list and b is int {
                var out: list[any] = []
                for _ in 0..b { out = out + a }
                return out
            }
        } elif _is_num(a) and _is_num(b) {
            if op == "-" { return a - b }
            if op == "/" {
                if b == 0 { throw self.fail(line, "division by zero") }
                return float(a) / float(b)
            }
            if op == "//" {
                if b == 0 { throw self.fail(line, "division by zero") }
                return a // b
            }
            if op == "%" {
                if b == 0 { throw self.fail(line, "division by zero") }
                return a % b
            }
            if op == "**" { return a ** b }
        }
        if _is_lazy(a) or _is_lazy(b) {
            throw self.dynamic(
                line,
                f"the operator {op} on {self.describe(if _is_lazy(a) { a } else { b })}"
            )
        }
        throw self.fail(
            line,
            f"unsupported operand types for {op}: {self.describe(a)} and {self.describe(b)}"
        )
    }

    pub fn comprehension(self, node: any, scope: _PyScope) -> any {
        let local = _PyScope(scope)
        var out: list[any] = []
        self.comp_step(node, 0, local, out)
        if node[2] == "dict" {
            var d: dict[any, any] = {}
            for pair in out { d[self.key(pair[0], node[1])] = pair[1] }
            return d
        }
        return out
    }

    pub fn comp_step(self, node: any, i: int, scope: _PyScope, out: list[any]) -> void {
        let line: int = node[1]
        let clauses: list[any] = node[4]
        if i == clauses.len() {
            if node[2] == "dict" {
                out.push([self.eval(node[3][0], scope), self.eval(node[3][1], scope)])
            } else {
                out.push(self.eval(node[3], scope))
            }
            return
        }
        let c = clauses[i]
        if c[0] == "for" {
            for item in self.iterate(self.eval(c[2], scope), line, "a comprehension") {
                self.assign(c[1], item, scope)
                self.comp_step(node, i + 1, scope, out)
            }
        } elif self.truth(self.eval(c[1], scope), line, "a comprehension `if`") {
            self.comp_step(node, i + 1, scope, out)
        }
    }

    pub fn call(self, node: any, scope: _PyScope) -> any {
        let line: int = node[1]
        let callee = self.eval(node[2], scope)
        var args: list[any] = []
        for a in node[3] {
            if a[0] == "star" {
                for x in self.iterate(self.eval(a[2], scope), line, "unpacking") { args.push(x) }
            } else {
                args.push(self.eval(a, scope))
            }
        }
        var kwargs: dict[str, any] = {}
        for kw in node[4] {
            if kw[0] == "**" {
                let d = self.eval(kw[1], scope)
                if not d is dict {
                    throw self.fail(line, f"cannot unpack {self.describe(d)} with **")
                }
                for k in d.keys() { kwargs[k] = d[k] }
            } else {
                if kwargs.has(kw[0]) {
                    throw self.fail(line, f"keyword argument '{kw[0]}' repeated")
                }
                kwargs[kw[0]] = self.eval(kw[1], scope)
            }
        }
        if callee is _PyFunc { return self.call_func(callee, args, kwargs, line) }
        if callee is _PyBound { return self.method(callee.target, callee.name, args, kwargs, line) }
        if callee is _PyRef { return self.call_ref(callee.qual, args, kwargs, line) }
        if callee is _PyOpaque {
            throw self.dynamic(line, f"calling {callee.what} (line {callee.line})")
        }
        throw self.fail(line, f"{self.describe(callee)} is not callable")
    }

    pub fn call_func(self, f: _PyFunc, args: list[any], kwargs: dict[str, any], line: int) -> any {
        self.depth += 1
        if self.depth > 64 { throw self.dynamic(line, f"recursion in {f.name}()") }
        let local = _PyScope(f.scope)
        var i = 0
        var used: list[str] = []
        for pi in 0..f.params.len() {
            let p = f.params[pi]
            let name: str = p[0]
            if p[2] == "*" {
                var rest: list[any] = []
                while i < args.len() {
                    rest.push(args[i])
                    i += 1
                }
                local.vars[name] = rest
            } elif p[2] == "**" {
                var rest: dict[any, any] = {}
                for k in kwargs.keys() {
                    if not used.contains(k) { rest[k] = kwargs[k] }
                    used.push(k)
                }
                local.vars[name] = rest
            } elif i < args.len() {
                if kwargs.has(name) {
                    throw self.fail(line, f"{f.name}() got multiple values for '{name}'")
                }
                local.vars[name] = args[i]
                i += 1
            } elif kwargs.has(name) {
                local.vars[name] = kwargs[name]
                used.push(name)
            } elif f.has_default[pi] {
                local.vars[name] = f.defaults[pi]
            } else {
                throw self.fail(line, f"{f.name}() is missing the argument '{name}'")
            }
        }
        if i < args.len() { throw self.fail(line, f"{f.name}() takes {i} positional arguments") }
        for k in kwargs.keys() {
            if not used.contains(k) {
                throw self.fail(line, f"{f.name}() got an unexpected keyword argument '{k}'")
            }
        }
        let r = self.exec_block(f.body, local)
        self.depth -= 1
        return if r == null { null } else { r.value }
    }

    pub fn method(
        self,
        target: any,
        name: str,
        args: list[any],
        kwargs: dict[str, any],
        line: int
    ) -> any {
        if target is _PyLD and (name == "add_action" or name == "add_entity") and args.len() == 1 {
            target.entities.push(args[0])
            return null
        }
        if target is list {
            if name == "append" and args.len() == 1 {
                target.push(args[0])
                return null
            }
            if name == "extend" and args.len() == 1 {
                for x in self.iterate(args[0], line, "extend()") { target.push(x) }
                return null
            }
            if name == "insert" and args.len() == 2 and args[0] is int {
                target.insert(args[0], args[1])
                return null
            }
            if name == "copy" { return self.slice(target, null, null, line) }
        }
        if target is dict {
            if name == "items" {
                var out: list[any] = []
                for k in target.keys() { out.push([k, target[k]]) }
                return out
            }
            if name == "keys" { return target.keys() }
            if name == "values" {
                var out: list[any] = []
                for k in target.keys() { out.push(target[k]) }
                return out
            }
            if name == "get" and args.len() >= 1 {
                if target.has(args[0]) { return target[args[0]] }
                return if args.len() > 1 { args[1] } else { null }
            }
            if name == "update" {
                for a in args {
                    if not a is dict { throw self.fail(line, "dict.update() needs a dict") }
                    for k in a.keys() { target[k] = a[k] }
                }
                for k in kwargs.keys() { target[k] = kwargs[k] }
                return null
            }
            if name == "copy" {
                var out: dict[any, any] = {}
                for k in target.keys() { out[k] = target[k] }
                return out
            }
        }
        if target is str { return self.str_method(target, name, args, kwargs, line) }
        if target is Sub and name == "find" and _single_call(target, "find-pkg-share") {
            return _PyEager(target)
        }
        if _is_lazy(target) {
            throw self.dynamic(line, f"calling .{name}() on {self.describe(target)}")
        }
        if target is _PyRef or target is _PyOpaque { return self.attr(target, name, line) }
        throw self.fail(line, f"{self.describe(target)} has no supported method .{name}()")
    }

    pub fn str_method(
        self,
        s: str,
        name: str,
        args: list[any],
        kwargs: dict[str, any],
        line: int
    ) -> any {
        if name == "format" { return self.format(s, args, kwargs, line) }
        if name == "join" {
            let items = self.iterate(args[0], line, "str.join()")
            var pieces: list[any] = []
            for i in 0..items.len() {
                if i > 0 { pieces.push(s) }
                let v = items[i]
                if v is str {
                    pieces.push(v)
                } elif v is _PyEager {
                    pieces.push(v.sub)
                } else {
                    pieces.push(self.fmt_value(v, "", "", line, "str.join()"))
                }
            }
            return self.join_pieces(pieces)
        }
        for a in args {
            if not a is str {
                throw self.fail(
                    line,
                    f"str.{name}() needs string arguments, not {self.describe(a)}"
                )
            }
        }
        if name == "upper" { return s.upper() }
        if name == "lower" { return s.lower() }
        if name == "strip" { return if args.len() == 0 { s.strip() } else { s.strip(args[0]) } }
        if name == "lstrip" { return s.lstrip() }
        if name == "rstrip" { return s.rstrip() }
        if name == "replace" and args.len() == 2 { return s.replace(args[0], args[1]) }
        if name == "split" {
            let parts: list[str] = if args.len() == 0 { s.split() } else { s.split(args[0]) }
            var out: list[any] = []
            for p in parts { out.push(p) }
            return out
        }
        if name == "startswith" and args.len() == 1 { return s.starts_with(args[0]) }
        if name == "endswith" and args.len() == 1 { return s.ends_with(args[0]) }
        throw self.fail(line, f"str.{name}() is not supported")
    }

    pub fn call_ref(self, qual: str, args: list[any], kwargs: dict[str, any], line: int) -> any {
        let parts = qual.split(".")
        let root = parts[0]
        let last = parts[parts.len() - 1]
        if root == "builtins" { return self.builtin(last, args, kwargs, line) }
        if root == "os" { return self.os_call(qual, args, kwargs, line) }
        if root == "ament_index_python" {
            if last == "get_package_share_directory" or last == "get_package_prefix" {
                let b = self.bind(last, args, kwargs, ["package_name"], [], line)
                let name = if last == "get_package_prefix" {
                    "find-pkg-prefix"
                } else {
                    "find-pkg-share"
                }
                return _PyEager(
                    Sub.call(
                        name,
                        [self.sub(self.need(b, "package_name", last, line), line)]
                    )
                )
            }
        }
        if _LAUNCH_ROOTS.contains(root) { return self.launch_call(qual, last, args, kwargs, line) }
        throw self.dynamic(
            line,
            f"a call to `{qual}`",
            "only launch, launch_ros, os, os.path and ament_index_python calls are understood; " +
                _FIX
        )
    }

    pub fn builtin(self, name: str, args: list[any], kwargs: dict[str, any], line: int) -> any {
        if name == "print" { return null }
        if name == "open" {
            throw self.dynamic(
                line,
                "reading a file with open()",
                "load parameter files by path (parameters=[path]) instead; " + _FIX
            )
        }
        if name == "isinstance" { throw self.dynamic(line, "isinstance()") }
        let x: any = if args.len() > 0 { args[0] } else { null }
        if _is_lazy(x) and name == "str" and x is _PyEager { return x }
        if _is_lazy(x) {
            throw self.dynamic(
                line,
                f"{name}() of {self.describe(x)}",
                "its value is only known at launch time; " + _FIX
            )
        }
        if name == "str" { return if args.len() == 0 { "" } else { _py_str(x) } }
        if name == "int" {
            if x is str {
                let v = x.strip().to_int()
                if v == null { throw self.fail(line, f"invalid literal for int(): {_py_repr(x)}") }
                return v
            }
            if x is bool { return if x { 1 } else { 0 } }
            if _is_num(x) { return int(x) }
        }
        if name == "float" {
            if x is str {
                let v = x.strip().to_float()
                if v == null {
                    throw self.fail(line, f"could not convert string to float: {_py_repr(x)}")
                }
                return v
            }
            if _is_num(x) { return float(x) }
        }
        if name == "bool" { return self.truth(x, line, "bool()") }
        if name == "len" and (x is str or x is list or x is dict) { return x.len() }
        if name == "list" or name == "tuple" {
            if args.len() == 0 { return [] }
            return self.slice(self.iterate(x, line, f"{name}()"), null, null, line)
        }
        if name == "dict" {
            var out: dict[any, any] = {}
            if x is dict {
                for k in x.keys() { out[k] = x[k] }
            } elif x != null {
                for pair in self.iterate(x, line, "dict()") {
                    let p = self.iterate(pair, line, "dict()")
                    out[self.key(p[0], line)] = p[1]
                }
            }
            for k in kwargs.keys() { out[k] = kwargs[k] }
            return out
        }
        if name == "range" {
            var lo = 0
            var hi = 0
            if args.len() == 1 {
                hi = x
            } else {
                lo = args[0]
                hi = args[1]
            }
            var out: list[any] = []
            for i in lo..hi { out.push(i) }
            return out
        }
        if name == "enumerate" {
            var out: list[any] = []
            var i: int = kwargs.get("start") ?? 0
            for v in self.iterate(x, line, "enumerate()") {
                out.push([i, v])
                i += 1
            }
            return out
        }
        if name == "zip" {
            var lists: list[any] = []
            var n = -1
            for a in args {
                let items = self.iterate(a, line, "zip()")
                lists.push(items)
                if n < 0 or items.len() < n { n = items.len() }
            }
            var out: list[any] = []
            for i in 0..max(n, 0) {
                var row: list[any] = []
                for l in lists { row.push(l[i]) }
                out.push(row)
            }
            return out
        }
        if name == "sorted" {
            var items: list[any] = self.slice(self.iterate(x, line, "sorted()"), null, null, line)
            items.sort()
            return items
        }
        if (name == "min" or name == "max") and args.len() > 0 {
            let items: list[any] = if args.len() == 1 {
                self.iterate(x, line, f"{name}()")
            } else {
                args
            }
            var best = items[0]
            for v in items {
                if name == "min" and self.compare("<", v, best, line) { best = v }
                if name == "max" and self.compare(">", v, best, line) { best = v }
            }
            return best
        }
        throw self.fail(line, f"{name}() is not supported on {self.describe(x)}")
    }

    pub fn os_call(self, qual: str, args: list[any], kwargs: dict[str, any], line: int) -> any {
        if qual == "os.path.join" {
            var all_text = true
            var lazy = false
            for a in args {
                if not a is str { all_text = false }
                if a is Sub { lazy = true }
            }
            if all_text {
                var texts: list[str] = []
                for a in args { texts.push(a) }
                return _os_join(texts)
            }
            let joined = Sub.call("path-join", args.map(|a| self.sub(a, line)))
            return if lazy { joined } else { _PyEager(joined) }
        }
        if qual == "os.environ.get" or qual == "os.getenv" {
            let b = self.bind(qual, args, kwargs, ["key", "default"], [], line)
            let key = self.sub(self.need(b, "key", qual, line), line)
            let fallback = b.get("default")
            if fallback == null { return _PyEager(Sub.call("optenv", [key])) }
            return _PyEager(Sub.call("env", [key, self.sub(fallback, line)]))
        }
        if ["os.path.dirname", "os.path.basename", "os.path.abspath", "os.path.realpath", "os.path.normpath"].contains(qual) and
            args.len() == 1 {
            let x = args[0]
            if x is str {
                if qual == "os.path.dirname" or qual == "os.path.basename" {
                    let cut = x.rfind("/")
                    if qual == "os.path.dirname" {
                        return if cut < 0 { "" } else { x.slice(0, max(cut, 1)) }
                    }
                    return x.slice(cut + 1, x.len())
                }
                return x
            }
            if x is _PyEager and qual != "os.path.basename" {
                if qual != "os.path.dirname" { return x }
                if _single_call(x.sub, "filename") { return _PyEager(Sub.call("dirname", [])) }
            }
        }
        throw self.dynamic(
            line,
            f"a call to `{qual}`",
            "only os.path.join, os.environ and os.getenv are understood; " + _FIX
        )
    }

    pub fn bind(
        self,
        what: str,
        args: list[any],
        kwargs: dict[str, any],
        positional: list[str],
        keywords: list[str],
        line: int
    ) -> dict[str, any] {
        if args.len() > positional.len() {
            throw self.fail(line, f"{what}() takes at most {positional.len()} positional arguments")
        }
        var out: dict[str, any] = {}
        for i in 0..args.len() { out[positional[i]] = args[i] }
        for k in kwargs.keys() {
            if not positional.contains(k) and not keywords.contains(k) {
                throw self.fail(line, f"{what}() got an unexpected keyword argument '{k}'")
            }
            if out.has(k) { throw self.fail(line, f"{what}() got multiple values for '{k}'") }
            out[k] = kwargs[k]
        }
        return out
    }

    pub fn need(self, b: dict[str, any], key: str, what: str, line: int) -> any {
        let v = b.get(key)
        if v == null { throw self.fail(line, f"{what}() needs `{key}`") }
        return v
    }

    pub fn sub(self, v: any, line: int) -> Sub {
        if v is Sub { return v }
        if v is _PyEager { return v.sub }
        if v is str { return Sub.text(v) }
        if v is bool or v is int or v is float { return as_sub(v) }
        if v is list {
            var out = Sub([])
            for item in v { out = _cat(out, self.sub(item, line)) }
            return out
        }
        throw self.fail(
            line,
            f"{self.describe(v)} is given where a string or substitution is expected"
        )
    }

    pub fn opt_sub(self, v: any, line: int) -> Sub? {
        if v == null { return null }
        return self.sub(v, line)
    }

    pub fn text(self, v: any, line: int, what: str) -> str {
        if v is str { return v }
        if v is Sub and v.is_literal() { return v.literal() }
        throw self.fail(line, f"{what} must be a plain string, not {self.describe(v)}")
    }

    pub fn flag(self, v: any, line: int) -> any {
        if v is bool { return v }
        return self.sub(v, line)
    }

    pub fn actions_of(self, v: any, line: int) -> list[Action] {
        var out: list[Action] = []
        self.collect(v, line, out)
        return out
    }

    pub fn collect(self, v: any, line: int, out: list[Action]) -> void {
        if v == null { return }
        if v is Action {
            out.push(v)
        } elif v is _PyLD or v is list {
            let items: list[any] = if v is _PyLD { v.entities } else { v }
            for x in items { self.collect(x, line, out) }
        } else {
            throw self.fail(line, f"{self.describe(v)} is not a launch action")
        }
    }

    pub fn cond(self, v: any, line: int) -> Cond? {
        if v == null { return null }
        if v is Cond { return v }
        throw self.fail(
            line,
            f"condition= needs IfCondition, UnlessCondition or LaunchConfigurationEquals, not {self.describe(v)}"
        )
    }

    pub fn subs_list(self, v: any, line: int) -> list[Sub] {
        if v is str or v is Sub or v is _PyEager { return [self.sub(v, line)] }
        var out: list[Sub] = []
        for item in self.iterate(v, line, "a list of arguments") { out.push(self.sub(item, line)) }
        return out
    }

    pub fn sub_dict(self, v: any, line: int) -> dict[str, Sub] {
        var out: dict[str, Sub] = {}
        if v is dict {
            for k in v.keys() {
                out[self.text(k, line, "an environment variable name")] = self.sub(v[k], line)
            }
            return out
        }
        for pair in self.iterate(v, line, "a list of pairs") {
            let p = self.iterate(pair, line, "a pair")
            if p.len() != 2 { throw self.fail(line, "expected (name, value) pairs") }
            out[self.text(p[0], line, "a name")] = self.sub(p[1], line)
        }
        return out
    }

    pub fn param_value(self, v: any, line: int) -> any {
        if v is str or v is int or v is float or v is bool or v is ParamValue { return v }
        if v is Sub { return v }
        if v is _PyEager { return v.sub }
        if v is list {
            var dynamic = false
            for x in v {
                if _is_lazy(x) { dynamic = true }
            }
            if dynamic { return self.sub(v, line) }
            var out: list[any] = []
            for x in v { out.push(self.param_value(x, line)) }
            return out
        }
        if v is dict {
            var out: dict[str, any] = {}
            for k in v.keys() {
                out[self.text(k, line, "a parameter name")] = self.param_value(v[k], line)
            }
            return out
        }
        throw self.fail(line, f"{self.describe(v)} is not a parameter value")
    }

    pub fn params(self, v: any, line: int) -> list[any] {
        var out: list[any] = []
        for item in self.iterate(v, line, "parameters") {
            if item is dict {
                out.push(self.param_value(item, line))
            } else {
                out.push(self.sub(item, line))
            }
        }
        return out
    }

    pub fn remaps(self, v: any, line: int) -> list[(Sub, Sub)] {
        var out: list[(Sub, Sub)] = []
        for pair in self.iterate(v, line, "remappings") {
            let p = self.iterate(pair, line, "a remapping")
            if p.len() != 2 { throw self.fail(line, "a remapping is a (from, to) pair") }
            out.push((self.sub(p[0], line), self.sub(p[1], line)))
        }
        return out
    }

    pub fn id_of(self, a: Action) -> str {
        let have = a.attrs.get("id")
        if have != null { return have }
        var base = ""
        for pair in self.names {
            if pair[0] == a {
                base = pair[1]
                break
            }
        }
        if base == "" {
            self.auto_id += 1
            base = f"action{self.auto_id}"
        }
        var id = base
        var k = 2
        while self.used_ids.contains(id) {
            id = f"{base}_{k}"
            k += 1
        }
        self.used_ids.push(id)
        a.attrs["id"] = id
        return id
    }

    pub fn target(self, v: any, line: int) -> str {
        if v == null { return "" }
        if v is Action { return self.id_of(v) }
        if v is _PyMatcher { return self.target(v.target, line) }
        if v is str or v is Sub { return self.text(v, line, "an event target") }
        throw self.fail(line, f"{self.describe(v)} cannot be an event target")
    }

    pub fn container_name(self, v: any, line: int) -> Sub {
        if not v is Action { return self.sub(v, line) }
        if v.kind != "container" or v.get("name") == null {
            throw self.fail(
                line,
                f"target_container needs a named ComposableNodeContainer, not {self.describe(v)}"
            )
        }
        let ns: Sub? = v.get("namespace")
        if ns == null or ns.is_literal() and ns.literal() == "" { return v.attrs["name"] }
        return _cat(_cat(ns, Sub.text("/")), v.attrs["name"])
    }

    pub fn node_like(self, kind: str, b: dict[str, any], line: int) -> Action {
        var attrs: dict[str, any] = {}
        for key in b.keys() {
            let v = b[key]
            if v == null or _IGNORED_KW.contains(key) { continue }
            if _SCALAR_KW.contains(key) {
                attrs[key] = self.sub(v, line)
            } elif key == "parameters" {
                attrs[key] = self.params(v, line)
            } elif key == "remappings" {
                attrs[key] = self.remaps(v, line)
            } elif key == "arguments" or key == "ros_arguments" or key == "cmd" {
                attrs[key] = self.subs_list(v, line)
            } elif key == "additional_env" or key == "env" {
                attrs[key] = self.sub_dict(v, line)
            } elif key == "on_exit" {
                attrs[key] = self.actions_of(v, line)
            } elif key == "extra_arguments" {
                var extra: list[any] = []
                for d in self.iterate(v, line, "extra_arguments") {
                    extra.push(self.param_value(d, line))
                }
                attrs[key] = extra
            } elif key == "composable_node_descriptions" {
                var nodes: list[Action] = []
                for x in self.iterate(v, line, "composable_node_descriptions") {
                    if not (x is Action and x.kind == "composable") {
                        throw self.fail(
                            line,
                            f"composable_node_descriptions needs ComposableNode entries, not {self.describe(x)}"
                        )
                    }
                    nodes.push(x)
                }
                attrs["composable"] = nodes
            } elif key == "target_container" {
                attrs["target"] = self.container_name(v, line)
            }
        }
        return Action(kind, attrs, [], self.cond(b.get("condition"), line), self.origin(line))
    }

    pub fn launch_call(
        self,
        qual: str,
        last: str,
        args: list[any],
        kwargs: dict[str, any],
        line: int
    ) -> any {
        let o = self.origin(line)
        if last == "OpaqueFunction" or last == "OpaqueCoroutine" {
            throw self.dynamic(
                line,
                last,
                f"{last} runs Python code while launching; write that logic with launch substitutions and conditions, or write the launch file as XML or YAML launch or as a ros.App"
            )
        }
        if last == "ExecuteLocal" {
            throw self.dynamic(line, "ExecuteLocal", "use ExecuteProcess (or Node) instead")
        }
        if last == "LaunchDescription" {
            let b = self.bind(last, args, kwargs, ["initial_entities"], ["deprecated_reason"], line)
            var ents: list[any] = []
            let given = b.get("initial_entities")
            if given != null {
                for e in self.iterate(given, line, "LaunchDescription()") { ents.push(e) }
            }
            return _PyLD(ents)
        }
        if last == "DeclareLaunchArgument" {
            let b = self.bind(
                last,
                args,
                kwargs,
                ["name"],
                ["default_value", "description", "choices"],
                line
            )
            let name = self.text(self.need(b, "name", last, line), line, "a launch argument name")
            let d = b.get("default_value")
            let fallback: any = if d == null { null } else { self.sub(d, line) }
            let desc = b.get("description")
            let description = if desc == null {
                ""
            } else {
                self.text(desc, line, "a launch argument description")
            }
            var choices: list[any]? = null
            let given = b.get("choices")
            if given != null {
                var cs: list[any] = []
                for c in self.iterate(given, line, "choices") { cs.push(self.sub(c, line)) }
                choices = cs
            }
            return arg_action(name, fallback, description, choices, origin: o)
        }
        if last == "LaunchConfiguration" {
            let b = self.bind(last, args, kwargs, ["variable_name", "default"], [], line)
            var call_args: list[Sub] = [self.sub(self.need(b, "variable_name", last, line), line)]
            if b.get("default") != null { call_args.push(self.sub(b["default"], line)) }
            return Sub.call("var", call_args)
        }
        if last == "SetLaunchConfiguration" {
            let b = self.bind(last, args, kwargs, ["name", "value"], ["condition"], line)
            let name = self.text(
                self.need(b, "name", last, line),
                line,
                "a launch configuration name"
            )
            return let_action(name, self.sub(self.need(b, "value", last, line), line), origin: o).when(
                self.cond(b.get("condition"), line)
            )
        }
        if last == "UnsetLaunchConfiguration" {
            let b = self.bind(last, args, kwargs, ["name"], ["condition"], line)
            let name = self.text(
                self.need(b, "name", last, line),
                line,
                "a launch configuration name"
            )
            return Action("unset", {"name": name}, [], self.cond(b.get("condition"), line), o)
        }
        if last == "TextSubstitution" {
            let b = self.bind(last, args, kwargs, ["text"], [], line)
            return self.sub(self.need(b, "text", last, line), line)
        }
        if last == "PathJoinSubstitution" {
            let b = self.bind(last, args, kwargs, ["substitutions"], [], line)
            let parts = self.iterate(self.need(b, "substitutions", last, line), line, last)
            return Sub.call("path-join", parts.map(|p| self.sub(p, line)))
        }
        if last == "PythonExpression" {
            let b = self.bind(last, args, kwargs, ["expression"], ["python_modules"], line)
            if b.get("python_modules") != null {
                throw self.dynamic(
                    line,
                    "PythonExpression with python_modules",
                    "only expressions over the builtins and math can be evaluated; " + _FIX
                )
            }
            return Sub.call("eval", [self.sub(self.need(b, "expression", last, line), line)])
        }
        if last == "EnvironmentVariable" {
            let b = self.bind(last, args, kwargs, ["name"], ["default_value"], line)
            var call_args: list[Sub] = [self.sub(self.need(b, "name", last, line), line)]
            if b.get("default_value") != null { call_args.push(self.sub(b["default_value"], line)) }
            return Sub.call("env", call_args)
        }
        if last == "Command" {
            let b = self.bind(last, args, kwargs, ["command"], ["on_stderr"], line)
            let cmd = self.need(b, "command", last, line)
            if not cmd is list { return Sub.call("command", [self.sub(cmd, line)]) }
            var joined = Sub([])
            for i in 0..cmd.len() {
                if i > 0 { joined = _cat(joined, Sub.text(" ")) }
                joined = _cat(joined, self.sub(cmd[i], line))
            }
            return Sub.call("command", [joined])
        }
        if last == "Parameter" and qual.contains("substitutions") {
            let b = self.bind(last, args, kwargs, ["name"], ["default"], line)
            var call_args: list[Sub] = [self.sub(self.need(b, "name", last, line), line)]
            if b.get("default") != null { call_args.push(self.sub(b["default"], line)) }
            return Sub.call("param", call_args)
        }
        if _SUBST_CALLS.has(last) {
            let spec = _SUBST_CALLS[last]
            var names: list[str] = []
            for i in 1..spec.len() { names.push(spec[i]) }
            let b = self.bind(last, args, kwargs, names, [], line)
            var call_args: list[Sub] = []
            for n in names { call_args.push(self.sub(self.need(b, n, last, line), line)) }
            return Sub.call(spec[0], call_args)
        }
        if last == "IfCondition" or last == "UnlessCondition" {
            let b = self.bind(last, args, kwargs, ["predicate_expression"], [], line)
            let kind = if last == "IfCondition" { "if" } else { "unless" }
            return Cond(kind, [self.sub(self.need(b, "predicate_expression", last, line), line)])
        }
        if last == "LaunchConfigurationEquals" or last == "LaunchConfigurationNotEquals" {
            let b = self.bind(
                last,
                args,
                kwargs,
                ["launch_configuration_name", "expected_value"],
                [],
                line
            )
            let name = self.sub(self.need(b, "launch_configuration_name", last, line), line)
            let kind = if last == "LaunchConfigurationEquals" { "equals" } else { "not-equals" }
            return Cond(
                kind,
                [
                    Sub.call("var", [name]),
                    self.sub(self.need(b, "expected_value", last, line), line),
                ]
            )
        }
        if last == "Node" {
            let b = self.bind(last, args, kwargs, [], _NODE_KW, line)
            self.need(b, "executable", last, line)
            return self.node_like("node", b, line)
        }
        if last == "LifecycleNode" {
            let b = self.bind(last, args, kwargs, [], _NODE_KW + ["autostart"], line)
            self.need(b, "executable", last, line)
            return self.node_like("lifecycle_node", b, line)
        }
        if last == "ComposableNodeContainer" {
            let b = self.bind(
                last,
                args,
                kwargs,
                [],
                _NODE_KW + ["composable_node_descriptions"],
                line
            )
            let c = self.node_like("container", b, line)
            if not c.attrs.has("composable") { c.attrs["composable"] = [] }
            return c
        }
        if last == "ComposableNode" {
            let kw = [
                "package",
                "plugin",
                "name",
                "namespace",
                "parameters",
                "remappings",
                "extra_arguments",
                "condition",
            ]
            let b = self.bind(last, args, kwargs, [], kw, line)
            self.need(b, "plugin", last, line)
            return self.node_like("composable", b, line)
        }
        if last == "LoadComposableNodes" {
            let kw = ["composable_node_descriptions", "target_container", "condition"]
            let b = self.bind(last, args, kwargs, [], kw, line)
            self.need(b, "target_container", last, line)
            return self.node_like("load_composable", b, line)
        }
        if last == "ExecuteProcess" {
            let b = self.bind(last, args, kwargs, [], _EXEC_KW, line)
            let cmd = self.subs_list(self.need(b, "cmd", last, line), line)
            let a = self.node_like("executable", b, line)
            let made = exec_action(cmd, origin: o)
            for k in a.attrs.keys() {
                if k != "cmd" { made.attrs[k] = a.attrs[k] }
            }
            return made.when(a.condition)
        }
        if last == "IncludeLaunchDescription" {
            let b = self.bind(
                last,
                args,
                kwargs,
                ["launch_description_source"],
                ["launch_arguments", "condition"],
                line
            )
            let src = self.need(b, "launch_description_source", last, line)
            if src is _PyLD {
                throw self.dynamic(
                    line,
                    "including a LaunchDescription object",
                    "include a launch file by path instead"
                )
            }
            let file = if src is _PySource { src.path } else { self.sub(src, line) }
            var pairs: list[(str, any)] = []
            let given = b.get("launch_arguments")
            if given != null {
                let items: list[any] = if given is dict {
                    self.method(given, "items", [], {}, line)
                } else {
                    self.iterate(given, line, "launch_arguments")
                }
                for pair in items {
                    let p = self.iterate(pair, line, "a launch argument")
                    if p.len() != 2 {
                        throw self.fail(line, "launch_arguments needs (name, value) pairs")
                    }
                    pairs.push(
                        (self.text(p[0], line, "a launch argument name"), self.sub(p[1], line))
                    )
                }
            }
            return include_action(file, pairs, origin: o).when(self.cond(b.get("condition"), line))
        }
        if _SOURCES.contains(last) {
            let b = self.bind(last, args, kwargs, ["launch_file_path"], [], line)
            return _PySource(self.sub(self.need(b, "launch_file_path", last, line), line))
        }
        if last == "GroupAction" {
            let kw = ["scoped", "forwarding", "launch_configurations", "condition"]
            let b = self.bind(last, args, kwargs, ["actions"], kw, line)
            let children = self.actions_of(self.need(b, "actions", last, line), line)
            let a = group_action(children, origin: o)
            if b.get("scoped") != null { a.attrs["scoped"] = self.flag(b["scoped"], line) }
            if b.get("forwarding") != null {
                a.attrs["forwarding"] = self.flag(b["forwarding"], line)
            }
            if b.get("launch_configurations") != null {
                a.attrs["launch_configurations"] = self.sub_dict(b["launch_configurations"], line)
            }
            return a.when(self.cond(b.get("condition"), line))
        }
        if _SIMPLE_ACTIONS.has(last) {
            let spec = _SIMPLE_ACTIONS[last]
            var names: list[str] = []
            for i in 1..spec.len() { names.push(spec[i].split(":")[0]) }
            let b = self.bind(last, args, kwargs, names, ["condition"], line)
            var attrs: dict[str, any] = {}
            for i in 1..spec.len() {
                let pair = spec[i].split(":")
                attrs[pair[1]] = self.sub(self.need(b, pair[0], last, line), line)
            }
            return Action(spec[0], attrs, [], self.cond(b.get("condition"), line), o)
        }
        if last == "SetParameter" {
            let b = self.bind(last, args, kwargs, ["name", "value"], ["condition"], line)
            let attrs: dict[str, any] = {
                "name": self.sub(self.need(b, "name", last, line), line),
                "value": self.param_value(
                    self.need(b, "value", last, line),
                    line
                ),
            }
            return Action("set_parameter", attrs, [], self.cond(b.get("condition"), line), o)
        }
        if last == "AppendEnvironmentVariable" {
            let b = self.bind(
                last,
                args,
                kwargs,
                ["name", "value"],
                ["prepend", "separator", "condition"],
                line
            )
            var attrs: dict[str, any] = {
                "name": self.sub(self.need(b, "name", last, line), line),
                "value": self.sub(self.need(b, "value", last, line), line),
            }
            if b.get("prepend") != null { attrs["prepend"] = self.sub(b["prepend"], line) }
            if b.get("separator") != null { attrs["separator"] = self.sub(b["separator"], line) }
            return Action("append_env", attrs, [], self.cond(b.get("condition"), line), o)
        }
        if last == "TimerAction" {
            let b = self.bind(
                last,
                args,
                kwargs,
                ["period", "actions"],
                ["cancel_on_shutdown", "condition"],
                line
            )
            let children = self.actions_of(self.need(b, "actions", last, line), line)
            let a = timer_action(
                self.sub(self.need(b, "period", last, line), line),
                children,
                origin: o
            )
            if b.get("cancel_on_shutdown") != null {
                a.attrs["cancel_on_shutdown"] = self.flag(b["cancel_on_shutdown"], line)
            }
            return a.when(self.cond(b.get("condition"), line))
        }
        if last == "LogInfo" {
            let b = self.bind(last, args, kwargs, ["msg"], ["condition"], line)
            let attrs: dict[str, any] = {
                "message": self.sub(self.need(b, "msg", last, line), line),
                "level": Sub.text("info"),
            }
            return Action("log", attrs, [], self.cond(b.get("condition"), line), o)
        }
        if last == "Shutdown" {
            if qual.contains(".events") {
                let b = self.bind(last, args, kwargs, [], ["reason", "due_to_sigint"], line)
                return _PyEvent("shutdown", null, "", b.get("reason"))
            }
            let b = self.bind(last, args, kwargs, [], ["reason", "condition"], line)
            return self.shutdown(b.get("reason"), self.cond(b.get("condition"), line), line)
        }
        if last == "EmitEvent" {
            let b = self.bind(last, args, kwargs, [], ["event", "condition"], line)
            let ev = self.need(b, "event", last, line)
            let c = self.cond(b.get("condition"), line)
            if ev is Action and ev.kind == "shutdown" { return ev.when(c) }
            if ev is _PyEvent and ev.kind == "shutdown" { return self.shutdown(ev.reason, c, line) }
            if ev is _PyEvent and ev.kind == "change_state" {
                let attrs: dict[str, any] = {
                    "target": self.target(ev.target, line),
                    "transition": ev.transition,
                }
                return Action("change_state", attrs, [], c, o)
            }
            throw self.dynamic(
                line,
                f"emitting {self.describe(ev)}",
                "only Shutdown and lifecycle ChangeState events are understood"
            )
        }
        if last == "ChangeState" {
            let b = self.bind(
                last,
                args,
                kwargs,
                [],
                ["lifecycle_node_matcher", "transition_id"],
                line
            )
            let tid = self.need(b, "transition_id", last, line)
            if not (tid is int and tid >= 0 and tid < _TRANSITION_LABELS.len()) {
                throw self.fail(
                    line,
                    f"ChangeState needs a lifecycle_msgs Transition constant, not {self.describe(tid)}"
                )
            }
            return _PyEvent(
                "change_state",
                b.get("lifecycle_node_matcher"),
                _TRANSITION_LABELS[tid],
                null
            )
        }
        if last == "matches_action" {
            let b = self.bind(last, args, kwargs, ["target_action"], [], line)
            return _PyMatcher(self.need(b, "target_action", last, line))
        }
        if last == "matches_node_name" {
            let b = self.bind(last, args, kwargs, ["node_name"], [], line)
            return _PyMatcher(self.text(self.need(b, "node_name", last, line), line, "a node name"))
        }
        if last == "RegisterEventHandler" {
            let b = self.bind(last, args, kwargs, ["event_handler"], ["condition"], line)
            let h = self.need(b, "event_handler", last, line)
            if not h is _PyHandler {
                throw self.fail(
                    line,
                    f"RegisterEventHandler needs an event handler, not {self.describe(h)}"
                )
            }
            let a = on_event_action(h.event, self.target(h.target, line), h.children, origin: o)
            for k in h.extra.keys() { a.attrs[k] = h.extra[k] }
            return a.when(self.cond(b.get("condition"), line))
        }
        if _HANDLERS.has(last) {
            let spec = _HANDLERS[last]
            var kw: list[str] = [spec[2]]
            if spec[1] != "" { kw.push(spec[1]) }
            if last == "OnProcessIO" {
                kw.push("on_stderr")
                kw.push("on_stdin")
            }
            let b = self.bind(last, args, kwargs, [], kw, line)
            if last == "OnProcessIO" and (b.get("on_stderr") != null or b.get("on_stdin") != null) {
                throw self.dynamic(line, "OnProcessIO on_stderr/on_stdin callbacks")
            }
            let target = if spec[1] == "" { null } else { b.get(spec[1]) }
            return _PyHandler(spec[0], target, self.actions_of(b.get(spec[2]), line))
        }
        if last == "OnStateTransition" {
            let kw = [
                "target_lifecycle_node",
                "goal_state",
                "start_state",
                "entities",
                "transition",
                "matcher",
            ]
            let b = self.bind(last, args, kwargs, [], kw, line)
            if b.get("matcher") != null {
                throw self.dynamic(
                    line,
                    "OnStateTransition with a custom matcher",
                    "use target_lifecycle_node instead"
                )
            }
            let h = _PyHandler(
                "state_transition",
                b.get("target_lifecycle_node"),
                self.actions_of(b.get("entities"), line)
            )
            for k in ["goal_state", "start_state", "transition"] {
                if b.get(k) != null { h.extra[k] = self.text(b[k], line, k) }
            }
            return h
        }
        if last == "ParameterValue" {
            let b = self.bind(last, args, kwargs, ["value"], ["value_type"], line)
            let v = self.param_value(self.need(b, "value", last, line), line)
            let t = b.get("value_type")
            if t == null { return ParamValue(v) }
            if t is _PyRef and
                ["builtins.str", "builtins.int", "builtins.float", "builtins.bool"].contains(t.qual) {
                return ParamValue(v, t.qual.slice(9, t.qual.len()))
            }
            throw self.fail(
                line,
                f"ParameterValue value_type must be str, int, float or bool, not {self.describe(t)}"
            )
        }
        if last == "ParameterFile" {
            let b = self.bind(last, args, kwargs, ["param_file"], ["allow_substs"], line)
            return self.sub(self.need(b, "param_file", last, line), line)
        }
        throw self.fail(line, f"`{qual}` is not supported in Python launch files by jaiROS; {_FIX}")
    }

    pub fn shutdown(self, reason: any, c: Cond?, line: int) -> Action {
        var attrs: dict[str, any] = {}
        if reason != null { attrs["reason"] = self.sub(reason, line) }
        return Action("shutdown", attrs, [], c, self.origin(line))
    }
}

#: Translate the Python launch file `text` (read from `path`, used in origins and errors) into a
#: launch description, without running Python; dynamic constructs raise `LaunchError`.
pub fn load_python_text(text: str, path: str) -> Description {
    let toks = _PyLexer(text, path).run()
    let tree = _PyParser(toks, path).parse_module()
    return _PyEval(path).run(tree)
}

#: Translate the Python launch file at `path` into a launch description (see `load_python_text`).
pub fn load_python(path: str) -> Description { return load_python_text(read_file(path), path) }
