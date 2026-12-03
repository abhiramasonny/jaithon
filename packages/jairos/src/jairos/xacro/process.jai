#: The xacro processor: properties, macros, includes, conditionals and substitution args, producing plain XML like ROS xacro.
from std.io import read_file, Path
from std.os import env as os_env, cwd
from std.str import StringBuilder
from std.xml import Element, XmlError, parse as parse_xml, to_string
from .expr import XacroError, evaluate, builtin_symbol, to_text

let _XACRO_NS = "http://www.ros.org/wiki/xacro"

class _Block {
    pub let node: Element
    pub let children_only: bool

    pub fn init(self, node: Element, children_only: bool) {
        self.node = node
        self.children_only = children_only
    }
}

class _Macro {
    pub let name: str
    pub let node: Element
    pub let params: list[str]
    pub let file: str

    pub fn init(self, name: str, node: Element, params: list[str], file: str) {
        self.name = name
        self.node = node
        self.params = params
        self.file = file
    }
}

class _Scope {
    pub let parent: _Scope?
    pub var values: dict[str, any]
    pub var lazy: dict[str, str]
    pub var lazy_scope: dict[str, _Scope]
    pub var busy: set[str]
    pub var macros: dict[str, _Macro]

    pub fn init(self, parent: _Scope?) {
        self.parent = parent
        self.values = {}
        self.lazy = {}
        self.lazy_scope = {}
        self.busy = set()
        self.macros = {}
    }

    pub fn macro_named(self, name: str) -> _Macro? {
        var scope: _Scope? = self
        while scope is not null {
            let found = scope.macros.get(name)
            if found is not null { return found }
            scope = scope.parent
        }
        return null
    }

    pub fn has(self, name: str) -> bool {
        var scope: _Scope? = self
        while scope is not null {
            if scope.values.has(name) or scope.lazy.has(name) { return true }
            scope = scope.parent
        }
        return false
    }

    pub fn owner(self, name: str) -> _Scope? {
        var scope: _Scope? = self
        while scope is not null {
            if scope.values.has(name) or scope.lazy.has(name) { return scope }
            scope = scope.parent
        }
        return null
    }

    pub fn root(self) -> _Scope {
        var scope: _Scope = self
        while scope.parent is not null { scope = scope.parent ?? scope }
        return scope
    }

    pub fn set(self, name: str, value: any) -> void {
        self.lazy.remove(name)
        self.values[name] = value
    }

    pub fn set_lazy(self, name: str, raw: str, eval_scope: _Scope) -> void {
        self.values.remove(name)
        self.lazy[name] = raw
        self.lazy_scope[name] = eval_scope
    }
}

fn _is_decimal(text: str) -> bool {
    var i = 0
    let n = text.len()
    if n == 0 { return false }
    if text[0] == "+" or text[0] == "-" { i = 1 }
    var digits = 0
    while i < n and text[i] >= "0" and text[i] <= "9" {
        i += 1
        digits += 1
    }
    if i < n and text[i] == "." {
        i += 1
        while i < n and text[i] >= "0" and text[i] <= "9" {
            i += 1
            digits += 1
        }
    }
    if digits == 0 { return false }
    if i < n and (text[i] == "e" or text[i] == "E") {
        i += 1
        if i < n and (text[i] == "+" or text[i] == "-") { i += 1 }
        var exp_digits = 0
        while i < n and text[i] >= "0" and text[i] <= "9" {
            i += 1
            exp_digits += 1
        }
        if exp_digits == 0 { return false }
    }
    return i == n
}

fn _literal(value: any) -> any {
    if not value is str { return value }
    let text = value.strip()
    if text == "true" or text == "True" { return true }
    if text == "false" or text == "False" { return false }
    if _is_decimal(text) {
        let as_int = text.to_int()
        if as_int is not null { return as_int }
        return text.to_float() ?? value
    }
    let lower = text.lower()
    if lower == "inf" or lower == "-inf" or lower == "+inf" or lower == "nan" or lower == "infinity" {
        return lower.to_float() ?? value
    }
    return value
}

fn _truth(value: any, what: str) -> bool {
    if value is bool { return value }
    if value is int or value is float { return value != 0 }
    if value is str {
        let text = value.strip()
        if text == "true" or text == "True" { return true }
        if text == "false" or text == "False" { return false }
        if _is_decimal(text) { return (text.to_float() ?? 0.0) != 0.0 }
    }
    throw XacroError(
        f"Xacro conditional '{what}' evaluated to \"{to_text(value)}\", which is neither true nor false nor a number"
    )
}

fn _is_xacro(node: Element) -> bool {
    if node.prefix() == "xacro" { return true }
    return node.prefix() != "" and node.namespace() == _XACRO_NS
}

fn _absolute(path: str) -> str {
    if Path(path).is_absolute() { return path }
    return Path(cwd()).join(path).normalize().to_str()
}

fn _params_of(spec: str) -> list[str] { return spec.split() }

fn _first_dir(path: str) -> str {
    let parent = Path(path).parent().to_str()
    return if parent == "" { "." } else { parent }
}

#: Process xacro files and strings into URDF text.
#:
#: `package_paths` maps package names to directories for `$(find pkg)`; `args` supplies `$(arg name)` values.
#: Without a `package_paths` entry, `$(find pkg)` looks in `AMENT_PREFIX_PATH` (`share/<pkg>`) and `ROS_PACKAGE_PATH`.
#:
#: ```
#: Xacro().process_string("<robot xmlns:xacro='http://www.ros.org/wiki/xacro'><xacro:property name='n' value='2'/><link name='l${n * 2}'/></robot>")
#: ```
pub class Xacro {
    pub var package_paths: dict[str, str]
    pub var args: dict[str, str]
    var arg_values: dict[str, str]
    var files: list[str]
    var depth: int

    pub fn init(self, package_paths: dict[str, str]? = null, args: dict[str, str]? = null) {
        self.package_paths = package_paths ?? {}
        self.args = args ?? {}
        self.arg_values = {}
        self.files = []
        self.depth = 0
    }

    fn here(self) -> str {
        return if self.files.len() == 0 { "" } else { self.files[self.files.len() - 1] }
    }

    fn fail(self, message: str, node: Element? = null) -> XacroError {
        return XacroError(message, self.here(), if node is null { 0 } else { node.line })
    }

    fn find_package(self, name: str) -> str {
        if self.package_paths.has(name) { return _absolute(self.package_paths[name]) }
        for prefix in (os_env("AMENT_PREFIX_PATH") ?? "").split(":") {
            if prefix != "" and Path(prefix).join("share", name).is_dir() {
                return Path(prefix).join("share", name).to_str()
            }
        }
        for root in (os_env("ROS_PACKAGE_PATH") ?? "").split(":") {
            if root != "" and Path(root).join(name).is_dir() {
                return Path(root).join(name).to_str()
            }
        }
        throw self.fail(f"package '{name}' not found")
    }

    fn substitution(self, command: str, scope: _Scope) -> any {
        let parts = command.split()
        if parts.len() == 0 { throw self.fail("empty substitution $()") }
        let verb = parts[0]
        if verb == "find" {
            if parts.len() != 2 {
                throw self.fail(f"$(find) expects one package name, got $({command})")
            }
            return self.find_package(parts[1])
        }
        if verb == "arg" {
            if parts.len() != 2 { throw self.fail(f"$(arg) expects one name, got $({command})") }
            let name = parts[1]
            if self.args.has(name) { return self.args[name] }
            if self.arg_values.has(name) { return self.arg_values[name] }
            throw self.fail(f"Undefined substitution argument {name}")
        }
        if verb == "env" {
            if parts.len() != 2 { throw self.fail(f"$(env) expects one name, got $({command})") }
            return os_env(parts[1]) ?? (throw self.fail(f"environment variable '{parts[1]}' is not set"))
        }
        if verb == "optenv" {
            if parts.len() < 2 { throw self.fail(f"$(optenv) expects a name, got $({command})") }
            return os_env(parts[1]) ?? " ".join(parts.slice(2, parts.len()))
        }
        if verb == "eval" { return self.expression(command.slice(4, command.len()).strip(), scope) }
        if verb == "dirname" {
            throw self.fail("Cannot substitute $(dirname),no file/directory information available.")
        }
        throw self.fail(f"Unknown substitution $({command})")
    }

    pub fn lookup(self, name: str, scope: _Scope) -> any {
        let owner = scope.owner(name)
        if owner is not null {
            if owner.values.has(name) {
                let v = owner.values[name]
                if v is _Block {
                    throw self.fail(
                        f"Property '{name}' is a block and cannot be used in an expression"
                    )
                }
                return v
            }
            if owner.busy.contains(name) {
                throw self.fail(f"circular variable definition: {name}")
            }
            owner.busy.add(name)
            let raw = owner.lazy[name]
            var value: any = null
            try {
                value = _literal(self.eval_text(raw, owner.lazy_scope[name]))
            } catch e: XacroError {
                owner.busy.remove(name)
                throw e
            }
            owner.busy.remove(name)
            owner.set(name, value)
            return value
        }
        let builtin = builtin_symbol(name)
        if builtin is not null or name == "None" { return builtin }
        throw self.fail(f"name '{name}' is not defined")
    }

    fn expression(self, text: str, scope: _Scope) -> any {
        let source = if text.contains("$(") { self.eval_str(text, scope) } else { text }
        return evaluate(source, |name| self.lookup(name, scope))
    }

    #: Substitute `${...}` and `$(...)` in `text`; a text that is exactly one `${expr}` keeps the value's type.
    fn eval_text(self, text: str, scope: _Scope) -> any {
        if not text.contains("$") { return text }
        var pieces: list[any] = []
        var literal = StringBuilder()
        var i = 0
        let n = text.len()
        while i < n {
            let c = text[i]
            if c != "$" or i + 1 >= n {
                literal.push(c)
                i += 1
                continue
            }
            let next = text[i + 1]
            if next == "$" and i + 2 < n and (text[i + 2] == "{" or text[i + 2] == "(") {
                literal.push("$")
                i += 2
                continue
            }
            if next != "{" and next != "(" {
                literal.push(c)
                i += 1
                continue
            }
            let close = self.matching(text, i + 1)
            if literal.len() > 0 {
                pieces.push(literal.build())
                literal = StringBuilder()
            }
            let inner = text.slice(i + 2, close)
            if next == "{" {
                pieces.push([self.expression(inner, scope)])
            } else {
                pieces.push([self.substitution(inner, scope)])
            }
            i = close + 1
        }
        if literal.len() > 0 { pieces.push(literal.build()) }
        if pieces.len() == 1 and pieces[0] is list { return pieces[0][0] }
        let out = StringBuilder()
        for p in pieces {
            if p is list { out.push(to_text(p[0])) } else { out.push(p) }
        }
        return out.build()
    }

    fn matching(self, text: str, open_at: int) -> int {
        let open = text[open_at]
        let close = if open == "{" { "}" } else { ")" }
        var depth = 0
        var quote = ""
        var j = open_at
        while j < text.len() {
            let c = text[j]
            if quote != "" {
                if c == quote { quote = "" }
            } elif c == "'" or c == "\"" {
                quote = c
            } elif c == open {
                depth += 1
            } elif c == close {
                depth -= 1
                if depth == 0 { return j }
            }
            j += 1
        }
        throw self.fail(f"unterminated '{open}' in \"{text}\"")
    }

    fn eval_str(self, text: str, scope: _Scope) -> str {
        return to_text(self.eval_text(text, scope))
    }

    fn append_text(self, out: Element, text: str) -> void {
        if text == "" { return }
        if out.children.len() == 0 {
            out.text += text
        } else {
            out.children[out.children.len() - 1].tail += text
        }
    }

    fn children_into(self, src: Element, out: Element, scope: _Scope) -> void {
        self.append_text(out, self.eval_str(src.text, scope))
        for child in src.children {
            if child.name != "#comment" { self.node_into(child, out, scope) }
            if child.tail != "" { self.append_text(out, self.eval_str(child.tail, scope)) }
        }
    }

    fn node_into(self, node: Element, out: Element, scope: _Scope) -> void {
        try {
            if _is_xacro(node) {
                self.special(node, out, scope)
            } else {
                let made = Element(node.name)
                made.line = node.line
                made.column = node.column
                for key in node.attrs.keys() {
                    if key == "xmlns:xacro" { continue }
                    made.attrs[key] = self.eval_str(node.attrs[key], scope)
                }
                out.append(made)
                self.children_into(node, made, scope)
            }
        } catch e: XacroError {
            if e.line == 0 { throw XacroError(e.message, self.here(), node.line) }
            throw e
        }
    }

    fn attr(self, node: Element, key: str, scope: _Scope) -> str {
        let v = node.get(key)
        if v is null { throw self.fail(f"<{node.name}> is missing the '{key}' attribute", node) }
        return self.eval_str(v, scope)
    }

    fn special(self, node: Element, out: Element, scope: _Scope) -> void {
        let verb = node.local()
        if verb == "property" {
            self.define_property(node, scope)
        } elif verb == "macro" {
            let name = self.attr(node, "name", scope)
            scope.macros[name] = _Macro(
                name,
                node,
                _params_of(node.get("params") ?? ""),
                self.here()
            )
        } elif verb == "arg" {
            let name = self.attr(node, "name", scope)
            let given = node.get("default")
            if not self.args.has(name) and not self.arg_values.has(name) and given is not null {
                self.arg_values[name] = self.eval_str(given, scope)
            }
        } elif verb == "include" {
            self.include(node, out, scope)
        } elif verb == "if" or verb == "unless" {
            let text = self.attr(node, "value", scope)
            let value = _truth(self.eval_text(node.get("value") ?? "", scope), text)
            if value == (verb == "if") { self.children_into(node, out, scope) }
        } elif verb == "insert_block" {
            let name = self.attr(node, "name", scope)
            let owner = scope.owner(name)
            if owner is null or not owner.values.has(name) or not owner.values[name] is _Block {
                throw self.fail(f"Unknown block '{name}'", node)
            }
            let block: _Block = owner.values[name]
            if block.children_only {
                self.children_into(block.node, out, scope)
            } else {
                self.node_into(block.node, out, scope)
            }
        } elif verb == "element" {
            let name = self.attr(node, "xacro:name", scope)
            let made = Element(name)
            made.line = node.line
            for key in node.attrs.keys() {
                if key != "xacro:name" and key != "xmlns:xacro" {
                    made.attrs[key] = self.eval_str(node.attrs[key], scope)
                }
            }
            out.append(made)
            self.children_into(node, made, scope)
        } elif verb == "attribute" {
            let name = self.attr(node, "name", scope)
            out.attrs[name] = self.attr(node, "value", scope)
        } else {
            self.call_macro(node, out, scope)
        }
    }

    fn define_property(self, node: Element, scope: _Scope) -> void {
        let name = self.attr(node, "name", scope)
        var target = scope
        let where = node.get("scope")
        if where is not null {
            if where == "global" {
                target = scope.root()
            } elif where == "parent" {
                target = scope.parent ?? scope
            } elif where != "local" {
                throw self.fail(f"Invalid property scope '{where}'", node)
            }
        }
        let raw = node.get("value")
        if raw is null {
            target.set(name, _Block(node, true))
        } else {
            target.set_lazy(name, raw, scope)
        }
    }

    fn include(self, node: Element, out: Element, scope: _Scope) -> void {
        let filename = self.attr(node, "filename", scope).strip()
        let optional = _truth(self.eval_text(node.get("optional") ?? "false", scope), "optional")
        var path = filename
        if not Path(filename).is_absolute() {
            path = Path(_first_dir(self.here())).join(filename).to_str()
        }
        var found: list[str] = []
        if filename.contains("*") {
            let dir = Path(path).parent()
            for entry in dir.glob(Path(filename).name()) { found.push(entry.to_str()) }
            found.sort()
        } elif Path(path).exists() {
            found.push(path)
        }
        if found.len() == 0 {
            if optional { return }
            throw self.fail(f"Include file '{path}' not found", node)
        }
        for file in found { self.include_file(file, out, scope, node) }
    }

    fn include_file(self, file: str, out: Element, scope: _Scope, node: Element) -> void {
        let root = self.read(file)
        if self.files.len() > 50 { throw self.fail("includes nested too deeply", node) }
        self.files.push(file)
        try {
            self.children_into(root, out, scope)
        } catch e: XacroError {
            self.files.pop()
            throw e
        }
        self.files.pop()
    }

    fn read(self, file: str) -> Element {
        try {
            return parse_xml(read_file(file))
        } catch e: XmlError {
            throw XacroError(e.message, file, e.line)
        }
    }

    fn call_macro(self, node: Element, out: Element, caller: _Scope) -> void {
        let name = node.local()
        let macro = caller.macro_named(name) ?? (throw self.fail(f"unknown macro name: xacro:{name}", node))
        let scope = _Scope(caller)
        var blocks: list[Element] = node.children.filter(|c| c.name != "#comment")
        var next_block = 0
        var seen: set[str] = set()
        for spec in macro.params {
            var pname = spec
            var star = 0
            while pname.starts_with("*") {
                star += 1
                pname = pname.slice(1, pname.len())
            }
            if star > 0 {
                if next_block >= blocks.len() {
                    throw self.fail(
                        f"Not enough blocks for macro '{name}': parameter '{pname}' has none",
                        node
                    )
                }
                scope.set(pname, _Block(blocks[next_block], star == 2))
                next_block += 1
                continue
            }
            var default: str? = null
            let at = spec.find(":=")
            if at >= 0 {
                pname = spec.slice(0, at)
                default = spec.slice(at + 2, spec.len())
            }
            seen.add(pname)
            let given = node.get(pname)
            if given is not null {
                scope.set(pname, _literal(self.eval_text(given, caller)))
            } elif default is not null {
                scope.set(pname, self.default_value(pname, default, caller, node))
            } else {
                throw self.fail(f"Parameter '{pname}' missing for macro '{name}'", node)
            }
        }
        for key in node.attrs.keys() {
            if not seen.contains(key) and key != "xmlns:xacro" {
                throw self.fail(f"Invalid parameter \"{key}\" for macro '{name}'", node)
            }
        }
        if next_block < blocks.len() {
            throw self.fail(
                f"Unused block <{blocks[next_block].name}> in call of macro '{name}'",
                node
            )
        }
        self.files.push(macro.file)
        self.depth += 1
        if self.depth > 200 {
            self.depth = 0
            throw self.fail(f"macro recursion too deep in '{name}'", node)
        }
        try {
            self.children_into(macro.node, out, scope)
        } catch e: XacroError {
            self.files.pop()
            self.depth -= 1
            throw e
        }
        self.files.pop()
        self.depth -= 1
    }

    fn default_value(self, pname: str, default: str, caller: _Scope, node: Element) -> any {
        if default == "^" or default.starts_with("^|") {
            if caller.has(pname) { return self.lookup(pname, caller) }
            if default == "^" { throw self.fail(f"Undefined property to forward: {pname}", node) }
            return _literal(self.eval_text(default.slice(2, default.len()), caller))
        }
        return _literal(self.eval_text(default, caller))
    }

    #: Process the xacro document `root` (read from `file`) and return the resulting root element.
    pub fn process_element(self, root: Element, file: str = "") -> Element {
        self.arg_values = {}
        self.files = [file]
        self.depth = 0
        let scope = _Scope(null)
        let out = Element(root.name)
        out.line = root.line
        try {
            for key in root.attrs.keys() {
                if key != "xmlns:xacro" { out.attrs[key] = self.eval_str(root.attrs[key], scope) }
            }
            self.children_into(root, out, scope)
        } catch e: XacroError {
            if e.file == "" { throw XacroError(e.message, file, e.line) }
            throw e
        }
        return out
    }

    #: Process `text` as a xacro document; relative includes resolve against `base_dir`.
    pub fn process_string(self, text: str, base_dir: str = ".") -> str {
        let root = self.parse_text(text)
        let out = self.process_element(root, Path(base_dir).join("document.xacro").to_str())
        return render(out)
    }

    fn parse_text(self, text: str) -> Element {
        try {
            return parse_xml(text)
        } catch e: XmlError {
            throw XacroError(e.message, "", e.line)
        }
    }

    #: Process the xacro file at `path` into URDF text.
    pub fn process_file(self, path: str) -> str {
        let root = self.read(path)
        return render(self.process_element(root, path))
    }
}

fn _sorted_attrs(node: Element) -> void {
    var keys: list[str] = node.attrs.keys()
    keys.sort()
    var sorted_attrs: dict[str, str] = {}
    for k in keys { sorted_attrs[k] = node.attrs[k] }
    node.attrs = sorted_attrs
    for child in node.children { _sorted_attrs(child) }
}

#: Serialize a processed document as xacro does: an XML declaration, two-space indentation and attributes in alphabetical order.
pub fn render(root: Element) -> str {
    _sorted_attrs(root)
    return "<?xml version=\"1.0\" ?>\n" + to_string(root, 2) + "\n"
}
