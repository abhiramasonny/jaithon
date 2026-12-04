#: Parser for the OMG IDL subset rosidl generates and reads: `module`, `struct`, `typedef`, `const`,
#: `sequence<T>` and `sequence<T, N>`, `string<N>`, fixed arrays, scoped names, the integer and
#: floating point types, and the annotations `@default` (applied), `@verbatim`, `@key` and any other
#: (read and ignored). `#include` lines and comments are skipped.
#:
#: Structs inside `package::msg`, `package::srv` and `package::action` become messages; `X_Request`
#: with `X_Response` become a service and `X_Goal`, `X_Result` and `X_Feedback` an action, as the
#: files rosidl_adapter writes for `.srv` and `.action` are laid out.
from .model import IdlError, FieldType, Field, Constant, MessageDef, ServiceDef, ActionDef, InterfaceSet
from .model import ARRAY_NONE, ARRAY_FIXED, ARRAY_BOUNDED, ARRAY_UNBOUNDED
from .msg import parse_primitive, split_string_array, valid_name

let _BASICS = {
    "boolean": "bool",
    "octet": "byte",
    "char": "char",
    "float": "float32",
    "double": "float64",
    "short": "int16",
    "long": "int32",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
}

let _PUNCT = "{}()[]<>;,=@-+"

class Token {
    pub let kind: str
    pub let text: str
    pub let line: int

    fn init(self, kind: str, text: str, line: int) {
        self.kind = kind
        self.text = text
        self.line = line
    }
}

fn _is_ident_start(c: str) -> bool { return c.is_alpha() or c == "_" }

fn _is_ident_char(c: str) -> bool { return c.is_alnum() or c == "_" }

fn _tokenize(text: str, file: str) -> list[Token] {
    let cs = text.chars()
    let n = cs.len()
    var out: list[Token] = []
    var i = 0
    var line = 1
    var at_line_start = true
    while i < n {
        let c = cs[i]
        if c == "\n" {
            line += 1
            i += 1
            at_line_start = true
            continue
        }
        if c == " " or c == "\t" or c == "\r" {
            i += 1
            continue
        }
        if c == "#" and at_line_start {
            while i < n and cs[i] != "\n" { i += 1 }
            continue
        }
        at_line_start = false
        if c == "/" and i + 1 < n and cs[i + 1] == "/" {
            while i < n and cs[i] != "\n" { i += 1 }
            continue
        }
        if c == "/" and i + 1 < n and cs[i + 1] == "*" {
            let start = line
            i += 2
            while i + 1 < n and not (cs[i] == "*" and cs[i + 1] == "/") {
                if cs[i] == "\n" { line += 1 }
                i += 1
            }
            if i + 1 >= n { throw IdlError("unterminated comment", file, start) }
            i += 2
            continue
        }
        if _is_ident_start(c) {
            var word = ""
            while i < n and _is_ident_char(cs[i]) {
                word += cs[i]
                i += 1
            }
            out.push(Token("id", word, line))
            continue
        }
        if c.is_digit() or c == "." and i + 1 < n and cs[i + 1].is_digit() {
            var word = ""
            while i < n {
                let d = cs[i]
                let prev = if word.is_empty() { "" } else { word.slice(word.len() - 1) }
                let hex = word.starts_with("0x") or word.starts_with("0X")
                if d.is_alnum() or
                    d == "." or
                    (d == "+" or d == "-") and (prev == "e" or prev == "E") and not hex {
                    word += d
                    i += 1
                } else {
                    break
                }
            }
            out.push(Token("num", word, line))
            continue
        }
        if c == "\"" {
            let start = line
            var value = ""
            i += 1
            while i < n and cs[i] != "\"" {
                if cs[i] == "\\" and i + 1 < n {
                    let e = cs[i + 1]
                    if e == "n" {
                        value += "\n"
                    } elif e == "t" {
                        value += "\t"
                    } else {
                        value += e
                    }
                    i += 2
                    continue
                }
                if cs[i] == "\n" { throw IdlError("unterminated string literal", file, start) }
                value += cs[i]
                i += 1
            }
            if i >= n { throw IdlError("unterminated string literal", file, start) }
            i += 1
            out.push(Token("str", value, start))
            continue
        }
        if c == ":" and i + 1 < n and cs[i + 1] == ":" {
            out.push(Token("p", "::", line))
            i += 2
            continue
        }
        if _PUNCT.contains(c) {
            out.push(Token("p", c, line))
            i += 1
            continue
        }
        throw IdlError(f"unexpected character '{c}'", file, line)
    }
    out.push(Token("eof", "", line))
    return out
}

class Annotation {
    pub let name: str
    pub let args: dict[str, str]

    fn init(self, name: str, args: dict[str, str]) {
        self.name = name
        self.args = args
    }
}

class Parser {
    var tokens: list[Token]
    var pos: int
    let file: str
    let set: InterfaceSet
    var typedefs: dict[str, FieldType]
    var constants: dict[str, list[Constant]]
    var structs: list[MessageDef]

    fn init(self, text: str, file: str, set: InterfaceSet) {
        self.tokens = _tokenize(text, file)
        self.pos = 0
        self.file = file
        self.set = set
        self.typedefs = {}
        self.constants = {}
        self.structs = []
    }

    pub fn peek(self) -> Token { return self.tokens[self.pos] }

    fn next(self) -> Token {
        let t = self.tokens[self.pos]
        if t.kind != "eof" { self.pos += 1 }
        return t
    }

    fn fail(self, message: str, token: Token) -> IdlError {
        return IdlError(message, self.file, token.line)
    }

    fn accept(self, text: str) -> bool {
        let t = self.peek()
        if t.kind != "str" and t.text == text and t.kind != "eof" {
            self.pos += 1
            return true
        }
        return false
    }

    fn expect(self, text: str) -> Token {
        let t = self.peek()
        if t.kind == "str" or t.text != text {
            let shown = if t.kind == "eof" { "end of file" } else { f"'{t.text}'" }
            throw self.fail(f"expected '{text}', found {shown}", t)
        }
        self.pos += 1
        return t
    }

    fn ident(self, what: str) -> Token {
        let t = self.peek()
        if t.kind != "id" {
            let shown = if t.kind == "eof" { "end of file" } else { f"'{t.text}'" }
            throw self.fail(f"expected {what}, found {shown}", t)
        }
        self.pos += 1
        return t
    }

    fn literal(self) -> str {
        var sign = ""
        if self.peek().kind == "p" and (self.peek().text == "-" or self.peek().text == "+") {
            sign = self.next().text
        }
        let t = self.next()
        if t.kind == "str" {
            var text = t.text
            while self.peek().kind == "str" { text += self.next().text }
            return "\"" + text.replace("\"", "\\\"") + "\""
        }
        if t.kind == "num" or t.kind == "id" { return sign + t.text }
        throw self.fail(f"expected a literal, found '{t.text}'", t)
    }

    fn annotation(self) -> Annotation {
        self.expect("@")
        var name = self.ident("an annotation name").text
        while self.accept("::") { name += "::" + self.ident("a name").text }
        var args: dict[str, str] = {}
        if self.accept("(") {
            var position = 0
            while not self.accept(")") {
                let t = self.peek()
                if t.kind == "eof" { throw self.fail("unterminated annotation", t) }
                if t.kind == "id" and
                    self.tokens[self.pos + 1].text == "=" and
                    self.tokens[self.pos + 1].kind == "p" {
                    self.pos += 2
                    args[t.text] = self.literal()
                } else {
                    args[f"#{position}"] = self.literal()
                    position += 1
                }
                self.accept(",")
            }
        }
        return Annotation(name, args)
    }

    fn number(self) -> int {
        let t = self.next()
        let value = if t.kind == "num" { t.text.to_int() } else { null }
        if value == null or (value ?? 0) <= 0 {
            throw self.fail(f"expected a positive integer, found '{t.text}'", t)
        }
        return value ?? 0
    }

    fn scoped(self, first: Token) -> list[str] {
        var parts = [first.text]
        while self.accept("::") { parts.push(self.ident("a name").text) }
        return parts
    }

    fn parse_type(self, path: list[str]) -> FieldType {
        let t = self.ident("a type")
        if t.text == "sequence" {
            self.expect("<")
            let element = self.parse_type(path)
            var bound = 0
            if self.accept(",") { bound = self.number() }
            self.expect(">")
            if element.array != ARRAY_NONE {
                throw self.fail("a sequence of arrays is not supported", t)
            }
            if bound > 0 { return element.with_array(ARRAY_BOUNDED, bound) }
            return element.with_array(ARRAY_UNBOUNDED, 0)
        }
        if t.text == "string" or t.text == "wstring" {
            var bound = 0
            if self.accept("<") {
                bound = self.number()
                self.expect(">")
            }
            return FieldType(base: t.text, string_bound: bound)
        }
        if t.text == "unsigned" {
            let k = self.ident("short or long")
            if k.text == "short" { return FieldType(base: "uint16") }
            if k.text == "long" {
                if self.peek().text == "long" {
                    self.pos += 1
                    return FieldType(base: "uint64")
                }
                return FieldType(base: "uint32")
            }
            throw self.fail(f"unexpected '{k.text}' after unsigned", k)
        }
        if t.text == "long" {
            if self.peek().text == "long" {
                self.pos += 1
                return FieldType(base: "int64")
            }
            if self.peek().text == "double" { throw self.fail("long double is not supported", t) }
            return FieldType(base: "int32")
        }
        if _BASICS.has(t.text) { return FieldType(base: _BASICS[t.text]) }
        if t.text == "wchar" { throw self.fail("wchar is not supported", t) }
        let parts = self.scoped(t)
        if parts.len() == 1 and self.typedefs.has(parts[0]) { return self.typedefs[parts[0]] }
        if parts.len() == 3 { return FieldType(package: parts[0], kind: parts[1], name: parts[2]) }
        if parts.len() == 1 and path.len() >= 2 {
            return FieldType(package: path[0], kind: path[1], name: parts[0])
        }
        throw self.fail(f"cannot resolve type {'::'.join(parts)}", t)
    }

    fn dims(self, base: FieldType, name: Token) -> FieldType {
        var out = base
        var count = 0
        while self.accept("[") {
            let size = self.number()
            self.expect("]")
            count += 1
            if count > 1 or base.array != ARRAY_NONE {
                throw self.fail(f"{name.text}: multi-dimensional arrays are not supported", name)
            }
            out = base.with_array(ARRAY_FIXED, size)
        }
        return out
    }

    fn default_for(self, ft: FieldType, raw: str, line: int) -> any {
        if ft.is_nested() {
            throw IdlError(f"default values for {ft} fields are not supported", self.file, line)
        }
        if ft.array == ARRAY_NONE {
            return parse_primitive(ft.base, ft.string_bound, raw, self.file, line)
        }
        var inner = raw
        if inner.starts_with("\"") and inner.ends_with("\"") {
            inner = inner.slice(1, inner.len() - 1).replace("\\\"", "\"")
        }
        inner = inner.strip()
        if inner.starts_with("(") and inner.ends_with(")") or
            inner.starts_with("[") and inner.ends_with("]") {
            inner = inner.slice(1, inner.len() - 1).strip()
        }
        if inner.ends_with(",") { inner = inner.slice(0, inner.len() - 1) }
        var pieces: list[str] = []
        if ft.is_string() {
            pieces = split_string_array(inner, self.file, line)
        } elif not inner.is_empty() {
            pieces = inner.split(",")
        }
        var values: list[any] = []
        for piece in pieces {
            values.push(parse_primitive(ft.base, ft.string_bound, piece.strip(), self.file, line))
        }
        return values
    }

    fn member(self, path: list[str], seen: dict[str, bool]) -> Field {
        var notes: list[Annotation] = []
        while self.peek().text == "@" and self.peek().kind == "p" { notes.push(self.annotation()) }
        let start = self.peek()
        let base = self.parse_type(path)
        let name = self.ident("a member name")
        let ft = self.dims(base, name)
        self.expect(";")
        if not valid_name(name.text) and name.text != "structure_needs_at_least_one_member" {
            throw self.fail(f"'{name.text}' is an invalid field name", name)
        }
        if seen.has(name.text) { throw self.fail(f"duplicate field name '{name.text}'", name) }
        seen[name.text] = true
        var default: any = null
        for note in notes {
            if note.name == "default" and note.args.has("value") {
                default = self.default_for(ft, note.args["value"], start.line)
            }
        }
        return Field(name.text, ft, default, start.line)
    }

    fn struct_def(self, path: list[str]) -> void {
        let name = self.ident("a struct name")
        self.expect("{")
        var fields: list[Field] = []
        var seen: dict[str, bool] = {}
        while not self.accept("}") {
            if self.peek().kind == "eof" {
                throw self.fail(f"struct {name.text} is not closed", name)
            }
            fields.push(self.member(path, seen))
        }
        self.expect(";")
        if path.len() != 2 or not ["msg", "srv", "action"].contains(path[1]) {
            throw self.fail(
                f"struct {name.text} must be inside a package::msg, package::srv or package::action module",
                name
            )
        }
        if fields.len() == 1 and fields[0].name == "structure_needs_at_least_one_member" {
            fields = []
        }
        self.structs.push(MessageDef(path[0], path[1], name.text, fields, [], self.file))
    }

    fn const_def(self, path: list[str]) -> void {
        let ft = self.parse_type(path)
        let name = self.ident("a constant name")
        self.expect("=")
        let raw = self.literal()
        self.expect(";")
        if ft.array != ARRAY_NONE or ft.is_nested() {
            throw self.fail(f"constant {name.text} must have a primitive type", name)
        }
        if path.len() != 3 or not path[2].ends_with("_Constants") {
            throw self.fail(
                f"constant {name.text} must be inside a <Struct>_Constants module",
                name
            )
        }
        let owner = f"{path[0]}/{path[1]}/" + path[2].slice(0, path[2].len() - 10)
        if not self.constants.has(owner) { self.constants[owner] = [] }
        self.constants[owner].push(
            Constant(
                ft.base,
                name.text,
                parse_primitive(ft.base, ft.string_bound, raw, self.file, name.line),
                name.line
            )
        )
    }

    pub fn definitions(self, path: list[str]) -> void {
        while true {
            let t = self.peek()
            if t.kind == "eof" or t.kind == "p" and t.text == "}" { return }
            while self.peek().text == "@" and self.peek().kind == "p" { self.annotation() }
            let word = self.ident("module, struct, typedef or const")
            if word.text == "module" {
                let name = self.ident("a module name")
                self.expect("{")
                self.definitions(path + [name.text])
                self.expect("}")
                self.expect(";")
            } elif word.text == "struct" {
                self.struct_def(path)
            } elif word.text == "typedef" {
                let base = self.parse_type(path)
                let name = self.ident("a typedef name")
                self.typedefs[name.text] = self.dims(base, name)
                self.expect(";")
            } elif word.text == "const" {
                self.const_def(path)
            } else {
                throw self.fail(
                    f"expected module, struct, typedef or const, found '{word.text}'",
                    word
                )
            }
        }
    }

    pub fn finish(self) -> void {
        var by_name: dict[str, MessageDef] = {}
        for s in self.structs {
            let key = s.full_name()
            let attached = if self.constants.has(key) { self.constants[key] } else { [] }
            by_name[key] = MessageDef(s.package, s.kind, s.name, s.fields, attached, s.file)
        }
        var used: dict[str, bool] = {}
        for key in by_name.keys() {
            let m = by_name[key]
            if m.kind == "srv" and m.name.ends_with("_Request") {
                let base = m.name.slice(0, m.name.len() - 8)
                let response = f"{m.package}/srv/{base}_Response"
                if by_name.has(response) {
                    self.set.add_service(ServiceDef(m.package, base, m, by_name[response]))
                    used[key] = true
                    used[response] = true
                }
            } elif m.kind == "action" and m.name.ends_with("_Goal") {
                let base = m.name.slice(0, m.name.len() - 5)
                let result = f"{m.package}/action/{base}_Result"
                let feedback = f"{m.package}/action/{base}_Feedback"
                if by_name.has(result) and by_name.has(feedback) {
                    self.set.add_action(
                        ActionDef(m.package, base, m, by_name[result], by_name[feedback])
                    )
                    used[key] = true
                    used[result] = true
                    used[feedback] = true
                }
            }
        }
        for key in by_name.keys() {
            if not used.has(key) and by_name[key].kind == "msg" {
                self.set.add_message(by_name[key])
            }
        }
    }
}

#: Parse `text` (the contents of `file`) and add the messages, services and actions it defines to `into`.
pub fn parse_idl_into(text: str, into: InterfaceSet, file: str = "<string>") -> void {
    let parser = Parser(text, file, into)
    parser.definitions([])
    let t = parser.peek()
    if t.kind != "eof" { throw IdlError(f"unexpected '{t.text}'", file, t.line) }
    parser.finish()
}

#: Parse `text` into a fresh `InterfaceSet`.
pub fn parse_idl(text: str, file: str = "<string>") -> InterfaceSet {
    let set = InterfaceSet()
    parse_idl_into(text, set, file)
    return set
}
