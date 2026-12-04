#: A small YAML reader for ROS parameter files: block mappings and sequences, flow `[...]` and
#: `{...}`, plain and quoted scalars, comments. Anchors, tags and multi-line scalars are rejected.

#: A YAML document that this reader cannot read, with its file and line.
pub class YamlError extends ValueError {
    pub fn init(self, message: str) { super(message) }
}

class _Line {
    pub let indent: int
    pub let text: str
    pub let number: int

    pub fn init(self, indent: int, text: str, number: int) {
        self.indent = indent
        self.text = text
        self.number = number
    }
}

fn _strip_comment(text: str) -> str {
    var quote = ""
    var i = 0
    while i < text.len() {
        let c = text[i]
        if quote != "" {
            if c == "\\" and quote == "\"" {
                i += 2
                continue
            }
            if c == quote { quote = "" }
        } elif c == "\"" or c == "'" {
            quote = c
        } elif c == "#" and (i == 0 or text[i - 1] == " " or text[i - 1] == "\t") {
            return text.slice(0, i)
        }
        i += 1
    }
    return text
}

#: Read a scalar the way the ROS YAML parameter parser does: booleans (`true`, `yes`, `on` and
#: their negatives in any common case), integers, floats (`.inf`, `.nan` too), `~`/`null`, quoted
#: strings, otherwise a plain string.
pub fn yaml_scalar(text: str) -> any {
    let t = text.strip()
    if t.len() >= 2 and t[0] == "\"" and t[t.len() - 1] == "\"" {
        return _unescape(t.slice(1, t.len() - 1))
    }
    if t.len() >= 2 and t[0] == "'" and t[t.len() - 1] == "'" {
        return t.slice(1, t.len() - 1).replace("''", "'")
    }
    let lower = t.lower()
    if lower == "~" or lower == "null" or t == "" { return null }
    if lower == "true" or lower == "yes" or lower == "on" { return true }
    if lower == "false" or lower == "no" or lower == "off" { return false }
    if lower == ".inf" or lower == "+.inf" { return 1e308 * 10.0 }
    if lower == "-.inf" { return -1e308 * 10.0 }
    if lower == ".nan" { return 0.0 * (1e308 * 10.0) }
    let digits = t.replace("_", "")
    let i = digits.to_int()
    if i != null and not digits.contains(".") { return i }
    if _looks_numeric(digits) {
        let f = digits.to_float()
        if f != null { return f }
    }
    return t
}

fn _looks_numeric(t: str) -> bool {
    if t.len() == 0 { return false }
    for c in t {
        let ok = c >= "0" and c <= "9" or c == "." or c == "e" or c == "E" or c == "-" or c == "+"
        if not ok { return false }
    }
    return true
}

fn _unescape(s: str) -> str {
    if not s.contains("\\") { return s }
    var out = ""
    var i = 0
    while i < s.len() {
        let c = s[i]
        if c == "\\" and i + 1 < s.len() {
            let n = s[i + 1]
            if n == "n" {
                out += "\n"
            } elif n == "t" {
                out += "\t"
            } else {
                out += n
            }
            i += 2
            continue
        }
        out += c
        i += 1
    }
    return out
}

class _Flow {
    pub let text: str
    pub let where: str
    pub var pos: int

    pub fn init(self, text: str, where: str) {
        self.text = text
        self.where = where
        self.pos = 0
    }

    pub fn fail(self, why: str) -> void { throw YamlError(f"{self.where}: {why} in '{self.text}'") }

    pub fn skip(self) -> void {
        while self.pos < self.text.len() and
            (self.text[self.pos] == " " or self.text[self.pos] == "\t") {
            self.pos += 1
        }
    }

    pub fn peek(self) -> str {
        self.skip()
        if self.pos >= self.text.len() { return "" }
        return self.text[self.pos]
    }

    pub fn value(self) -> any {
        let c = self.peek()
        if c == "[" {
            self.pos += 1
            var out: list[any] = []
            if self.peek() == "]" {
                self.pos += 1
                return out
            }
            loop {
                out.push(self.value())
                let d = self.peek()
                self.pos += 1
                if d == "]" { return out }
                if d != "," { self.fail("expected ',' or ']'") }
            }
        }
        if c == "{" {
            self.pos += 1
            var out: dict[str, any] = {}
            if self.peek() == "}" {
                self.pos += 1
                return out
            }
            loop {
                let k = self.scalar_text(":")
                if self.peek() != ":" { self.fail("expected ':' in a flow mapping") }
                self.pos += 1
                out[str(yaml_scalar(k))] = self.value()
                let d = self.peek()
                self.pos += 1
                if d == "}" { return out }
                if d != "," { self.fail("expected ',' or '}'") }
            }
        }
        return yaml_scalar(self.scalar_text(""))
    }

    pub fn scalar_text(self, stop: str) -> str {
        self.skip()
        let start = self.pos
        if self.pos < self.text.len() and
            (self.text[self.pos] == "\"" or self.text[self.pos] == "'") {
            let q = self.text[self.pos]
            self.pos += 1
            while self.pos < self.text.len() and self.text[self.pos] != q {
                if self.text[self.pos] == "\\" and q == "\"" { self.pos += 1 }
                self.pos += 1
            }
            if self.pos >= self.text.len() { self.fail("unterminated quoted string") }
            self.pos += 1
            return self.text.slice(start, self.pos)
        }
        while self.pos < self.text.len() {
            let c = self.text[self.pos]
            if c == "," or c == "]" or c == "}" or stop != "" and c == stop { break }
            self.pos += 1
        }
        return self.text.slice(start, self.pos).strip()
    }
}

fn _inline(text: str, where: str) -> any {
    let t = text.strip()
    if t.starts_with("&") or t.starts_with("*") or t.starts_with("!") {
        throw YamlError(f"{where}: anchors, aliases and tags are not supported in parameter files")
    }
    if t == "|" or t == ">" or t.starts_with("|") or t.starts_with(">") {
        throw YamlError(
            f"{where}: multi-line block scalars are not supported in parameter files; use a quoted string"
        )
    }
    if t.starts_with("[") or t.starts_with("{") {
        let f = _Flow(t, where)
        let v = f.value()
        f.skip()
        if f.pos < t.len() { f.fail("unexpected text after the closing bracket") }
        return v
    }
    return yaml_scalar(t)
}

fn _key_split(text: str) -> (str, str)? {
    var quote = ""
    var i = 0
    while i < text.len() {
        let c = text[i]
        if quote != "" {
            if c == quote { quote = "" }
        } elif c == "\"" or c == "'" {
            quote = c
        } elif c == ":" and (i + 1 == text.len() or text[i + 1] == " " or text[i + 1] == "\t") {
            return (text.slice(0, i).strip(), text.slice(i + 1, text.len()).strip())
        } elif c == "[" or c == "{" {
            return null
        }
        i += 1
    }
    return null
}

class _Reader {
    pub let lines: list[_Line]
    pub let source: str
    pub var i: int

    pub fn init(self, lines: list[_Line], source: str) {
        self.lines = lines
        self.source = source
        self.i = 0
    }

    pub fn where(self, line: _Line) -> str { return f"{self.source}:{line.number}" }

    pub fn block(self, indent: int) -> any {
        let first = self.lines[self.i]
        if first.text == "-" or first.text.starts_with("- ") { return self.sequence(indent) }
        return self.mapping(indent)
    }

    pub fn sequence(self, indent: int) -> list[any] {
        var out: list[any] = []
        while self.i < self.lines.len() {
            let line = self.lines[self.i]
            if line.indent != indent or not (line.text == "-" or line.text.starts_with("- ")) {
                break
            }
            let rest = if line.text == "-" {
                ""
            } else {
                line.text.slice(2, line.text.len()).strip()
            }
            self.i += 1
            if rest == "" {
                if self.i < self.lines.len() and self.lines[self.i].indent > indent {
                    out.push(self.block(self.lines[self.i].indent))
                } else {
                    out.push(null)
                }
            } elif _key_split(rest) != null {
                throw YamlError(
                    f"{self.where(line)}: mappings inside sequences are not supported in parameter files"
                )
            } else {
                out.push(_inline(rest, self.where(line)))
            }
        }
        if self.i < self.lines.len() and self.lines[self.i].indent > indent {
            throw YamlError(f"{self.where(self.lines[self.i])}: unexpected indentation")
        }
        return out
    }

    pub fn mapping(self, indent: int) -> dict[str, any] {
        var out: dict[str, any] = {}
        while self.i < self.lines.len() {
            let line = self.lines[self.i]
            if line.indent < indent { break }
            if line.indent > indent {
                throw YamlError(f"{self.where(line)}: unexpected indentation")
            }
            let kv = _key_split(line.text)
            if kv == null {
                throw YamlError(f"{self.where(line)}: expected 'key: value', got '{line.text}'")
            }
            let (raw_key, rest) = kv
            let key = str(yaml_scalar(raw_key))
            if out.has(key) { throw YamlError(f"{self.where(line)}: duplicate key '{key}'") }
            self.i += 1
            if rest != "" {
                out[key] = _inline(rest, self.where(line))
                continue
            }
            if self.i < self.lines.len() {
                let next = self.lines[self.i]
                if next.indent > indent {
                    out[key] = self.block(next.indent)
                    continue
                }
                if next.indent == indent and (next.text == "-" or next.text.starts_with("- ")) {
                    out[key] = self.sequence(indent)
                    continue
                }
            }
            out[key] = null
        }
        return out
    }
}

#: Parse YAML `text` (one document) into dicts, lists and scalars. `source` names the text in errors.
pub fn parse_yaml(text: str, source: str = "<yaml>") -> any {
    var lines: list[_Line] = []
    var number = 0
    for raw in text.replace("\r\n", "\n").split("\n") {
        number += 1
        let body = _strip_comment(raw)
        if body.strip() == "" or body.strip() == "---" or body.strip() == "..." { continue }
        if body.contains("\t") and
            body.strip().len() > 0 and
            body.slice(0, body.len() - body.lstrip().len()).contains("\t") {
            throw YamlError(f"{source}:{number}: tabs cannot indent YAML")
        }
        let content = body.lstrip()
        lines.push(_Line(body.len() - content.len(), content.rstrip(), number))
    }
    if lines.len() == 0 { return null }
    let r = _Reader(lines, source)
    let first = lines[0]
    if _key_split(first.text) == null and not (first.text == "-" or first.text.starts_with("- ")) {
        if lines.len() > 1 {
            throw YamlError(
                f"{source}:{lines[1].number}: unexpected content after a scalar document"
            )
        }
        return _inline(first.text, f"{source}:{first.number}")
    }
    let v = r.block(first.indent)
    if r.i < lines.len() { throw YamlError(f"{r.where(lines[r.i])}: unexpected indentation") }
    return v
}

fn _dump_scalar(v: any) -> str {
    if v == null { return "~" }
    if v is bool { return if v { "true" } else { "false" } }
    if v is int or v is float { return str(v) }
    if v is bytes { return "[" + ", ".join(list(v).map(|b| str(b))) + "]" }
    if v is list { return "[" + ", ".join(v.map(|x| _dump_scalar(x))) + "]" }
    let s: str = v
    let plain = yaml_scalar(s)
    if plain is str and
        plain == s and
        not s.contains(": ") and
        not s.contains(" #") and
        not s.starts_with("[") and
        not s.starts_with("{") and
        not s.starts_with("-") {
        return s
    }
    return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\""
}

#: Write nested dicts, lists and scalars as block YAML (flow lists), readable by `parse_yaml`.
pub fn dump_yaml(value: any, indent: int = 0) -> str {
    let pad = " " * indent
    if value is dict {
        var out = ""
        for (k, v) in value.items() {
            if v is dict and v.len() > 0 {
                out += f"{pad}{k}:\n" + dump_yaml(v, indent + 2)
            } else {
                out += f"{pad}{k}: {_dump_scalar(v)}\n"
            }
        }
        return out
    }
    return pad + _dump_scalar(value) + "\n"
}
