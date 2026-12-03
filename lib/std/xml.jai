#: Read and write XML with entities, CDATA, comments, prefixed names and line and column on every node and error.
#: Text is in `Element.text` (before the first child) and `Element.tail` (after the element), as in ElementTree.
from std.io import read_file
from std.str import StringBuilder, repeat

#: A malformed document, with the 1-based `line` and `column` of the fault.
pub class XmlError extends ValueError {
    pub var line: int
    pub var column: int

    fn init(self, message: str, line: int, column: int) {
        super(message)
        self.line = line
        self.column = column
    }
}

fn _is_space(ch: str) -> bool {
    return ch == " " or ch == "\n" or ch == "\t" or ch == "\r"
}

#: One element with its attributes, children and text.
pub class Element {
    #: The tag name including any prefix.
    pub var name: str
    #: The attributes in written order.
    pub var attrs: dict[str, str]
    #: The child elements (and comments, when kept, named `#comment`).
    pub var children: list[Element]
    #: The text before the first child.
    pub var text: str
    #: The text between this element's end and the next sibling or the parent's end.
    pub var tail: str
    #: The 1-based line of the opening `<`.
    pub var line: int
    #: The 1-based column of the opening `<`.
    pub var column: int
    #: The element holding this one, or null at the root.
    pub var parent: Element?

    pub fn init(self, name: str, attrs: dict[str, str]? = null, text: str = "") {
        self.name = name
        self.attrs = attrs ?? {}
        self.children = []
        self.text = text
        self.tail = ""
        self.line = 0
        self.column = 0
        self.parent = null
    }

    #: The part of the name before the colon, or "".
    pub fn prefix(self) -> str {
        let at = self.name.find(":")
        if at < 0 { return "" }
        return self.name.slice(0, at)
    }

    #: The part of the name after the colon.
    pub fn local(self) -> str {
        let at = self.name.find(":")
        if at < 0 { return self.name }
        return self.name.slice(at + 1, self.name.len())
    }

    #: The namespace URI this element's prefix is bound to by the nearest `xmlns` attribute, or null.
    pub fn namespace(self) -> str? {
        let key = if self.prefix() == "" { "xmlns" } else { "xmlns:" + self.prefix() }
        var node: Element? = self
        while node is not null {
            let here = node
            if here.attrs.has(key) { return here.attrs[key] }
            node = here.parent
        }
        return null
    }

    #: Whether the attribute `key` is present.
    pub fn has(self, key: str) -> bool { return self.attrs.has(key) }

    #: The attribute `key`, or `fallback` when absent.
    pub fn get(self, key: str, fallback: str? = null) -> str? {
        if self.attrs.has(key) { return self.attrs[key] }
        return fallback
    }

    #: Set the attribute `key`.
    pub fn set(self, key: str, value: str) -> void { self.attrs[key] = value }

    #: Append `child`, making this its parent.
    pub fn append(self, child: Element) -> void {
        child.parent = self
        self.children.push(child)
    }

    #: The first child named `name`, or null.
    pub fn find(self, name: str) -> Element? {
        for child in self.children {
            if child.name == name { return child }
        }
        return null
    }

    #: Every child named `name`.
    pub fn find_all(self, name: str) -> list[Element] {
        var out: list[Element] = []
        for child in self.children {
            if child.name == name { out.push(child) }
        }
        return out
    }

    #: This element and every descendant in document order, optionally only those named `name`.
    pub fn iter(self, name: str? = null) -> list[Element] {
        var out: list[Element] = []
        var stack: list[Element] = [self]
        while stack.len() > 0 {
            let node = stack.pop()
            if name is null or node.name == name { out.push(node) }
            var i = node.children.len() - 1
            while i >= 0 {
                stack.push(node.children[i])
                i -= 1
            }
        }
        return out
    }

    #: All the text inside this element, children included.
    pub fn text_content(self) -> str {
        let out = StringBuilder()
        out.push(self.text)
        for child in self.children {
            out.push(child.text_content())
            out.push(child.tail)
        }
        return out.build()
    }

    #: A deep copy, detached from any parent.
    pub fn copy(self) -> Element {
        let out = Element(self.name, dict(self.attrs), self.text)
        out.tail = self.tail
        out.line = self.line
        out.column = self.column
        for child in self.children { out.append(child.copy()) }
        return out
    }

    fn __repr__(self) -> str { return f"<Element {self.name} line {self.line}>" }
}

#: `text` with `& < >` escaped for element content.
pub fn escape_text(text: str) -> str {
    if not (text.contains("&") or text.contains("<") or text.contains(">")) { return text }
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
}

#: `text` with `& < > "` and line breaks escaped for a double-quoted attribute value.
pub fn escape_attr(text: str) -> str {
    return escape_text(text).replace("\"", "&quot;").replace("\n", "&#10;").replace("\t", "&#9;").replace(
        "\r",
        "&#13;"
    )
}

fn _write(node: Element, out: StringBuilder, indent: int, depth: int) -> void {
    let pad = if indent > 0 { repeat(" ", indent * depth) } else { "" }
    if node.name == "#comment" {
        out.push(f"{pad}<!--{node.text}-->")
        return
    }
    out.push(f"{pad}<{node.name}")
    for key in node.attrs.keys() { out.push(f" {key}=\"{escape_attr(node.attrs[key])}\"") }
    let inner = node.text.strip()
    if node.children.len() == 0 and inner == "" {
        out.push("/>")
        return
    }
    out.push(">")
    if node.children.len() == 0 {
        out.push(escape_text(node.text))
        out.push(f"</{node.name}>")
        return
    }
    if inner != "" { out.push(escape_text(node.text)) }
    for child in node.children {
        if indent > 0 { out.push("\n") }
        _write(child, out, indent, depth + 1)
        let tail = child.tail.strip()
        if tail != "" { out.push(escape_text(child.tail)) }
    }
    if indent > 0 { out.push(f"\n{pad}") }
    out.push(f"</{node.name}>")
}

#: Serialize `root` as XML text, indented by `indent` spaces per level (0 for one line).
pub fn to_string(root: Element, indent: int = 2, declaration: bool = false) -> str {
    let out = StringBuilder()
    if declaration { out.push("<?xml version=\"1.0\"?>\n") }
    _write(root, out, indent, 0)
    return out.build()
}

class _Reader {
    let text: str
    let length: int
    let keep_comments: bool
    var line: int
    var line_at: int
    var line_start: int
    var good_names: set[str]

    fn init(self, text: str, keep_comments: bool) {
        self.text = text
        self.length = text.len()
        self.keep_comments = keep_comments
        self.line = 1
        self.line_at = 0
        self.line_start = 0
        self.good_names = set()
    }

    fn check_name(self, name: str, pos: int) -> void {
        if self.good_names.contains(name) { return }
        let core = name.replace("_", "").replace(":", "").replace("-", "").replace(".", "")
        let first = name[0]
        if core == "" or
            not core.is_alnum() or
            first >= "0" and first <= "9" or
            first == "-" or
            first == "." {
            throw self.fail(f"`{name}` is not a valid XML name", pos)
        }
        self.good_names.add(name)
    }

    fn line_of(self, pos: int) -> int {
        if pos >= self.line_at {
            let breaks = self.text.count("\n", self.line_at, pos)
            if breaks > 0 { self.line_start = self.text.rfind("\n", self.line_at, pos) + 1 }
            self.line += breaks
            self.line_at = pos
            return self.line
        }
        return 1 + self.text.count("\n", 0, pos)
    }

    fn column_of(self, pos: int) -> int {
        if pos >= self.line_at { return pos - self.line_start + 1 }
        return pos - self.text.rfind("\n", 0, pos)
    }

    fn fail(self, message: str, pos: int) -> XmlError {
        let line = self.line_of(pos)
        let column = self.column_of(pos)
        var start = pos - column + 1
        var stop = self.text.find("\n", pos)
        if stop < 0 { stop = self.length }
        var source = self.text.slice(start, stop).replace("\t", " ")
        var caret = column - 1
        if source.len() > 100 {
            let lo = max(0, caret - 40)
            source = source.slice(lo, min(source.len(), lo + 100))
            caret -= lo
        }
        let number = str(line)
        let gutter = repeat(" ", number.len())
        return XmlError(
            f"invalid XML at line {line}, column {column}: {message}\n{gutter} |\n{number} | {source}\n{gutter} | {repeat(" ", caret)}^",
            line,
            column
        )
    }

    fn decode(self, raw: str, pos: int) -> str {
        if not raw.contains("&") { return raw }
        let out = StringBuilder()
        var i = 0
        let n = raw.len()
        while i < n {
            let amp = raw.find("&", i)
            if amp < 0 {
                out.push(raw.slice(i, n))
                break
            }
            out.push(raw.slice(i, amp))
            let semi = raw.find(";", amp)
            if semi < 0 or semi - amp > 12 {
                throw self.fail("unterminated entity reference", pos + amp)
            }
            let name = raw.slice(amp + 1, semi)
            if name == "lt" {
                out.push("<")
            } elif name == "gt" {
                out.push(">")
            } elif name == "amp" {
                out.push("&")
            } elif name == "quot" {
                out.push("\"")
            } elif name == "apos" {
                out.push("'")
            } elif name.starts_with("#") {
                var code: int? = null
                if name.starts_with("#x") or name.starts_with("#X") {
                    code = _hex(name.slice(2, name.len()))
                } else {
                    code = name.slice(1, name.len()).to_int()
                }
                if code is null or code <= 0 or code > 1114111 {
                    throw self.fail(f"invalid character reference &{name};", pos + amp)
                }
                out.push(chr(code))
            } else {
                throw self.fail(f"undefined entity &{name};", pos + amp)
            }
            i = semi + 1
        }
        return out.build()
    }

    fn tag_end(self, start: int) -> int {
        var gt = self.text.find(">", start)
        if gt < 0 { throw self.fail("unterminated tag", start) }
        let body = self.text.slice(start, gt)
        if body.count("\"") % 2 == 0 and body.count("'") % 2 == 0 { return gt }
        var quote = ""
        var i = start
        while i < self.length {
            let ch = self.text[i]
            if quote != "" {
                if ch == quote { quote = "" }
            } elif ch == "\"" or ch == "'" {
                quote = ch
            } elif ch == ">" {
                return i
            }
            i += 1
        }
        throw self.fail("unterminated tag", start)
    }

    fn attributes(self, body: str, base: int, node: Element) -> void {
        var i = 0
        let n = body.len()
        while true {
            while i < n and _is_space(body[i]) { i += 1 }
            if i >= n { return }
            let eq = body.find("=", i)
            if eq < 0 { throw self.fail("attribute without a value", base + i) }
            let key = body.slice(i, eq).strip()
            if key == "" or key.contains(" ") or key.contains("\n") or key.contains("\t") {
                throw self.fail(f"attribute `{key}` has no value", base + i)
            }
            self.check_name(key, base + i)
            var v = eq + 1
            while v < n and _is_space(body[v]) { v += 1 }
            if v >= n or body[v] != "\"" and body[v] != "'" {
                throw self.fail(f"the value of attribute `{key}` is not quoted", base + v)
            }
            let end = body.find(body[v], v + 1)
            if end < 0 { throw self.fail(f"unterminated value of attribute `{key}`", base + v) }
            if node.attrs.has(key) { throw self.fail(f"duplicate attribute `{key}`", base + i) }
            var value = body.slice(v + 1, end)
            if value.contains("<") {
                throw self.fail("`<` is not allowed in an attribute value", base + v)
            }
            if value.contains("\n") or value.contains("\t") or value.contains("\r") {
                value = value.replace("\r\n", " ").replace("\n", " ").replace("\t", " ").replace(
                    "\r",
                    " "
                )
            }
            node.attrs[key] = self.decode(value, base + v + 1)
            i = end + 1
        }
    }

    pub fn document(self) -> Element {
        var pos = 0
        if self.text.starts_with("﻿") { pos = 1 }
        var root: Element? = null
        var stack: list[Element] = []
        var seen_root = false
        while pos < self.length {
            let lt = self.text.find("<", pos)
            let stop = if lt < 0 { self.length } else { lt }
            if stop > pos {
                let chunk = self.text.slice(pos, stop)
                if stack.len() == 0 {
                    if chunk.strip() != "" {
                        throw self.fail(
                            "text outside the root element",
                            pos + chunk.len() - chunk.lstrip().len()
                        )
                    }
                } else {
                    let top = stack[stack.len() - 1]
                    let piece = self.decode(chunk, pos)
                    if top.children.len() == 0 {
                        top.text += piece
                    } else {
                        top.children[top.children.len() - 1].tail += piece
                    }
                }
            }
            if lt < 0 { break }
            let kind = if lt + 1 < self.length { self.text[lt + 1] } else { "" }
            if kind == "/" {
                let gt = self.text.find(">", lt)
                if gt < 0 { throw self.fail("unterminated closing tag", lt) }
                let name = self.text.slice(lt + 2, gt).strip()
                if stack.len() == 0 {
                    throw self.fail(f"closing tag </{name}> has no open element", lt)
                }
                let top = stack.pop()
                if top.name != name {
                    throw self.fail(
                        f"mismatched closing tag </{name}>, expected </{top.name}> (opened at line {top.line})",
                        lt
                    )
                }
                pos = gt + 1
            } elif kind == "!" {
                if self.text.starts_with("<!--", lt) {
                    let end = self.text.find("-->", lt + 4)
                    if end < 0 { throw self.fail("unterminated comment", lt) }
                    if self.keep_comments and stack.len() > 0 {
                        let note = Element("#comment", null, self.text.slice(lt + 4, end))
                        note.line = self.line_of(lt)
                        note.column = self.column_of(lt)
                        stack[stack.len() - 1].append(note)
                    }
                    pos = end + 3
                } elif self.text.starts_with("<![CDATA[", lt) {
                    let end = self.text.find("]]>", lt + 9)
                    if end < 0 { throw self.fail("unterminated CDATA section", lt) }
                    if stack.len() == 0 { throw self.fail("CDATA outside the root element", lt) }
                    let top = stack[stack.len() - 1]
                    let piece = self.text.slice(lt + 9, end)
                    if top.children.len() == 0 {
                        top.text += piece
                    } else {
                        top.children[top.children.len() - 1].tail += piece
                    }
                    pos = end + 3
                } elif self.text.starts_with("<!DOCTYPE", lt) {
                    var depth = 0
                    var j = lt + 9
                    while j < self.length {
                        let ch = self.text[j]
                        if ch == "[" {
                            depth += 1
                        } elif ch == "]" {
                            depth -= 1
                        } elif ch == ">" and depth <= 0 {
                            break
                        }
                        j += 1
                    }
                    if j >= self.length { throw self.fail("unterminated DOCTYPE", lt) }
                    pos = j + 1
                } else {
                    throw self.fail("unknown markup declaration", lt)
                }
            } elif kind == "?" {
                let end = self.text.find("?>", lt + 2)
                if end < 0 { throw self.fail("unterminated processing instruction", lt) }
                pos = end + 2
            } else {
                let gt = self.tag_end(lt + 1)
                var body = self.text.slice(lt + 1, gt)
                let empty = body.ends_with("/")
                if empty { body = body.slice(0, body.len() - 1) }
                var cut = 0
                while cut < body.len() and not _is_space(body[cut]) { cut += 1 }
                let name = body.slice(0, cut)
                if name == "" or name.contains("\"") or name.contains("=") {
                    throw self.fail("expected an element name after `<`", lt + 1)
                }
                self.check_name(name, lt + 1)
                let node = Element(name)
                node.line = self.line_of(lt)
                node.column = self.column_of(lt)
                self.attributes(body.slice(cut, body.len()), lt + 1 + cut, node)
                if stack.len() == 0 {
                    if seen_root { throw self.fail("a second root element", lt) }
                    seen_root = true
                    root = node
                } else {
                    stack[stack.len() - 1].append(node)
                }
                if not empty { stack.push(node) }
                pos = gt + 1
            }
        }
        if stack.len() > 0 {
            let top = stack[stack.len() - 1]
            throw XmlError(
                f"invalid XML at line {top.line}, column {top.column}: element `{top.name}` is never closed",
                top.line,
                top.column
            )
        }
        if root is null { throw self.fail("the document has no root element", 0) }
        return root
    }
}

fn _hex(digits: str) -> int? {
    if digits == "" { return null }
    var value = 0
    for ch in digits.lower().chars() {
        let at = "0123456789abcdef".find(ch)
        if at < 0 { return null }
        value = value * 16 + at
    }
    return value
}

#: Parse `text` and return the root element. `comments` keeps comments as `#comment` children.
pub fn parse(text: str, comments: bool = false) -> Element {
    return _Reader(text, comments).document()
}

#: Read the file at `path` and parse it.
pub fn parse_file(path: str, comments: bool = false) -> Element {
    return parse(read_file(path), comments)
}
