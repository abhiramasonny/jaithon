#: Content filters: the DDS-SQL subset ROS 2 content-filtered topics use (comparisons, BETWEEN, LIKE,
#: AND/OR/NOT, parentheses, `%n` parameters), parsed once and evaluated on message objects. Fast DDS's
#: grammar is the reference: MATCH takes a regular expression, LIKE also takes `*` and `?`, integers
#: may be hex, and a string may open with a backquote.
from std.re import Regex

#: A filter expression that does not parse or names a field the message type lacks.
pub class FilterError extends ValueError {
    pub fn init(self, message: str) { super(message) }
}

let _OPS: list[str] = ["<=", ">=", "<>", "!=", "=", "<", ">"]

fn _is_ident_start(c: str) -> bool {
    return c == "_" or c >= "a" and c <= "z" or c >= "A" and c <= "Z"
}

fn _is_ident(c: str) -> bool {
    return _is_ident_start(c) or c >= "0" and c <= "9" or c == "." or c == "[" or c == "]"
}

fn _is_digit(c: str) -> bool { return c >= "0" and c <= "9" }

fn _hex_digit(c: str) -> int {
    return if c.len() == 1 { "0123456789abcdef".find(c.lower()) } else { -1 }
}

fn _hex_at(text: str, i: int) -> bool {
    let k = if text[i] == "-" or text[i] == "+" { i + 1 } else { i }
    return k + 2 < text.len() and
        text[k] == "0" and
        (text[k + 1] == "x" or text[k + 1] == "X") and
        _hex_digit(text[k + 2]) >= 0
}

fn _tokens(text: str) -> list[(str, any)] {
    var out: list[(str, any)] = []
    var i = 0
    let n = text.len()
    while i < n {
        let c = text[i]
        if c == " " or c == "\t" or c == "\n" {
            i += 1
        } elif c == "(" or c == ")" {
            out.push((c, c))
            i += 1
        } elif c == "'" or c == "`" {
            var j = i + 1
            while j < n and text[j] != "'" { j += 1 }
            if j >= n { throw FilterError(f"unterminated string in filter: {text}") }
            out.push(("lit", text.slice(i + 1, j)))
            i = j + 1
        } elif c == "%" {
            var j = i + 1
            while j < n and _is_digit(text[j]) { j += 1 }
            if j == i + 1 {
                throw FilterError(f"'%' must be followed by a parameter number in filter: {text}")
            }
            out.push(("param", text.slice(i + 1, j).to_int() ?? 0))
            i = j
        } elif _hex_at(text, i) {
            var j = i
            if c == "-" or c == "+" { j += 1 }
            j += 2
            var v = 0
            while j < n and _hex_digit(text[j]) >= 0 {
                v = v * 16 + _hex_digit(text[j])
                j += 1
            }
            out.push(("lit", if c == "-" { -v } else { v }))
            i = j
        } elif _is_digit(c) or (c == "-" or c == "+") and i + 1 < n and _is_digit(text[i + 1]) {
            var j = i + 1
            while j < n and
                (_is_digit(text[j]) or text[j] == "." or text[j] == "e" or text[j] == "E") {
                j += 1
            }
            let word = text.slice(i, j)
            let as_int = word.to_int()
            if as_int != null {
                out.push(("lit", as_int))
            } else {
                out.push(("lit", word.to_float() ?? 0.0))
            }
            i = j
        } elif _is_ident_start(c) {
            var j = i + 1
            while j < n and _is_ident(text[j]) { j += 1 }
            let word = text.slice(i, j)
            let up = word.upper()
            if up == "AND" or
                up == "OR" or
                up == "NOT" or
                up == "BETWEEN" or
                up == "LIKE" or
                up == "MATCH" {
                out.push((up, up))
            } elif up == "TRUE" {
                out.push(("lit", true))
            } elif up == "FALSE" {
                out.push(("lit", false))
            } else {
                out.push(("field", word))
            }
            i = j
        } else {
            var matched = false
            for op in _OPS {
                if not matched and i + op.len() <= n and text.slice(i, i + op.len()) == op {
                    out.push(("op", op))
                    i += op.len()
                    matched = true
                }
            }
            if not matched { throw FilterError(f"unexpected '{c}' at {i} in filter: {text}") }
        }
    }
    return out
}

class _Parser {
    let toks: list[(str, any)]
    let text: str
    var pos: int

    pub fn init(self, text: str) {
        self.text = text
        self.toks = _tokens(text)
        self.pos = 0
    }

    pub fn peek(self) -> str {
        if self.pos >= self.toks.len() { return "" }
        return self.toks[self.pos][0]
    }

    pub fn take(self) -> (str, any) {
        if self.pos >= self.toks.len() { throw FilterError(f"filter ends too early: {self.text}") }
        let t = self.toks[self.pos]
        self.pos += 1
        return t
    }

    pub fn parse(self) -> list[any] {
        let e = self.or_expr()
        if self.pos != self.toks.len() {
            throw FilterError(f"unexpected '{self.toks[self.pos][1]}' in filter: {self.text}")
        }
        return e
    }

    pub fn or_expr(self) -> list[any] {
        var left = self.and_expr()
        while self.peek() == "OR" {
            self.take()
            left = ["or", left, self.and_expr()]
        }
        return left
    }

    pub fn and_expr(self) -> list[any] {
        var left = self.not_expr()
        while self.peek() == "AND" {
            self.take()
            left = ["and", left, self.not_expr()]
        }
        return left
    }

    pub fn not_expr(self) -> list[any] {
        if self.peek() == "NOT" {
            self.take()
            return ["not", self.not_expr()]
        }
        if self.peek() == "(" {
            self.take()
            let e = self.or_expr()
            if self.take()[0] != ")" { throw FilterError(f"missing ')' in filter: {self.text}") }
            return e
        }
        return self.predicate()
    }

    pub fn operand(self) -> list[any] {
        let t = self.take()
        if t[0] == "field" {
            return ["field", str(t[1]).replace("]", "").replace("[", ".").split(".")]
        }
        if t[0] == "lit" { return ["lit", t[1]] }
        if t[0] == "param" { return ["param", t[1]] }
        throw FilterError(f"expected a field, literal or %n, found '{t[1]}' in filter: {self.text}")
    }

    pub fn predicate(self) -> list[any] {
        let left = self.operand()
        var negate = false
        if self.peek() == "NOT" {
            self.take()
            negate = true
        }
        let k = self.peek()
        if k == "BETWEEN" {
            self.take()
            let lo = self.operand()
            if self.take()[0] != "AND" {
                throw FilterError(f"BETWEEN needs AND in filter: {self.text}")
            }
            return ["between", left, lo, self.operand(), negate]
        }
        if k == "LIKE" {
            self.take()
            return ["like", left, self.operand(), negate]
        }
        if k == "MATCH" {
            self.take()
            return ["match", left, self.operand(), negate, null]
        }
        if negate {
            throw FilterError(f"NOT must precede BETWEEN or LIKE here, in filter: {self.text}")
        }
        let op = self.take()
        if op[0] != "op" {
            throw FilterError(
                f"expected a comparison after a field, found '{op[1]}' in filter: {self.text}"
            )
        }
        return ["cmp", op[1], left, self.operand()]
    }
}

fn _param_value(text: str) -> any {
    let t = text.strip()
    if t.len() >= 2 and t[0] == "'" and t[t.len() - 1] == "'" { return t.slice(1, t.len() - 1) }
    let i = t.to_int()
    if i != null { return i }
    let f = t.to_float()
    if f != null { return f }
    let up = t.upper()
    if up == "TRUE" { return true }
    if up == "FALSE" { return false }
    return t
}

fn _like(text: str, pattern: str, i: int, j: int) -> bool {
    if j == pattern.len() { return i == text.len() }
    let p = pattern[j]
    if p == "%" or p == "*" {
        for k in i..text.len() + 1 { if _like(text, pattern, k, j + 1) { return true } }
        return false
    }
    if i == text.len() { return false }
    if p == "_" or p == "?" or p == text[i] { return _like(text, pattern, i + 1, j + 1) }
    return false
}

#: A parsed content filter: `expression` with `%0`, `%1`, ... bound to `parameters` (strings, as in
#: ROS: `'text'` is a string, digits a number).
pub class ContentFilter {
    pub let expression: str
    pub let parameters: list[str]
    let tree: list[any]
    let values: list[any]

    pub fn init(self, expression: str, parameters: list[str] = []) {
        self.expression = expression
        self.parameters = parameters
        self.tree = _Parser(expression).parse()
        self.values = parameters.map(|p| _param_value(p))
        self._check_params(self.tree)
    }

    fn _check_params(self, node: list[any]) -> void {
        if node[0] == "param" {
            if node[1] >= self.values.len() {
                throw FilterError(
                    f"filter uses %{node[1]} but only {self.values.len()} parameters were given: {self.expression}"
                )
            }
            return
        }
        for child in node {
            if child is list { self._check_params(child) }
        }
    }

    fn _value(self, operand: list[any], msg: any) -> any {
        let kind = operand[0]
        if kind == "lit" { return operand[1] }
        if kind == "param" { return self.values[operand[1]] }
        var v = msg
        for part in operand[1] {
            let idx = part.to_int()
            if idx != null {
                v = v[idx]
            } else {
                try {
                    v = __prim__.obj_get_field(v, part)
                } catch _e: Error {
                    throw FilterError(
                        f"filter field '{".".join(operand[1])}' is not in {type_of(msg)}: {self.expression}"
                    )
                }
            }
        }
        return v
    }

    fn _eval(self, node: list[any], msg: any) -> bool {
        let kind = node[0]
        if kind == "or" { return self._eval(node[1], msg) or self._eval(node[2], msg) }
        if kind == "and" { return self._eval(node[1], msg) and self._eval(node[2], msg) }
        if kind == "not" { return not self._eval(node[1], msg) }
        if kind == "between" {
            let v = self._value(node[1], msg)
            let r = v >= self._value(node[2], msg) and v <= self._value(node[3], msg)
            return r != node[4]
        }
        if kind == "like" {
            let r = _like(str(self._value(node[1], msg)), str(self._value(node[2], msg)), 0, 0)
            return r != node[3]
        }
        if kind == "match" {
            let pattern = str(self._value(node[2], msg))
            if node[4] == null or node[4][0] != pattern {
                node[4] = (pattern, Regex(f"^(?:{pattern})$"))
            }
            return node[4][1].is_match(str(self._value(node[1], msg))) != node[3]
        }
        let a = self._value(node[2], msg)
        let b = self._value(node[3], msg)
        return match node[1] {
            "=" => a == b,
            "<>" | "!=" => a != b,
            "<" => a < b,
            "<=" => a <= b,
            ">" => a > b,
            _ => a >= b,
        }
    }

    #: Does `msg` pass the filter?
    pub fn matches(self, msg: any) -> bool { return self._eval(self.tree, msg) }

    #: Evaluate once on `sample` (a default message) so unknown fields fail at creation.
    pub fn validate(self, sample: any) -> void {
        try {
            self.matches(sample)
        } catch e: FilterError {
            throw e
        } catch e: Error {
            throw FilterError(
                f"filter cannot be evaluated on {type_of(sample)}: {e.message}: {self.expression}"
            )
        }
    }
}
