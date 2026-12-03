#: The Python-expression subset xacro evaluates inside `${}`: arithmetic with Python semantics, math functions, strings and lists.
from std.math import PI, E, TAU, INF, sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh, exp, floor, ceil, trunc, sqrt, fabs, hypot
from std.math import degrees, radians, copysign, fmod, ln, log10, log2, factorial
from std.str import StringBuilder

#: A failure while evaluating an expression or processing a document, with the file and line when known.
pub class XacroError extends ValueError {
    pub var file: str
    pub var line: int

    pub fn init(self, message: str, file: str = "", line: int = 0) {
        super(message)
        self.file = file
        self.line = line
    }
}

class _Fn {
    pub let name: str

    pub fn init(self, name: str) { self.name = name }
}

class _Module {
    pub let name: str

    pub fn init(self, name: str) { self.name = name }
}

class _Method {
    pub let target: any
    pub let name: str

    pub fn init(self, target: any, name: str) {
        self.target = target
        self.name = name
    }
}

let _MATH_FUNCS = [
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "exp",
    "log",
    "log10",
    "log2",
    "sqrt",
    "floor",
    "ceil",
    "trunc",
    "fabs",
    "hypot",
    "degrees",
    "radians",
    "copysign",
    "fmod",
    "factorial",
    "isnan",
    "isinf",
    "pow",
]
let _BUILTIN_FUNCS = [
    "min",
    "max",
    "round",
    "int",
    "float",
    "str",
    "len",
    "list",
    "bool",
    "sorted",
    "range",
    "dict",
]

fn _is_num(v: any) -> bool { return (v is int or v is float) and not v is bool }

fn _is_int(v: any) -> bool { return v is int and not v is bool }

fn _as_num(v: any) -> any {
    if v is bool { return if v { 1 } else { 0 } }
    return v
}

#: Python's `repr` of a float: shortest digits that round trip, `inf` and `nan` spelled out.
pub fn float_repr(x: float) -> str {
    if x != x { return "nan" }
    if x == INF { return "inf" }
    if x == -INF { return "-inf" }
    return str(x)
}

fn _repr(v: any) -> str {
    if v is null { return "None" }
    if v is bool { return if v { "True" } else { "False" } }
    if v is float { return float_repr(v) }
    if v is str { return "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'" }
    if v is list {
        let parts: list[str] = v.map(|x| _repr(x))
        return "[" + ", ".join(parts) + "]"
    }
    if v is dict {
        var parts: list[str] = []
        for k in v.keys() { parts.push(_repr(k) + ": " + _repr(v[k])) }
        return "{" + ", ".join(parts) + "}"
    }
    return str(v)
}

#: Python's `str` of an evaluated value, as xacro writes it into text and attributes.
pub fn to_text(v: any) -> str {
    if v is str { return v }
    return _repr(v)
}

class _Token {
    pub let kind: str
    pub let value: any
    pub let at: int

    pub fn init(self, kind: str, value: any, at: int) {
        self.kind = kind
        self.value = value
        self.at = at
    }
}

fn _is_digit(c: str) -> bool { return c >= "0" and c <= "9" }

fn _is_name_start(c: str) -> bool {
    return c >= "a" and c <= "z" or c >= "A" and c <= "Z" or c == "_"
}

fn _tokenize(text: str) -> list[_Token] {
    var out: list[_Token] = []
    var i = 0
    let n = text.len()
    while i < n {
        let c = text[i]
        if c == " " or c == "\t" or c == "\n" or c == "\r" {
            i += 1
        } elif _is_digit(c) or c == "." and i + 1 < n and _is_digit(text[i + 1]) {
            var j = i
            if c == "0" and i + 1 < n and (text[i + 1] == "x" or text[i + 1] == "X") {
                j = i + 2
                while j < n and "0123456789abcdefABCDEF".contains(text[j]) { j += 1 }
                out.push(_Token("num", _hex(text.slice(i + 2, j)), i))
                i = j
                continue
            }
            var is_float = false
            while j < n and (_is_digit(text[j]) or text[j] == "_") { j += 1 }
            if j < n and text[j] == "." {
                is_float = true
                j += 1
                while j < n and _is_digit(text[j]) { j += 1 }
            }
            if j < n and (text[j] == "e" or text[j] == "E") {
                var k = j + 1
                if k < n and (text[k] == "+" or text[k] == "-") { k += 1 }
                if k < n and _is_digit(text[k]) {
                    is_float = true
                    j = k
                    while j < n and _is_digit(text[j]) { j += 1 }
                }
            }
            let digits = text.slice(i, j).replace("_", "")
            if is_float {
                out.push(_Token("num", digits.to_float() ?? 0.0, i))
            } else {
                out.push(_Token("num", digits.to_int() ?? 0, i))
            }
            i = j
        } elif _is_name_start(c) {
            var j = i
            while j < n and (_is_name_start(text[j]) or _is_digit(text[j])) { j += 1 }
            out.push(_Token("name", text.slice(i, j), i))
            i = j
        } elif c == "\"" or c == "'" {
            var j = i + 1
            let sb = StringBuilder()
            while j < n and text[j] != c {
                if text[j] == "\\" and j + 1 < n {
                    let e = text[j + 1]
                    sb.push(if e == "n" { "\n" } elif e == "t" { "\t" } else { e })
                    j += 2
                } else {
                    sb.push(text[j])
                    j += 1
                }
            }
            if j >= n { throw XacroError(f"unterminated string literal in expression '{text}'") }
            out.push(_Token("str", sb.build(), i))
            i = j + 1
        } else {
            var op = c
            if i + 1 < n {
                let two = text.slice(i, i + 2)
                if two == "**" or
                    two == "//" or
                    two == "<=" or
                    two == ">=" or
                    two == "==" or
                    two == "!=" {
                    op = two
                }
            }
            if not "+-*/%()[],.<>:{}".contains(op[0]) and op.len() == 1 {
                throw XacroError(f"unexpected character '{c}' in expression '{text}'")
            }
            out.push(_Token("op", op, i))
            i += op.len()
        }
    }
    return out
}

fn _hex(digits: str) -> int {
    var v = 0
    for ch in digits.lower().chars() { v = v * 16 + "0123456789abcdef".find(ch) }
    return v
}

class _Parser {
    let tokens: list[_Token]
    let text: str
    var pos: int

    fn init(self, text: str) {
        self.text = text
        self.tokens = _tokenize(text)
        self.pos = 0
    }

    fn fail(self, what: str) -> XacroError {
        return XacroError(f"{what} in expression '{self.text}'")
    }

    fn peek(self) -> _Token? {
        return if self.pos < self.tokens.len() { self.tokens[self.pos] } else { null }
    }

    fn at_op(self, op: str) -> bool {
        let t = self.peek()
        return t is not null and t.kind == "op" and t.value == op
    }

    fn at_name(self, name: str) -> bool {
        let t = self.peek()
        return t is not null and t.kind == "name" and t.value == name
    }

    fn eat_op(self, op: str) -> void {
        if not self.at_op(op) { throw self.fail(f"expected '{op}'") }
        self.pos += 1
    }

    pub fn parse(self) -> any {
        let tree = self.ternary()
        if self.pos < self.tokens.len() { throw self.fail("unexpected trailing input") }
        return tree
    }

    fn ternary(self) -> any {
        let value = self.or_expr()
        if self.at_name("if") {
            self.pos += 1
            let cond = self.or_expr()
            if not self.at_name("else") { throw self.fail("expected 'else'") }
            self.pos += 1
            let other = self.ternary()
            return ["cond", cond, value, other]
        }
        return value
    }

    fn or_expr(self) -> any {
        var left = self.and_expr()
        while self.at_name("or") {
            self.pos += 1
            left = ["or", left, self.and_expr()]
        }
        return left
    }

    fn and_expr(self) -> any {
        var left = self.not_expr()
        while self.at_name("and") {
            self.pos += 1
            left = ["and", left, self.not_expr()]
        }
        return left
    }

    fn not_expr(self) -> any {
        if self.at_name("not") {
            self.pos += 1
            return ["not", self.not_expr()]
        }
        return self.comparison()
    }

    fn comparison(self) -> any {
        let first = self.arith()
        var rest: list[any] = []
        while true {
            let t = self.peek()
            if t is null { break }
            var op = ""
            if t.kind == "op" and ["<", ">", "<=", ">=", "==", "!="].contains(t.value) {
                op = t.value
                self.pos += 1
            } elif t.kind == "name" and t.value == "in" {
                op = "in"
                self.pos += 1
            } elif t.kind == "name" and
                t.value == "not" and
                self.pos + 1 < self.tokens.len() and
                self.tokens[self.pos + 1].value == "in" {
                op = "not in"
                self.pos += 2
            } elif t.kind == "name" and t.value == "is" {
                self.pos += 1
                if self.at_name("not") {
                    self.pos += 1
                    op = "is not"
                } else {
                    op = "is"
                }
            } else {
                break
            }
            rest.push([op, self.arith()])
        }
        if rest.len() == 0 { return first }
        return ["cmp", first, rest]
    }

    fn arith(self) -> any {
        var left = self.term()
        while self.at_op("+") or self.at_op("-") {
            let op = self.peek().value
            self.pos += 1
            left = ["bin", op, left, self.term()]
        }
        return left
    }

    fn term(self) -> any {
        var left = self.unary()
        while self.at_op("*") or self.at_op("/") or self.at_op("//") or self.at_op("%") {
            let op = self.peek().value
            self.pos += 1
            left = ["bin", op, left, self.unary()]
        }
        return left
    }

    fn unary(self) -> any {
        if self.at_op("-") or self.at_op("+") {
            let op = self.peek().value
            self.pos += 1
            return ["un", op, self.unary()]
        }
        return self.power()
    }

    fn power(self) -> any {
        let base = self.postfix()
        if self.at_op("**") {
            self.pos += 1
            return ["bin", "**", base, self.unary()]
        }
        return base
    }

    fn postfix(self) -> any {
        var node = self.atom()
        while true {
            if self.at_op("(") {
                self.pos += 1
                var args: list[any] = []
                while not self.at_op(")") {
                    args.push(self.ternary())
                    if self.at_op(",") { self.pos += 1 } else { break }
                }
                self.eat_op(")")
                node = ["call", node, args]
            } elif self.at_op("[") {
                self.pos += 1
                var low: any = null
                var is_slice = false
                if not self.at_op(":") { low = self.ternary() }
                if self.at_op(":") {
                    is_slice = true
                    self.pos += 1
                    var high: any = null
                    if not self.at_op("]") { high = self.ternary() }
                    self.eat_op("]")
                    node = ["slice", node, low, high]
                } else {
                    self.eat_op("]")
                    node = ["index", node, low]
                }
            } elif self.at_op(".") {
                self.pos += 1
                let t = self.peek()
                if t is null or t.kind != "name" { throw self.fail("expected a name after '.'") }
                self.pos += 1
                node = ["attr", node, t.value]
            } else {
                break
            }
        }
        return node
    }

    fn atom(self) -> any {
        let t = self.peek()
        if t is null { throw self.fail("unexpected end") }
        self.pos += 1
        if t.kind == "num" { return ["const", t.value] }
        if t.kind == "str" {
            var value: str = t.value
            while self.peek() is not null and self.peek().kind == "str" {
                value += self.peek().value
                self.pos += 1
            }
            return ["const", value]
        }
        if t.kind == "name" {
            if t.value == "True" { return ["const", true] }
            if t.value == "False" { return ["const", false] }
            if t.value == "None" { return ["const", null] }
            return ["name", t.value]
        }
        if t.value == "(" {
            if self.at_op(")") {
                self.pos += 1
                return ["list", []]
            }
            let inner = self.ternary()
            if self.at_op(",") {
                var items: list[any] = [inner]
                while self.at_op(",") {
                    self.pos += 1
                    if self.at_op(")") { break }
                    items.push(self.ternary())
                }
                self.eat_op(")")
                return ["list", items]
            }
            self.eat_op(")")
            return inner
        }
        if t.value == "[" {
            var items: list[any] = []
            while not self.at_op("]") {
                items.push(self.ternary())
                if self.at_op(",") { self.pos += 1 } else { break }
            }
            self.eat_op("]")
            return ["list", items]
        }
        throw self.fail(f"unexpected '{t.value}'")
    }
}

fn _floordiv(a: any, b: any) -> any {
    if b == 0 { throw XacroError("integer division or modulo by zero") }
    if _is_int(a) and _is_int(b) {
        return a // b
    }
    return floor(float(a) / float(b))
}

fn _mod(a: any, b: any) -> any {
    if b == 0 { throw XacroError("integer division or modulo by zero") }
    if _is_int(a) and _is_int(b) {
        return a % b
    }
    let af = float(a)
    let bf = float(b)
    return af - bf * floor(af / bf)
}

fn _pow(a: any, b: any) -> any {
    if _is_int(a) and _is_int(b) and b >= 0 { return a ** b }
    return float(a) ** float(b)
}

fn _binary(op: str, a0: any, b0: any) -> any {
    let a = _as_num(a0)
    let b = _as_num(b0)
    if op == "+" {
        if a is str and b is str { return a + b }
        if a is list and b is list { return a + b }
        if _is_num(a) and _is_num(b) { return a + b }
    } elif op == "-" {
        if _is_num(a) and _is_num(b) { return a - b }
    } elif op == "*" {
        if _is_num(a) and _is_num(b) { return a * b }
        if a is str and _is_int(b) { return a.repeat(max(b, 0)) }
        if _is_int(a) and b is str { return b.repeat(max(a, 0)) }
        if a is list and _is_int(b) {
            var out: list[any] = []
            for _ in 0..max(b, 0) { out = out + a }
            return out
        }
    } elif op == "/" {
        if _is_num(a) and _is_num(b) {
            if b == 0 { throw XacroError("division by zero") }
            return float(a) / float(b)
        }
    } elif op == "//" {
        if _is_num(a) and _is_num(b) { return _floordiv(a, b) }
    } elif op == "%" {
        if _is_num(a) and _is_num(b) { return _mod(a, b) }
        if a is str { return a.replace("%s", to_text(b)).replace("%d", to_text(b)) }
    } elif op == "**" {
        if _is_num(a) and _is_num(b) { return _pow(a, b) }
    }
    throw XacroError(f"unsupported operand types for {op}: {_type_name(a0)} and {_type_name(b0)}")
}

fn _type_name(v: any) -> str {
    if v is null { return "NoneType" }
    if v is bool { return "bool" }
    if v is int { return "int" }
    if v is float { return "float" }
    if v is str { return "str" }
    if v is list { return "list" }
    return "object"
}

fn _compare(op: str, a0: any, b0: any) -> bool {
    let a = _as_num(a0)
    let b = _as_num(b0)
    if op == "==" { return a == b }
    if op == "!=" { return a != b }
    if op == "is" { return a == b }
    if op == "is not" { return a != b }
    if op == "in" or op == "not in" {
        var found = false
        if b is str and a is str {
            found = b.contains(a)
        } elif b is list {
            found = b.contains(a)
        } elif b is dict {
            found = b.has(a)
        }
        return if op == "in" { found } else { not found }
    }
    if _is_num(a) and _is_num(b) or a is str and b is str {
        if op == "<" { return a < b }
        if op == ">" { return a > b }
        if op == "<=" { return a <= b }
        return a >= b
    }
    throw XacroError(f"'{op}' not supported between {_type_name(a0)} and {_type_name(b0)}")
}

fn _truthy(v: any) -> bool {
    if v is null { return false }
    if v is bool { return v }
    if _is_num(v) { return v != 0 }
    if v is str { return v != "" }
    if v is list { return v.len() > 0 }
    if v is dict { return v.len() > 0 }
    return true
}

fn _round(x: float, digits: int) -> float {
    if x != x or x == INF or x == -INF { return x }
    let text = ("{:." + str(digits) + "f}").format(x)
    return text.to_float() ?? x
}

fn _round_half_even(x: float) -> int {
    let f = floor(x)
    let diff = x - f
    if diff < 0.5 { return int(f) }
    if diff > 0.5 { return int(f) + 1 }
    let lower = int(f)
    return if lower % 2 == 0 { lower } else { lower + 1 }
}

fn _num_arg(args: list[any], index: int, name: str) -> float {
    if index >= args.len() or not _is_num(_as_num(args[index])) {
        throw XacroError(f"{name}() expects a number")
    }
    return float(_as_num(args[index]))
}

fn _call_math(name: str, args: list[any]) -> any {
    if name == "atan2" or name == "hypot" or name == "copysign" or name == "fmod" or name == "pow" {
        let a = _num_arg(args, 0, name)
        let b = _num_arg(args, 1, name)
        if name == "atan2" { return atan2(a, b) }
        if name == "hypot" { return hypot(a, b) }
        if name == "copysign" { return copysign(a, b) }
        if name == "fmod" {
            if b == 0.0 { throw XacroError("math domain error") }
            return fmod(a, b)
        }
        return a ** b
    }
    if name == "log" and args.len() == 2 {
        return ln(_num_arg(args, 0, name)) / ln(_num_arg(args, 1, name))
    }
    let x = _num_arg(args, 0, name)
    if name == "sin" { return sin(x) }
    if name == "cos" { return cos(x) }
    if name == "tan" { return tan(x) }
    if name == "asin" or name == "acos" {
        if x < -1.0 or x > 1.0 { throw XacroError("math domain error") }
        return if name == "asin" { asin(x) } else { acos(x) }
    }
    if name == "atan" { return atan(x) }
    if name == "sinh" { return sinh(x) }
    if name == "cosh" { return cosh(x) }
    if name == "tanh" { return tanh(x) }
    if name == "exp" { return exp(x) }
    if name == "log" or name == "log10" or name == "log2" {
        if x <= 0.0 { throw XacroError("math domain error") }
        return if name == "log" { ln(x) } elif name == "log10" { log10(x) } else { log2(x) }
    }
    if name == "sqrt" {
        if x < 0.0 { throw XacroError("math domain error") }
        return sqrt(x)
    }
    if name == "floor" { return int(floor(x)) }
    if name == "ceil" { return int(ceil(x)) }
    if name == "trunc" { return int(trunc(x)) }
    if name == "fabs" { return fabs(x) }
    if name == "degrees" { return degrees(x) }
    if name == "radians" { return radians(x) }
    if name == "factorial" { return factorial(int(x)) }
    if name == "isnan" { return x != x }
    if name == "isinf" { return x == INF or x == -INF }
    throw XacroError(f"name '{name}' is not defined")
}

fn _call_builtin(name: str, args: list[any]) -> any {
    if name == "min" or name == "max" {
        var items: list[any] = args
        if args.len() == 1 and args[0] is list { items = args[0] }
        if items.len() == 0 { throw XacroError(f"{name}() arg is an empty sequence") }
        var best = items[0]
        for item in items {
            if name == "min" {
                if _compare("<", item, best) { best = item }
            } elif _compare(">", item, best) {
                best = item
            }
        }
        return best
    }
    if name == "round" {
        let x = _num_arg(args, 0, name)
        if args.len() == 1 { return _round_half_even(x) }
        return _round(x, int(_num_arg(args, 1, name)))
    }
    if name == "int" {
        if args.len() == 1 and args[0] is str {
            let parsed = args[0].strip().to_int()
            if parsed is null {
                throw XacroError(f"invalid literal for int() with base 10: '{args[0]}'")
            }
            return parsed
        }
        return int(trunc(_num_arg(args, 0, name)))
    }
    if name == "float" {
        if args.len() == 1 and args[0] is str {
            let text: str = args[0].strip().lower()
            if text == "inf" or text == "infinity" or text == "+inf" { return INF }
            if text == "-inf" { return -INF }
            if text == "nan" { return INF - INF }
            let parsed = text.to_float()
            if parsed is null {
                throw XacroError(f"could not convert string to float: '{args[0]}'")
            }
            return parsed
        }
        return _num_arg(args, 0, name)
    }
    if name == "str" { return to_text(args[0]) }
    if name == "len" {
        let v = args[0]
        if v is str or v is list or v is dict { return v.len() }
        throw XacroError(f"object of type '{_type_name(v)}' has no len()")
    }
    if name == "bool" { return _truthy(args[0]) }
    if name == "list" {
        if args.len() == 0 { return [] }
        if args[0] is str { return args[0].chars() }
        return list(args[0])
    }
    if name == "dict" { return {} }
    if name == "sorted" {
        var items: list[any] = list(args[0])
        items.sort()
        return items
    }
    if name == "range" {
        var lo = 0
        var hi = 0
        if args.len() == 1 {
            hi = int(_num_arg(args, 0, name))
        } else {
            lo = int(_num_arg(args, 0, name))
            hi = int(_num_arg(args, 1, name))
        }
        var out: list[any] = []
        for i in lo..hi { out.push(i) }
        return out
    }
    throw XacroError(f"name '{name}' is not defined")
}

fn _call_method(target: any, name: str, args: list[any]) -> any {
    if target is str {
        if name == "upper" { return target.upper() }
        if name == "lower" { return target.lower() }
        if name == "strip" { return target.strip() }
        if name == "split" {
            return if args.len() == 0 { target.split() } else { target.split(args[0]) }
        }
        if name == "replace" { return target.replace(args[0], args[1]) }
        if name == "startswith" { return target.starts_with(args[0]) }
        if name == "endswith" { return target.ends_with(args[0]) }
        if name == "join" { return target.join(args[0].map(|x| to_text(x))) }
        if name == "format" {
            var out = target
            for a in args { out = out.replace("{}", to_text(a)) }
            return out
        }
    }
    throw XacroError(f"'{_type_name(target)}' object has no attribute '{name}'")
}

#: Evaluate the expression `text` (the inside of `${...}`). `lookup` resolves a name to a value or raises `XacroError`.
pub fn evaluate(text: str, lookup: fn(str) -> any) -> any {
    return _eval(_Parser(text).parse(), lookup)
}

fn _eval(node: any, lookup: fn(str) -> any) -> any {
    let kind: str = node[0]
    if kind == "const" { return node[1] }
    if kind == "name" {
        let name: str = node[1]
        try {
            return lookup(name)
        } catch e: XacroError {
            let builtin = builtin_symbol(name)
            if builtin is null { throw e }
            return builtin
        }
    }
    if kind == "list" { return node[1].map(|x| _eval(x, lookup)) }
    if kind == "bin" { return _binary(node[1], _eval(node[2], lookup), _eval(node[3], lookup)) }
    if kind == "un" {
        let v = _as_num(_eval(node[2], lookup))
        if not _is_num(v) {
            throw XacroError(f"bad operand type for unary {node[1]}: '{_type_name(v)}'")
        }
        return if node[1] == "-" { -v } else { v }
    }
    if kind == "not" { return not _truthy(_eval(node[1], lookup)) }
    if kind == "and" {
        let left = _eval(node[1], lookup)
        if not _truthy(left) { return left }
        return _eval(node[2], lookup)
    }
    if kind == "or" {
        let left = _eval(node[1], lookup)
        if _truthy(left) { return left }
        return _eval(node[2], lookup)
    }
    if kind == "cond" {
        if _truthy(_eval(node[1], lookup)) { return _eval(node[2], lookup) }
        return _eval(node[3], lookup)
    }
    if kind == "cmp" {
        var left = _eval(node[1], lookup)
        for step in node[2] {
            let right = _eval(step[1], lookup)
            if not _compare(step[0], left, right) { return false }
            left = right
        }
        return true
    }
    if kind == "attr" {
        let base = _eval(node[1], lookup)
        let name: str = node[2]
        if base is _Module {
            if name == "pi" { return PI }
            if name == "e" { return E }
            if name == "tau" { return TAU }
            if name == "inf" { return INF }
            if name == "nan" { return INF - INF }
            return _Fn(name)
        }
        return _Method(base, name)
    }
    if kind == "index" {
        let base = _eval(node[1], lookup)
        let i = _eval(node[2], lookup)
        if base is dict { return base.get(i) ?? (throw XacroError(f"KeyError: {_repr(i)}")) }
        if base is list or base is str {
            var k: int = int(_as_num(i))
            if k < 0 { k += base.len() }
            if k < 0 or k >= base.len() { throw XacroError("index out of range") }
            return base[k]
        }
        throw XacroError(f"'{_type_name(base)}' object is not subscriptable")
    }
    if kind == "slice" {
        let base = _eval(node[1], lookup)
        let lo: int = if node[2] is null { 0 } else { int(_eval(node[2], lookup)) }
        let hi: int = if node[3] is null { base.len() } else { int(_eval(node[3], lookup)) }
        return base[lo:hi]
    }
    if kind == "call" {
        let callee = _eval(node[1], lookup)
        let args: list[any] = node[2].map(|x| _eval(x, lookup))
        if callee is _Fn { return _call_math(callee.name, args) }
        if callee is _BuiltinFn { return _call_builtin(callee.name, args) }
        if callee is _Method { return _call_method(callee.target, callee.name, args) }
        throw XacroError("object is not callable")
    }
    throw XacroError(f"cannot evaluate {kind}")
}

#: The name `math` and the math and builtin functions xacro predefines, as evaluator values; `null` for any other name.
pub fn builtin_symbol(name: str) -> any {
    if name == "pi" { return PI }
    if name == "e" { return E }
    if name == "tau" { return TAU }
    if name == "inf" { return INF }
    if name == "nan" { return INF - INF }
    if name == "math" { return _Module("math") }
    if _MATH_FUNCS.contains(name) { return _Fn(name) }
    if _BUILTIN_FUNCS.contains(name) { return _BuiltinFn(name) }
    return null
}

class _BuiltinFn {
    pub let name: str

    pub fn init(self, name: str) { self.name = name }
}
