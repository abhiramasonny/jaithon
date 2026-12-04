#: The BT scripting language: assignments, arithmetic, comparisons, logic, ternary, string concatenation and enums.
#: Integer literals are ints; reals, booleans, enums and arithmetic results are floats, as upstream's doubles.
from jainav2.bt.types import PortInfo, PortDirection, Result, RuntimeError, typeNameOf, isWholeNumber, isWholeInt
from jainav2.bt.types import parseFloat, parseInt
from jainav2.bt.blackboard import Blackboard

#: What a script reads and writes: a blackboard and the registered enum values.
pub class ScriptEnv {
    pub var vars: Blackboard
    pub var enums: dict[str, int]?

    pub fn init(self, vars: Blackboard, enums: dict[str, int]? = null) {
        self.vars = vars
        self.enums = enums
    }
}

fn isAlpha(c: str) -> bool { return c >= "a" and c <= "z" or c >= "A" and c <= "Z" }

fn isDigitC(c: str) -> bool { return c >= "0" and c <= "9" }

fn isHexC(c: str) -> bool { return isDigitC(c) or c >= "a" and c <= "f" or c >= "A" and c <= "F" }

fn isIdentStart(c: str) -> bool { return isAlpha(c) or c == "_" or c == "@" }

fn isIdentChar(c: str) -> bool { return isAlpha(c) or isDigitC(c) or c == "_" }

class Token {
    pub var kind: str
    pub var text: str
    pub var pos: int

    pub fn init(self, kind: str, text: str, pos: int) {
        self.kind = kind
        self.text = text
        self.pos = pos
    }
}

let TWO_CHAR: dict[str, str] = {
    "..": "..",
    "&&": "&&",
    "||": "||",
    "==": "==",
    "!=": "!=",
    "<=": "<=",
    ">=": ">=",
    ":=": ":=",
    "+=": "+=",
    "-=": "-=",
    "*=": "*=",
    "/=": "/=",
}
let ONE_CHAR: str = "+-*/&|^~!<>=?:();"

fn scanDecimal(src: str, start: int) -> tuple[int, bool, bool] {
    let n = src.len()
    var i = start
    var isReal = false
    var bad = false
    while i < n and isDigitC(src[i]) { i += 1 }
    if i < n and src[i] == "." {
        if i + 1 < n and src[i + 1] == "." {
            i = i
        } elif i + 1 < n and isDigitC(src[i + 1]) {
            isReal = true
            i += 1
            while i < n and isDigitC(src[i]) { i += 1 }
        } else {
            bad = true
            i += 1
            while i < n and (isIdentChar(src[i]) or src[i] == ".") { i += 1 }
        }
    }
    if not bad and i < n and (src[i] == "e" or src[i] == "E") {
        isReal = true
        i += 1
        if i < n and (src[i] == "+" or src[i] == "-") { i += 1 }
        if i >= n or not isDigitC(src[i]) {
            bad = true
        } else {
            while i < n and isDigitC(src[i]) { i += 1 }
        }
    }
    if not bad and i < n and isIdentStart(src[i]) {
        bad = true
        while i < n and isIdentChar(src[i]) { i += 1 }
    }
    return (i, isReal, bad)
}

fn tokenize(src: str) -> list[Token] {
    var out: list[Token] = []
    let n = src.len()
    var i = 0
    while i < n {
        let c = src[i]
        if c == " " or c == "\t" or c == "\n" or c == "\r" {
            i += 1
            continue
        }
        let start = i
        if c == "'" {
            i += 1
            while i < n and src[i] != "'" { i += 1 }
            if i < n {
                out.push(Token("string", src.slice(start + 1, i), start))
                i += 1
            } else {
                out.push(Token("error", src.slice(start, i), start))
            }
            continue
        }
        if isDigitC(c) {
            var isReal = false
            var bad = false
            if c == "0" and i + 1 < n and (src[i + 1] == "x" or src[i + 1] == "X") {
                i += 2
                if i >= n or not isHexC(src[i]) {
                    bad = true
                } else {
                    while i < n and isHexC(src[i]) { i += 1 }
                }
                if i < n and (src[i] == "." or isIdentChar(src[i])) {
                    bad = true
                    while i < n and (isIdentChar(src[i]) or src[i] == ".") { i += 1 }
                }
            } else {
                let scanned = scanDecimal(src, i)
                i = scanned[0]
                isReal = scanned[1]
                bad = scanned[2]
            }
            let text = src.slice(start, i)
            let kind = if bad { "error" } elif isReal { "real" } else { "int" }
            out.push(Token(kind, text, start))
            continue
        }
        if isIdentStart(c) {
            i += 1
            while i < n and isIdentChar(src[i]) { i += 1 }
            let text = src.slice(start, i)
            out.push(Token(if text == "true" or text == "false" {
                "bool"
            } else {
                "ident"
            }, text, start))
            continue
        }
        if i + 1 < n and TWO_CHAR.has(src.slice(i, i + 2)) {
            out.push(Token(src.slice(i, i + 2), src.slice(i, i + 2), start))
            i += 2
            continue
        }
        if ONE_CHAR.contains(c) {
            out.push(Token(c, c, start))
        } else {
            out.push(Token("error", c, start))
        }
        i += 1
    }
    out.push(Token("end", "", i))
    return out
}

fn isNum(v: any) -> bool {
    let k = typeNameOf(v)
    return k == "int" or k == "float" or k == "bool"
}

fn num(v: any) -> float { return float(v) }

fn notInit(side: str, op: str) -> str {
    return f"The {side} operand of the operator [{op}] is not initialized"
}

fn divide(a: float, b: float) -> float {
    if b == 0.0 {
        if a == 0.0 { return float("nan") }
        return if a > 0.0 { float("inf") } else { float("-inf") }
    }
    return a / b
}

fn realToString(x: float) -> str {
    return f"{x:.6f}"
}

fn numToString(v: any) -> str {
    let k = typeNameOf(v)
    if k == "float" { return realToString(v) }
    if k == "bool" { return if v { "1" } else { "0" } }
    return str(v)
}

fn truth(v: float) -> float { return if v != 0.0 { 1.0 } else { 0.0 } }

fn wholeInt(v: any, message: str) -> int {
    let x = num(v)
    if x != float(int(x)) { throw RuntimeError(message) }
    return int(x)
}

fn stringToDouble(text: str, env: ScriptEnv) -> float {
    if text == "true" { return 1.0 }
    if text == "false" { return 0.0 }
    let enums = env.enums
    if enums is not null and enums.has(text) { return float(enums[text]) }
    if not isWholeNumber(text) and false { return 0.0 }
    return parseFloat(text)
}

fn numericStringToNumber(text: str) -> any {
    if isWholeInt(text) { return parseInt(text) }
    if isWholeNumber(text) { return parseFloat(text) }
    return text
}

class Expr {
    pub fn evaluate(self, env: ScriptEnv) -> any { return null }
}

class Literal extends Expr {
    pub var value: any

    pub fn init(self, value: any) { self.value = value }

    pub fn evaluate(self, env: ScriptEnv) -> any { return self.value }
}

class Name extends Expr {
    pub var name: str

    pub fn init(self, name: str) { self.name = name }

    pub fn evaluate(self, env: ScriptEnv) -> any {
        let enums = env.enums
        if enums is not null and enums.has(self.name) { return float(enums[self.name]) }
        let entry = env.vars.getEntry(self.name)
        if entry is null { throw RuntimeError(f"Variable not found: {self.name}") }
        return entry.value
    }
}

class Unary extends Expr {
    pub var op: str
    pub var rhs: Expr

    pub fn init(self, op: str, rhs: Expr) {
        self.op = op
        self.rhs = rhs
    }

    pub fn evaluate(self, env: ScriptEnv) -> any {
        let v = self.rhs.evaluate(env)
        if isNum(v) {
            let x = num(v)
            if self.op == "-" { return -x }
            if self.op == "~" {
                return float(~wholeInt(v, "Number out of range for bitwise operation"))
            }
            return if x != 0.0 { 0.0 } else { 1.0 }
        }
        if typeNameOf(v) == "str" {
            if self.op == "!" {
                if v == "true" or v == "True" or v == "TRUE" or v == "1" { return 0.0 }
                if v == "false" or v == "False" or v == "FALSE" or v == "0" { return 1.0 }
            }
            throw RuntimeError("Invalid operator for std::string")
        }
        throw RuntimeError("ExprUnaryArithmetic: undefined")
    }
}

class Binary extends Expr {
    pub var op: str
    pub var lhs: Expr
    pub var rhs: Expr

    pub fn init(self, lhs: Expr, op: str, rhs: Expr) {
        self.lhs = lhs
        self.op = op
        self.rhs = rhs
    }

    pub fn evaluate(self, env: ScriptEnv) -> any {
        var l = self.lhs.evaluate(env)
        var r = self.rhs.evaluate(env)
        if l is null { throw RuntimeError(notInit("left", self.op)) }
        if r is null { throw RuntimeError(notInit("right", self.op)) }
        let op = self.op
        if op == "+" or op == "-" or op == "*" or op == "/" {
            if typeNameOf(l) == "str" and isNum(r) {
                l = numericStringToNumber(l)
            } elif isNum(l) and typeNameOf(r) == "str" {
                r = numericStringToNumber(r)
            }
        }
        if isNum(l) and isNum(r) {
            let a = num(l)
            let b = num(r)
            if op == "+" { return a + b }
            if op == "-" { return a - b }
            if op == "*" { return a * b }
            if op == "/" { return divide(a, b) }
            if op == "&" or op == "|" or op == "^" {
                let msg = "Binary operators are not allowed if one of the operands is not an integer"
                let x = wholeInt(l, msg)
                let y = wholeInt(r, msg)
                if op == "&" { return float(x & y) }
                if op == "|" { return float(x | y) }
                return float(x ^ y)
            }
            if op == "||" { return truth(float(a != 0.0 or b != 0.0)) }
            if op == "&&" { return truth(float(a != 0.0 and b != 0.0)) }
            if op == ".." { return numToString(l) + numToString(r) }
            throw RuntimeError("Operation not permitted")
        }
        let ls = typeNameOf(l) == "str"
        let rs = typeNameOf(r) == "str"
        if rs and ls and op == "+" { return l + r }
        if op == ".." and (ls and rs or rs and isNum(l) or ls and isNum(r)) {
            let a = if ls { l } else { numToString(l) }
            let b = if rs { r } else { numToString(r) }
            return a + b
        }
        throw RuntimeError("Operation not permitted")
    }
}

fn sameReal(a: float, b: float) -> bool {
    let diff = if a > b { a - b } else { b - a }
    return diff <= 1.1920928955078125e-07
}

fn compareOp(op: str, a: any, b: any, real: bool) -> bool {
    if op == "==" { return if real { sameReal(a, b) } else { a == b } }
    if op == "!=" { return if real { not sameReal(a, b) } else { a != b } }
    if op == "<" { return a < b }
    if op == ">" { return a > b }
    if op == "<=" { return a <= b }
    return a >= b
}

class Comparison extends Expr {
    pub var ops: list[str]
    pub var operands: list[Expr]

    pub fn init(self, first: Expr) {
        self.ops = []
        self.operands = [first]
    }

    pub fn evaluate(self, env: ScriptEnv) -> any {
        var l = self.operands[0].evaluate(env)
        for i in 0..self.ops.len() {
            let op = self.ops[i]
            let r = self.operands[i + 1].evaluate(env)
            if l is null { throw RuntimeError(notInit("left", op)) }
            if r is null { throw RuntimeError(notInit("right", op)) }
            let ls = typeNameOf(l) == "str"
            let rs = typeNameOf(r) == "str"
            var ok = true
            if isNum(l) and isNum(r) {
                ok = compareOp(op, num(l), num(r), true)
            } elif ls and rs {
                ok = compareOp(op, l, r, false)
            } elif ls and isNum(r) {
                ok = compareOp(op, stringToDouble(l, env), num(r), true)
            } elif isNum(l) and rs {
                ok = compareOp(op, num(l), stringToDouble(r, env), true)
            } else {
                throw RuntimeError(
                    f"Can't mix different types in Comparison. Left operand [{typeNameOf(l)}] right operand [{typeNameOf(r)}]"
                )
            }
            if not ok { return 0.0 }
            l = r
        }
        return 1.0
    }
}

class IfExpr extends Expr {
    pub var cond: Expr
    pub var thenExpr: Expr
    pub var elseExpr: Expr

    pub fn init(self, cond: Expr, thenExpr: Expr, elseExpr: Expr) {
        self.cond = cond
        self.thenExpr = thenExpr
        self.elseExpr = elseExpr
    }

    pub fn evaluate(self, env: ScriptEnv) -> any {
        let v = self.cond.evaluate(env)
        var valid = false
        if typeNameOf(v) == "str" {
            valid = v.len() > 0
        } elif isNum(v) {
            valid = num(v) != 0.0
        } else {
            throw RuntimeError("Any::cast failed because it is empty")
        }
        return if valid { self.thenExpr.evaluate(env) } else { self.elseExpr.evaluate(env) }
    }
}

fn cppName(v: any) -> str {
    let k = typeNameOf(v)
    return match k {
        "int" => "long",
        "float" => "double",
        "str" => "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >",
        _ => k,
    }
}

fn numericFailure(guarded: bool, key: str, value: any, dst: any, reason: str) -> int {
    if guarded {
        throw RuntimeError(
            f"Error assigning a value to entry [{key}] with type [{cppName(dst)}]. \nThe right operand has type [{cppName(value)}] and can't be converted to [{cppName(dst)}]"
        )
    }
    throw ValueError(reason)
}

fn copyInto(value: any, dst: any, key: str, guarded: bool) -> any {
    let dk = typeNameOf(dst)
    let vk = typeNameOf(value)
    if dk == vk { return value }
    if isNum(value) and isNum(dst) {
        if dk == "int" {
            if vk == "bool" { return if value { 1 } else { 0 } }
            let x = num(value)
            if x != float(int(x)) {
                numericFailure(
                    guarded,
                    key,
                    value,
                    dst,
                    "Invalid floating point to integer conversion"
                )
            }
            return int(x)
        }
        if dk == "bool" {
            if vk == "int" and value != 0 and value != 1 {
                numericFailure(guarded, key, value, dst, "Implicit casting to bool is not allowed")
            }
            return num(value) != 0.0
        }
        return num(value)
    }
    numericFailure(guarded, key, value, dst, "Any::copyInto fails")
    return value
}

class Assignment extends Expr {
    pub var lhs: Expr
    pub var op: str
    pub var rhs: Expr
    pub var named: bool
    pub var targetName: str

    pub fn init(self, lhs: Expr, op: str, rhs: Expr) {
        self.lhs = lhs
        self.op = op
        self.rhs = rhs
        self.named = false
        self.targetName = ""
        if lhs is Name {
            self.named = true
            self.targetName = lhs.name
        }
    }

    pub fn evaluate(self, env: ScriptEnv) -> any {
        if not self.named { throw RuntimeError("Assignment left operand not a blackboard entry") }
        let key = self.targetName
        var entry = env.vars.getEntry(key)
        if entry is null {
            if self.op == ":=" {
                env.vars.createEntry(key, PortInfo(PortDirection.INOUT))
                entry = env.vars.getEntry(key)
            } else {
                throw RuntimeError(
                    f"The blackboard entry [{key}] doesn't exist, yet.\nIf you want to create a new one, use the operator [:=] instead of [=]"
                )
            }
        }
        let value = self.rhs.evaluate(env)
        if value is null { throw RuntimeError(notInit("right", self.op)) }
        let dst = entry.value
        if self.op == ":=" or self.op == "=" {
            if dst is null {
                entry.value = value
            } elif typeNameOf(value) == "str" and typeNameOf(dst) != "str" {
                let conv = entry.info.converter()
                if conv is not null {
                    entry.value = conv(value)
                } elif isNum(dst) {
                    entry.value = stringToDouble(value, env)
                } else {
                    throw RuntimeError(
                        f"Error assigning a value to entry [{key}] with type [{cppName(dst)}]. \nThe right operand is a string, can't convert to {cppName(dst)}"
                    )
                }
            } else {
                entry.value = copyInto(value, dst, key, true)
            }
        } else {
            if dst is null { throw RuntimeError(notInit("left", self.op)) }
            var temp = dst
            if isNum(value) {
                if not isNum(dst) {
                    throw RuntimeError(
                        "This Assignment operator can't be used with a non-numeric type"
                    )
                }
                let a = num(dst)
                let b = num(value)
                if self.op == "+=" {
                    temp = a + b
                } elif self.op == "-=" {
                    temp = a - b
                } elif self.op == "*=" {
                    temp = a * b
                } else {
                    temp = divide(a, b)
                }
            } elif typeNameOf(value) == "str" {
                if self.op != "+=" { throw RuntimeError("Operator not supported for strings") }
                temp = str(dst) + value
            }
            entry.value = copyInto(temp, dst, key, false)
        }
        entry.touch()
        entry.notifyUpdated()
        return entry.value
    }
}

let MAX_DEPTH: int = 256

fn binaryPower(kind: str) -> int {
    return match kind {
        ":=" => 2,
        "=" => 2,
        "+=" => 2,
        "-=" => 2,
        "*=" => 2,
        "/=" => 2,
        "?" => 4,
        "||" => 6,
        "&&" => 8,
        "==" => 10,
        "!=" => 10,
        "<" => 10,
        ">" => 10,
        "<=" => 10,
        ">=" => 10,
        "|" => 12,
        "^" => 12,
        "&" => 14,
        "+" => 16,
        "-" => 16,
        ".." => 16,
        "*" => 18,
        "/" => 18,
        _ => -1,
    }
}

fn isComparisonKind(kind: str) -> bool {
    return kind == "==" or
        kind == "!=" or
        kind == "<" or
        kind == ">" or
        kind == "<=" or
        kind == ">="
}

fn isAssignmentKind(kind: str) -> bool {
    return kind == ":=" or
        kind == "=" or
        kind == "+=" or
        kind == "-=" or
        kind == "*=" or
        kind == "/="
}

class Parser {
    pub var tokens: list[Token]
    pub var current: int
    pub var depth: int
    pub var height: int

    pub fn init(self, tokens: list[Token]) {
        self.tokens = tokens
        self.current = 0
        self.depth = 0
        self.height = 0
    }

    pub fn peek(self) -> Token { return self.tokens[self.current] }

    pub fn advance(self) -> Token {
        let tok = self.tokens[self.current]
        if tok.kind != "end" { self.current += 1 }
        return tok
    }

    pub fn expect(self, kind: str, msg: str) -> Token {
        if self.peek().kind != kind {
            throw RuntimeError(
                f"Parse error at position {self.peek().pos}: {msg} (got '{self.peek().text}')"
            )
        }
        return self.advance()
    }

    pub fn parseAll(self) -> list[Expr] {
        var stmts: list[Expr] = []
        while self.peek().kind != "end" {
            stmts.push(self.parseExpr(0))
            while self.peek().kind == ";" { self.advance() }
        }
        return stmts
    }

    pub fn parsePrefix(self) -> Expr {
        let tok = self.peek()
        let kind = tok.kind
        self.height = 1
        if kind == "-" or kind == "~" or kind == "!" {
            self.advance()
            let operand = self.parseExpr(20)
            self.height = self.combinedHeight(0)
            return Unary(kind, operand)
        }
        if kind == "(" {
            self.advance()
            let inner = self.parseExpr(0)
            self.expect(")", "expected ')'")
            return inner
        }
        if kind == "bool" {
            self.advance()
            return Literal(if tok.text == "true" { 1.0 } else { 0.0 })
        }
        if kind == "int" {
            self.advance()
            let hex = tok.text.len() > 2 and
                tok.text[0] == "0" and
                (tok.text[1] == "x" or tok.text[1] == "X")
            try {
                let value = if hex { int(tok.text, 16) } else { int(tok.text) }
                return Literal(value)
            } catch _e: Error {
                throw RuntimeError(
                    f"Integer literal '{tok.text}' at position {tok.pos} is out of range for a 64-bit integer"
                )
            }
        }
        if kind == "real" {
            self.advance()
            return Literal(float(tok.text))
        }
        if kind == "string" {
            self.advance()
            return Literal(tok.text)
        }
        if kind == "ident" {
            self.advance()
            return Name(tok.text)
        }
        if kind == "error" {
            throw RuntimeError(f"Invalid token '{tok.text}' at position {tok.pos}")
        }
        throw RuntimeError(f"Expected operand at position {tok.pos} (got '{tok.text}')")
    }

    pub fn parseExpr(self, minBP: int) -> Expr {
        self.depth += 1
        if self.depth > MAX_DEPTH {
            throw RuntimeError(
                f"Parse error at position {self.peek().pos}: expression nesting is too deep (limit {MAX_DEPTH})"
            )
        }
        var left = self.parsePrefix()
        var leftHeight = self.height
        while true {
            let kind = self.peek().kind
            let lbp = binaryPower(kind)
            if lbp < 0 or lbp < minBP { break }
            if isAssignmentKind(kind) {
                self.advance()
                left = Assignment(left, kind, self.parseExpr(0))
                leftHeight = self.combinedHeight(leftHeight)
                break
            }
            if kind == "?" {
                self.advance()
                let thenExpr = self.parseExpr(0)
                let thenHeight = self.height
                self.expect(":", "expected ':' in ternary expression")
                left = IfExpr(left, thenExpr, self.parseExpr(4))
                self.height = if thenHeight > self.height { thenHeight } else { self.height }
                leftHeight = self.combinedHeight(leftHeight)
                break
            }
            if isComparisonKind(kind) {
                let cmp = Comparison(left)
                var maxHeight = 0
                while isComparisonKind(self.peek().kind) {
                    cmp.ops.push(self.advance().kind)
                    cmp.operands.push(self.parseExpr(11))
                    if self.height > maxHeight { maxHeight = self.height }
                }
                self.height = maxHeight
                left = cmp
                leftHeight = self.combinedHeight(leftHeight)
                continue
            }
            self.advance()
            let right = self.parseExpr(lbp + 1)
            left = Binary(left, kind, right)
            leftHeight = self.combinedHeight(leftHeight)
        }
        self.depth -= 1
        self.height = leftHeight
        return left
    }

    pub fn combinedHeight(self, lhsHeight: int) -> int {
        let h = (if lhsHeight > self.height { lhsHeight } else { self.height }) + 1
        if h > MAX_DEPTH {
            throw RuntimeError(
                f"Parse error at position {self.peek().pos}: expression is too long or too deeply nested (limit {MAX_DEPTH} levels)"
            )
        }
        return h
    }
}

#: A parsed script. `run` evaluates every statement and returns the value of the last.
pub class ScriptFunction {
    pub var source: str
    pub var statements: list[Expr]

    pub fn init(self, source: str, statements: list[Expr]) {
        self.source = source
        self.statements = statements
    }

    pub fn run(self, env: ScriptEnv) -> any {
        try {
            var last: any = null
            for stmt in self.statements { last = stmt.evaluate(env) }
            return last
        } catch err: RuntimeError {
            throw RuntimeError(f"Error in script [{self.source}]\n{err.message}")
        }
    }

    #: The result of `run` as a boolean condition.
    pub fn runBool(self, env: ScriptEnv) -> bool {
        let v = self.run(env)
        if v is null { throw RuntimeError("Any::cast failed because it is empty") }
        if typeNameOf(v) == "str" {
            return parseFloat(v) != 0.0
        }
        return num(v) != 0.0
    }
}

#: Parse a script. On failure the result carries the message instead of a function.
pub fn parseScript(script: str) -> Result {
    try {
        let statements = Parser(tokenize(script)).parseAll()
        if statements.len() == 0 { return Result(false, null, "Empty Script") }
        return Result(true, ScriptFunction(script, statements))
    } catch err: RuntimeError {
        return Result(false, null, err.message)
    }
}

#: Parse and run a script in one step; the result carries the value or the error message.
pub fn parseScriptAndExecute(env: ScriptEnv, script: str) -> Result {
    let parsed = parseScript(script)
    if not parsed.ok { return parsed }
    try {
        return Result(true, parsed.value.run(env))
    } catch err: RuntimeError {
        return Result(false, null, err.message)
    }
}

#: Check that a script parses.
pub fn validateScript(script: str) -> Result {
    let parsed = parseScript(script)
    if parsed.ok { return Result(true) }
    return parsed
}
