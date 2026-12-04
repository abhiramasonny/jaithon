#: A tour of the language through one small real program: an interpreter for a tiny expression
#: language with variables, functions and closures.
#:
#:     jaithon run examples/tour/main.jai             # runs the demo script
#:     jaithon run examples/tour/main.jai -- repl     # interactive prompt
from std.os import argv
import std.math
from std.time import Instant

enum Token { Num(value: float), Name(text: str), Op(text: str), End }

class SyntaxError extends Error {
    pub fn init(self, message: str) { Error.init(self, message) }
}

class EvalError extends Error {
    pub fn init(self, message: str) { Error.init(self, message) }
}

fn tokenize(source: str) -> list[Token] {
    var tokens: list[Token] = []
    var i = 0
    while i < source.len() {
        let c = source[i]
        if c == " " or c == "\t" {
            i += 1
        } elif c.is_digit() or c == "." and i + 1 < source.len() and source[i + 1].is_digit() {
            var j = i
            while j < source.len() and (source[j].is_digit() or source[j] == ".") { j += 1 }
            tokens.push(Token.Num(source.slice(i, j).to_float() ?? 0.0))
            i = j
        } elif c.is_alpha() or c == "_" {
            var j = i
            while j < source.len() and (source[j].is_alnum() or source[j] == "_") { j += 1 }
            tokens.push(Token.Name(source.slice(i, j)))
            i = j
        } elif i + 1 < source.len() and ["=>", "**", "==", "|>"].contains(source.slice(i, i + 2)) {
            tokens.push(Token.Op(source.slice(i, i + 2)))
            i += 2
        } elif "+-*/%(),=<>".contains(c) {
            tokens.push(Token.Op(c))
            i += 1
        } else {
            throw SyntaxError(f"unexpected character '{c}' at column {i + 1}")
        }
    }
    tokens.push(Token.End)
    return tokens
}

enum Expr {
    Num(value: float),
    Var(name: str),
    Binary(op: str, left: Expr, right: Expr),
    Neg(inner: Expr),
    Call(callee: Expr, args: list[Expr]),
    Lambda(params: list[str], body: Expr),
    Let(name: str, value: Expr),
}

class Parser {
    let tokens: list[Token]
    var at: int

    fn init(self, tokens: list[Token]) {
        self.tokens = tokens
        self.at = 0
    }

    fn peek(self) -> Token { return self.tokens[self.at] }

    fn advance(self) -> Token {
        let t = self.tokens[self.at]
        self.at += 1
        return t
    }

    fn is_op(self, text: str) -> bool {
        return match self.peek() {
            Token.Op(t) => t == text,
            _ => false,
        }
    }

    fn expect(self, text: str) -> void {
        if not self.is_op(text) { throw SyntaxError(f"expected '{text}'") }
        let _skip = self.advance()
    }

    pub fn statement(self) -> Expr {
        let start = self.at
        if self.at_name() {
            let name = self.name_text()
            if self.is_op("=") {
                let _eq = self.advance()
                return Expr.Let(name, self.pipeline())
            }
            self.at = start
        }
        return self.pipeline()
    }

    fn pipeline(self) -> Expr {
        var left = self.comparison()
        while self.is_op("|>") {
            let _skip = self.advance()
            let callee = self.comparison()
            left = Expr.Call(callee, [left])
        }
        return left
    }

    fn comparison(self) -> Expr {
        var left = self.sum()
        while self.is_op("<") or self.is_op(">") or self.is_op("==") {
            let op = self.op_text()
            left = Expr.Binary(op, left, self.sum())
        }
        return left
    }

    fn sum(self) -> Expr {
        var left = self.product()
        while self.is_op("+") or self.is_op("-") {
            let op = self.op_text()
            left = Expr.Binary(op, left, self.product())
        }
        return left
    }

    fn product(self) -> Expr {
        var left = self.unary()
        while self.is_op("*") or self.is_op("/") or self.is_op("%") {
            let op = self.op_text()
            left = Expr.Binary(op, left, self.unary())
        }
        return left
    }

    fn unary(self) -> Expr {
        if self.is_op("-") {
            let _skip = self.advance()
            return Expr.Neg(self.unary())
        }
        return self.power()
    }

    fn power(self) -> Expr {
        let base = self.call()
        if self.is_op("**") {
            let _skip = self.advance()
            return Expr.Binary("**", base, self.unary())
        }
        return base
    }

    fn call(self) -> Expr {
        var callee = self.atom()
        while self.is_op("(") {
            let _open = self.advance()
            var args: list[Expr] = []
            if not self.is_op(")") {
                args.push(self.pipeline())
                while self.is_op(",") {
                    let _comma = self.advance()
                    args.push(self.pipeline())
                }
            }
            self.expect(")")
            callee = Expr.Call(callee, args)
        }
        return callee
    }

    fn atom(self) -> Expr {
        let t = self.advance()
        return match t {
            Token.Num(v) => Expr.Num(v),
            Token.Name(n) if self.is_op("=>") => self.lambda([n]),
            Token.Name(n) => Expr.Var(n),
            Token.Op("(") => self.group(),
            Token.Op(o) => throw SyntaxError(f"unexpected '{o}'"),
            Token.End => throw SyntaxError("unexpected end of input"),
        }
    }

    fn group(self) -> Expr {
        let start = self.at
        var params: list[str] = []
        while self.at_name() {
            params.push(self.name_text())
            if not self.is_op(",") { break }
            let _comma = self.advance()
        }
        if self.is_op(")") {
            let _close = self.advance()
            if self.is_op("=>") { return self.lambda(params) }
        }
        self.at = start
        let inner = self.pipeline()
        self.expect(")")
        return inner
    }

    fn lambda(self, params: list[str]) -> Expr {
        self.expect("=>")
        return Expr.Lambda(params, self.pipeline())
    }

    fn at_name(self) -> bool {
        return match self.peek() {
            Token.Name(_n) => true,
            _ => false,
        }
    }

    fn name_text(self) -> str {
        return match self.advance() {
            Token.Name(n) => n,
            _ => "",
        }
    }

    fn op_text(self) -> str {
        return match self.advance() {
            Token.Op(t) => t,
            _ => "",
        }
    }
}

trait Callable {
    fn arity(self) -> int

    fn apply(self, args: list[any]) -> any
}

class Builtin: Callable {
    let name: str
    let params: int
    let body: fn(list[any]) -> any

    fn init(self, name: str, params: int, body: fn(list[any]) -> any) {
        self.name = name
        self.params = params
        self.body = body
    }

    pub fn arity(self) -> int { return self.params }

    pub fn apply(self, args: list[any]) -> any { return self.body(args) }

    fn __str__(self) -> str { return f"<builtin {self.name}>" }
}

class Closure: Callable {
    let params: list[str]
    let body: Expr
    let env: Env

    fn init(self, params: list[str], body: Expr, env: Env) {
        self.params = params
        self.body = body
        self.env = env
    }

    pub fn arity(self) -> int { return self.params.len() }

    pub fn apply(self, args: list[any]) -> any {
        let frame = Env(self.env)
        for (name, value) in self.params.zip(args) { frame.define(name, value) }
        return evaluate(self.body, frame)
    }

    fn __str__(self) -> str { return f"<fn({', '.join(self.params)})>" }
}

class Env {
    let parent: Env?
    var values: dict[str, any]

    fn init(self, parent: Env? = null) {
        self.parent = parent
        self.values = {}
    }

    pub fn define(self, name: str, value: any) -> void { self.values[name] = value }

    pub fn lookup(self, name: str) -> any {
        if self.values.contains(name) { return self.values[name] }
        let p = self.parent
        if p == null { throw EvalError(f"unknown name '{name}'") }
        return p.lookup(name)
    }
}

fn number(v: any, what: str) -> float {
    if v is float { return v }
    if v is int { return float(v) }
    throw EvalError(f"{what} needs a number, got {v}")
}

fn evaluate(e: Expr, env: Env) -> any {
    return match e {
        Expr.Num(v) => v,
        Expr.Var(n) => env.lookup(n),
        Expr.Neg(inner) => -number(evaluate(inner, env), "-"),
        Expr.Let(name, value) => {
            let v = evaluate(value, env)
            env.define(name, v)
            v
        }
        Expr.Lambda(params, body) => Closure(params, body, env),
        Expr.Call(Expr.Var("if"), args) if args.len() == 3 => lazy_if(args, env),
        Expr.Call(callee, args) => call_value(evaluate(callee, env), [evaluate(a, env) for a in args]),
        Expr.Binary(op, left, right) => binary(op, evaluate(left, env), evaluate(right, env)),
    }
}

fn lazy_if(args: list[Expr], env: Env) -> any {
    let chosen = if number(evaluate(args[0], env), "if") != 0.0 { args[1] } else { args[2] }
    return evaluate(chosen, env)
}

fn binary(op: str, l: any, r: any) -> any {
    let a = number(l, op)
    let b = number(r, op)
    return match op {
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "/" => if b == 0.0 {
            throw EvalError("division by zero")
        } else {
            a / b
        },
        "%" => a % b,
        "**" => a ** b,
        "<" => if a < b {
            1.0
        } else {
            0.0
        },
        ">" => if a > b {
            1.0
        } else {
            0.0
        },
        "==" => if a == b {
            1.0
        } else {
            0.0
        },
        _ => throw EvalError(f"unknown operator {op}"),
    }
}

fn call_value(f: any, args: list[any]) -> any {
    if not f is Callable { throw EvalError(f"{f} is not callable") }
    let callable: Callable = f
    if callable.arity() >= 0 and callable.arity() != args.len() {
        throw EvalError(f"{f} takes {callable.arity()} arguments, got {args.len()}")
    }
    return callable.apply(args)
}

fn prelude() -> Env {
    let env = Env()
    env.define("pi", math.PI)
    env.define("sqrt", Builtin("sqrt", 1, |a| math.sqrt(number(a[0], "sqrt"))))
    env.define("sin", Builtin("sin", 1, |a| math.sin(number(a[0], "sin"))))
    env.define("sum", Builtin("sum", -1, |a| a.reduce(0.0, |acc, x| acc + number(x, "sum"))))
    return env
}

fn show(v: any) -> str {
    if v is float and v == math.floor(v) and math.fabs(v) < 1e15 { return f"{int(v)}" }
    return f"{v}"
}

fn run_line(line: str, env: Env) -> str {
    try {
        return show(evaluate(Parser(tokenize(line)).statement(), env))
    } catch e: SyntaxError {
        return f"syntax error: {e.message}"
    } catch e: EvalError {
        return f"error: {e.message}"
    }
}

let DEMO = [
    "1 + 2 * 3 ** 2",
    "area = r => pi * r ** 2",
    "area(2)",
    "hyp = (a, b) => sqrt(a * a + b * b)",
    "hyp(3, 4)",
    "adder = n => x => x + n",
    "add10 = adder(10)",
    "5 |> add10 |> sqrt",
    "fact = n => if(n < 2, 1, n * fact(n - 1))",
    "fact(20)",
    "sum(1, 2, 3, 4)",
    "1 / 0",
    "hyp(3)",
    "2 +",
]

fn fact_check(env: Env) -> void {
    let started = Instant.now()
    var total = 0.0
    for n in 0..2000 { total += number(call_value(env.lookup("hyp"), [float(n), 1.0]), "hyp") }
    let ms = started.elapsed().to_millis()
    print(
        f"\n2000 calls of hyp through this interpreter: {ms:.2f} ms, {ms * 1000.0 / 2000.0:.2f} us each (sum {total:.1f})"
    )
}

fn main() -> int {
    let env = prelude()
    let args = argv()
    if args.len() > 0 and args[args.len() - 1] == "repl" {
        print("tiny expression language; empty line quits")
        loop {
            let line = input("> ").strip()
            if line == "" { break }
            print(run_line(line, env))
        }
        return 0
    }
    for line in DEMO { print(f"{line:<42} -> {run_line(line, env)}") }
    fact_check(env)
    return 0
}
