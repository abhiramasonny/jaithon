# SymForce-generated EKF2 C++ (python/ekf_derivation/generated/*.h) to float32 Jaithon, keeping every operation and
# its order. Run: uv run --no-project --with numpy python sym2jai.py <header.h>... > out.jai
import re
import sys

import numpy as np

TOKEN = re.compile(
    r"\s*(std::\w+|math::\w+<Scalar>|\d+\.\d*(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?|\w+|[-+*/(),<>])"
)


def tokenize(text):
    out, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise SyntaxError(text[pos : pos + 40])
        out.append(m.group(1))
        pos = m.end()
    return out


class Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, want=None):
        tok = self.t[self.i]
        if want is not None and tok != want:
            raise SyntaxError(f"expected {want}, got {tok} in {' '.join(self.t)}")
        self.i += 1
        return tok

    def expr(self):
        return self.compare()

    def compare(self):
        a = self.additive()
        while self.peek() in ("<", ">"):
            op = self.take()
            a = ("cmp", op, a, self.additive())
        return a

    def additive(self):
        a = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            a = ("bin", op, a, self.term())
        return a

    def term(self):
        a = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            a = ("bin", op, a, self.unary())
        return a

    def unary(self):
        if self.peek() == "-":
            self.take()
            return ("neg", self.unary())
        if self.peek() == "+":
            self.take()
            return self.unary()
        return self.primary()

    def args(self):
        self.take("(")
        out = [self.expr()]
        while self.peek() == ",":
            self.take()
            out.append(self.expr())
        self.take(")")
        return out

    def primary(self):
        tok = self.take()
        if tok == "(":
            e = self.expr()
            self.take(")")
            return e
        if tok == "Scalar":
            (a,) = self.args()
            return ("scalar", a)
        if tok.startswith("std::"):
            return ("call", tok[5:], self.args())
        if tok.startswith("math::"):
            return ("call", tok[6:-8], self.args())
        if re.match(r"\d", tok):
            if re.fullmatch(r"\d+", tok):
                return ("num", int(tok), "i")
            return ("num", float(tok), "d")
        if self.peek() == "(":
            a = self.args()
            return ("idx", tok, a)
        return ("var", tok)


class Emitter:
    def __init__(self, mats, sizes):
        self.mats = mats
        self.sizes = sizes
        self.loads = {}

    def lit(self, v):
        s = repr(float(np.float32(v)))
        return s if "e" in s or "." in s or "inf" in s else s + ".0"

    def fold(self, node):
        kind = node[0]
        if kind == "bin":
            a, b = self.fold(node[2]), self.fold(node[3])
            if a[0] == "num" and b[0] == "num":
                if "d" in (a[2], b[2]):
                    raise SyntaxError("double literal arithmetic")
                if a[2] == "i" and b[2] == "i":
                    raise SyntaxError("integer literal arithmetic")
                x, y = np.float32(a[1]), np.float32(b[1])
                ops = {"+": x + y, "-": x - y, "*": x * y, "/": x / y}
                return ("num", np.float32(ops[node[1]]), "f")
            return ("bin", node[1], a, b)
        if kind == "neg":
            a = self.fold(node[1])
            if a[0] == "num":
                return ("num", -a[1], a[2])
            return ("neg", a)
        if kind == "call":
            return ("call", node[1], [self.fold(x) for x in node[2]])
        if kind == "cmp":
            return ("cmp", node[1], self.fold(node[2]), self.fold(node[3]))
        if kind == "scalar":
            a = self.fold(node[1])
            return ("num", np.float32(a[1]), "f") if a[0] == "num" else a
        return node

    def sign(self, node):
        if (
            node[0] == "bin"
            and node[1] == "-"
            and node[2][0] == "cmp"
            and node[3][0] == "cmp"
        ):
            p, q = node[2], node[3]
            if (
                p[1] == ">"
                and q[1] == "<"
                and p[2] == q[2]
                and p[3] == ("num", 0, "i")
                and q[3] == ("num", 0, "i")
            ):
                return p[2]
        return None

    def emit(self, node):
        kind = node[0]
        if kind == "num":
            if node[2] == "d":
                raise SyntaxError("double literal")
            return self.lit(node[1])
        if kind == "var":
            return {"R": "R"}.get(node[1], node[1].replace("_tmp", "t"))
        if kind == "idx":
            name, (i, j) = node[1], node[2]
            i, j = i[1], j[1]
            rows, cols = self.sizes[name]
            k = i * cols + j
            local = f"{name.lower()}_{i}_{j}" if cols > 1 else f"{name.lower()}_{i}"
            self.loads[local] = (name, k)
            return local
        if kind == "neg":
            return f"(-{self.emit(node[1])})"
        if kind == "bin":
            s = self.sign(node)
            if s is not None:
                return f"_sgn({self.emit(s)})"
            a, b = self.emit(node[2]), self.emit(node[3])
            if node[1] == "/":
                return f"_div({a}, {b})"
            return f"({a} {node[1]} {b})"
        if kind == "call":
            fn = node[1]
            args = node[2]
            if fn == "pow":
                if args[1][0] == "num" and float(args[1][1]) == -0.5:
                    return f"_rsqrtf({self.emit(args[0])})"
                if args[1][0] != "num" or float(args[1][1]) != 2.0:
                    raise SyntaxError("pow with exponent other than 2 or -1/2")
                return f"_sq({self.emit(args[0])})"
            names = {
                "sqrt": "_sqrt",
                "atan2": "_atan2f",
                "sin": "_sinf",
                "cos": "_cosf",
                "fabs": "_fabsf",
                "min": "_min",
            }
            return f"{names[fn]}({', '.join(self.emit(a) for a in args)})"
        raise SyntaxError(str(node))


SIG = re.compile(
    r"template <typename Scalar>\s*(?P<ret>[\w:<>, ]+?)\s+(?P<name>\w+)\((?P<args>.*?)\)\s*\{",
    re.S,
)
MAT = re.compile(r"matrix::Matrix<Scalar,\s*(\d+),\s*(\d+)>")


def snake(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def translate(path):
    text = open(path).read()
    m = SIG.search(text)
    fname = "sym_" + snake(m.group("name"))
    args = [
        a.strip()
        for a in re.split(
            r",\s*(?=const|matrix|Scalar)", " ".join(m.group("args").split())
        )
    ]
    params, outs, sizes = [], [], {}
    for a in args:
        a = a.replace("= nullptr", "").strip()
        name = a.split()[-1].lstrip("&*")
        mm = MAT.search(a)
        if "*" in a:
            outs.append(name)
            params.append(f"o_{name}: int")
            if mm:
                sizes["_" + name.lower()] = (int(mm.group(1)), int(mm.group(2)))
        elif mm:
            sizes[name] = (int(mm.group(1)), int(mm.group(2)))
            params.append(f"{name.lower()}: int")
        else:
            params.append(f"{name}: f32")
    ret = MAT.search(m.group("ret"))
    if ret:
        params.append("o_res: int")
        sizes["_res"] = (int(ret.group(1)), int(ret.group(2)))
    body = text[m.end() :]
    body = body[: body.index("}  // NOLINT")]
    body = re.sub(r"//[^\n]*", "", body)
    body = re.sub(r"\(void\)\w+;", "", body)
    em = Emitter(None, sizes)

    def outoff(target):
        if target == "_res":
            return "o_res"
        for orig in outs:
            if "_" + orig.lower() == target:
                return "o_" + orig
        raise SyntaxError(target)

    lines = []
    current = None
    for stmt in body.split(";"):
        s = " ".join(stmt.split())
        s = s.replace("{", "").replace("}", "").strip()
        s = re.sub(r"^if \(\w+ != nullptr\)\s*", "", s)
        if not s or s.startswith("return "):
            continue
        if s.startswith("matrix::Matrix<Scalar") and "_res" in s and "=" not in s:
            current = "_res"
            continue
        dm = re.match(r"(?:Scalar|matrix::Matrix<[^>]*>)& (_\w+) = \(\*(\w+)\)$", s)
        if dm:
            current = dm.group(1)
            continue
        if s.endswith(".setZero()"):
            target = s[: -len(".setZero()")]
            rows, cols = sizes[target]
            lines.append(
                f"    for k in 0..{rows * cols} {{ f[{outoff(target)} + k] = 0.0 }}"
            )
            continue
        lhs, rhs = [x.strip() for x in s.split("=", 1)]
        e = em.fold(Parser(tokenize(rhs)).expr())
        code = em.emit(e)
        tm = re.match(r"const Scalar (_tmp\d+)$", lhs)
        if tm:
            lines.append(f"    let {tm.group(1).replace('_tmp', 't')}: f32 = {code}")
            continue
        im = re.match(r"(_\w+)\((\d+), (\d+)\)$", lhs)
        if im:
            target = im.group(1)
            rows, cols = sizes[target]
            k = int(im.group(2)) * cols + int(im.group(3))
            lines.append(f"    f[{outoff(target)} + {k}] = {code}")
            continue
        sm = re.match(r"(_\w+)$", lhs)
        if sm:
            target = sm.group(1)
            lines.append(f"    let {target[1:]}_v: f32 = {code}")
            lines.append(f"    f[{outoff(target)}] = {target[1:]}_v")
            continue
        raise SyntaxError(s)
    fixed = []
    for line in lines:
        fixed.append(line)
    head = [f"fn {fname}(f: list[float], {', '.join(params)}) -> void {{"]
    for local, (name, k) in sorted(em.loads.items(), key=lambda x: (x[1][0], x[1][1])):
        head.append(f"    let {local}: f32 = f[{name.lower()} + {k}]")
    return "\n".join(head + fixed + ["}"])


def main():
    print("\n\n".join(translate(p) for p in sys.argv[1:]))


main()
