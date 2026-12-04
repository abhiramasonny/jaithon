"""Object programs for the typed-tier fuzzer: a small class hierarchy and `@compile` functions
over instances, lists of instances and int-keyed dicts (field reads and writes, dispatch over
subclasses, null tests, dict lookups), called with adversarial arguments: subclasses, the same
object twice, wrong classes in dicts, ints stored into float fields through `any`, empty lists.
Every call is wrapped so an exception prints its class and message, and every object is printed
after each call, so a lost or extra store shows up."""

FIELDS = [("a", "int"), ("x", "float"), ("on", "bool")]


class ObjGen:
    def __init__(self, rng):
        self.r = rng
        self.serial = 0
        self.helpers = None
        self.fns = []

    def pick(self, xs):
        return self.r.choice(xs)

    def ilit(self):
        if self.r.random() < 0.85:
            return str(self.r.randint(-5, 12))
        return self.pick(
            ["4611686018427387904", "9223372036854775807", "-9223372036854775807"]
        )

    def flit(self):
        return self.pick(["0.0", "0.5", "1.5", "-2.0", "0.25", "3.0", "1e300"])

    def iexpr(self, scope, d=0):
        ints = [n for n, t in scope if t == "int"]
        r = self.r.random()
        if d >= 2 or r < 0.35:
            return self.pick(ints) if ints and self.r.random() < 0.7 else self.ilit()
        if r < 0.75:
            op = self.pick(["+", "-", "*", "+%", "*%", "//", "%", "&", "^"])
            return f"({self.iexpr(scope, d + 1)} {op} {self.iexpr(scope, d + 1)})"
        if r < 0.9:
            return f"(if {self.bexpr(scope, d + 1)} {{ {self.iexpr(scope, d + 1)} }} else {{ {self.iexpr(scope, d + 1)} }})"
        return f"int({self.fexpr(scope, d + 1)})"

    def fexpr(self, scope, d=0):
        floats = [n for n, t in scope if t == "float"]
        r = self.r.random()
        if d >= 2 or r < 0.4:
            return (
                self.pick(floats) if floats and self.r.random() < 0.7 else self.flit()
            )
        if r < 0.85:
            op = self.pick(["+", "-", "*", "/"])
            return f"({self.fexpr(scope, d + 1)} {op} {self.fexpr(scope, d + 1)})"
        return f"float({self.iexpr(scope, d + 1)})"

    def bexpr(self, scope, d=0):
        bools = [n for n, t in scope if t == "bool"]
        r = self.r.random()
        if d >= 2 or r < 0.3:
            return (
                self.pick(bools)
                if bools and self.r.random() < 0.6
                else self.pick(["true", "false"])
            )
        if r < 0.6:
            return f"({self.iexpr(scope, d + 1)} {self.pick(['<', '<=', '==', '!=', '>'])} {self.iexpr(scope, d + 1)})"
        if r < 0.8:
            return f"({self.fexpr(scope, d + 1)} {self.pick(['<', '>='])} {self.fexpr(scope, d + 1)})"
        return f"not {self.bexpr(scope, d + 1)}"

    def expr(self, ty, scope):
        if ty == "int":
            return self.iexpr(scope)
        if ty == "float":
            return self.fexpr(scope)
        return self.bexpr(scope)

    def obj_scope(self, o, scope):
        return scope + [(f"{o}.{f}", t) for f, t in FIELDS]

    def body(self, o, scope, n, ind, calls=True):
        out = []
        pad = "    " * ind
        for _ in range(n):
            r = self.r.random()
            sc = self.obj_scope(o, scope)
            if r < 0.45:
                f, t = self.pick(FIELDS)
                if t != "bool" and self.r.random() < 0.4:
                    op = self.pick(["+=", "-=", "*="])
                    out.append(f"{pad}{o}.{f} {op} {self.expr(t, sc)}")
                else:
                    out.append(f"{pad}{o}.{f} = {self.expr(t, sc)}")
            elif r < 0.65:
                out.append(f"{pad}if {self.bexpr(sc)} {{")
                f, t = self.pick(FIELDS)
                out.append(f"{pad}    {o}.{f} = {self.expr(t, sc)}")
                out.append(f"{pad}}}")
            elif r < 0.8 and calls:
                out.append(f"{pad}acc += {o}.m0({self.iexpr(sc)})")
            else:
                out.append(f"{pad}acc += {self.iexpr(sc)}")
        return out

    def classes(self):
        n = self.r.randint(1, 3)
        src = []
        src.append("class Base {")
        for f, t in FIELDS:
            src.append(f"    pub var {f}: {t}")
        src.append("    pub var nxt: Base?")
        src.append("")
        src.append("    pub fn init(self, a: int, x: float) {")
        src.append("        self.a = a")
        src.append("        self.x = x")
        src.append("        self.on = a % 2 == 0")
        src.append("        self.nxt = null")
        src.append("    }")
        src.append("")
        src.append(self.method("Base"))
        src.append("}")
        self.subs = []
        for k in range(n):
            name = f"Sub{k}"
            parent = self.pick(["Base"] + self.subs)
            self.subs.append(name)
            src.append("")
            src.append(f"class {name} extends {parent} {{")
            src.append(f"    pub var y{k}: float")
            src.append("")
            src.append("    pub fn init(self, a: int, x: float) {")
            src.append("        super.init(a, x)")
            src.append(f"        self.y{k} = x * 2.0")
            src.append("    }")
            if self.r.random() < 0.7:
                src.append("")
                src.append(self.method(name, f"y{k}"))
            src.append("}")
        src.append("")
        src.append("class Other {")
        src.append("    pub var a: int")
        src.append("    pub var x: float")
        src.append("    pub var on: bool")
        src.append("")
        src.append("    pub fn init(self) {")
        src.append("        self.a = 7")
        src.append("        self.x = 0.5")
        src.append("        self.on = true")
        src.append("    }")
        src.append("}")
        return "\n".join(src)

    def method(self, cls, extra=None):
        scope = [("k", "int")]
        lines = ["    pub fn m0(self, k: int) -> int {", "        var acc: int = 0"]
        lines += self.body("self", scope, self.r.randint(1, 3), 2, False)
        if extra is not None:
            lines.append(f"        self.{extra} = self.{extra} + float(k)")
        lines.append(
            f"        return acc + {self.iexpr(self.obj_scope('self', scope))}"
        )
        lines.append("    }")
        return "\n".join(lines)

    def function(self, k):
        kind = self.pick(["obj", "obj2", "list", "dict", "dictloop", "dicti", "link", "mixed", "mixed"])
        name = f"g{k}"
        lines = ["@compile"]
        scope = [("k", "int")]
        if kind == "obj":
            lines.append(f"fn {name}(o: Base, k: int) -> int {{")
            lines.append("    var acc: int = 0")
            lines += self.body("o", scope, self.r.randint(1, 5), 1)
        elif kind == "obj2":
            lines.append(f"fn {name}(o: Base, p: Base, k: int) -> int {{")
            lines.append("    var acc: int = 0")
            lines.append("    acc += o.a")
            lines += self.body("o", scope, self.r.randint(1, 3), 1)
            lines += self.body("p", scope, self.r.randint(1, 3), 1)
            lines.append("    acc += o.a")
            lines.append("    if o.on { acc += 1 }")
            lines.append("    acc += int(o.x)")
        elif kind == "list":
            lines.append(f"fn {name}(xs: list[Base], k: int) -> int {{")
            lines.append("    var acc: int = 0")
            if self.r.random() < 0.5:
                lines.append("    for o in xs {")
                lines += self.body("o", scope, self.r.randint(1, 3), 2)
                lines.append("    }")
            else:
                lines.append(
                    f"    let o = xs[{self.pick(['k', '0', '1', '-1', 'k % 3'])}]"
                )
                lines += self.body("o", scope, self.r.randint(1, 3), 1)
        elif kind == "dict":
            lines.append(f"fn {name}(d: dict[int, Base], k: int) -> int {{")
            lines.append("    var acc: int = 0")
            lines.append("    let o = d.get(k)")
            lines.append("    if o == null { return -1 }")
            if self.r.random() < 0.5:
                lines.append("    if (k + 1) in d { acc += 100 }")
            lines += self.body("o", scope, self.r.randint(1, 3), 1)
        elif kind == "dictloop":
            lines.append(f"fn {name}(d: dict[int, Base], k: int) -> int {{")
            lines.append("    var acc: int = 0")
            lines.append(f"    for j in 0..{self.r.randint(1, 5)} {{")
            lines.append(f"        let o = d.get({self.pick(['k + j', 'j', 'k - j'])})")
            lines.append("        if o != null {")
            lines += self.body("o", scope + [("j", "int")], self.r.randint(1, 3), 3)
            lines.append("        }")
            lines.append("    }")
        elif kind == "mixed":
            lines.append(f"fn {name}(o: Base, xs: list[float], ys: list[int], k: int) -> int {{")
            lines.append("    var acc: int = 0")
            sc = scope + [("i", "int"), ("xs[i]", "float"), ("ys[i % ys.len()]", "int")]
            lines.append(f"    for i in 0..{self.pick(['xs.len()', '4', 'k'])} {{")
            lines.append(f"        xs[i] = xs[i] * {self.pick(['o.x', self.fexpr(self.obj_scope('o', sc))])}")
            lines.append(f"        o.a += {self.pick(['i', 'ys[i % ys.len()]', self.iexpr(self.obj_scope('o', sc))])}")
            if self.r.random() < 0.5:
                lines.append(f"        ys[i % ys.len()] += {self.iexpr(self.obj_scope('o', sc))}")
            if self.r.random() < 0.5:
                lines.append("        o.x = o.x + xs[i]")
            lines.append("    }")
            lines += self.body("o", scope, self.r.randint(0, 2), 1)
        elif kind == "dicti":
            lines.append(f"fn {name}(d: dict[int, int], k: int) -> int {{")
            lines.append("    var acc: int = 0")
            lines.append(f"    acc += d.get(k, {self.ilit()}) * 3")
            lines.append(f"    if {self.iexpr(scope)} in d {{ acc += 1 }}")
        else:
            lines.append(f"fn {name}(o: Base, p: Base?, k: int) -> int {{")
            lines.append("    var acc: int = 0")
            lines.append("    let n = o.nxt")
            lines.append("    if n != null { acc += n.a }")
            if self.r.random() < 0.5:
                lines.append("    if p != null { acc += p.m0(k) }")
            lines.append("    o.nxt = p")
            lines += self.body("o", scope, self.r.randint(0, 2), 1)
        lines.append("    return acc")
        lines.append("}")
        self.fns.append((name, kind))
        return "\n".join(lines)

    def program(self):
        parts = [self.classes(), ""]
        for k in range(self.r.randint(2, 4)):
            parts.append(self.function(k))
            parts.append("")
        objs = ["Base(1, 0.5)", "Base(2, -1.5)"] + [
            f"{s}({self.r.randint(-3, 9)}, 0.25)" for s in self.subs
        ]
        main = [
            "fn show(label: str, f: fn() -> any) -> void {",
            "    try {",
            '        print(f"{label}: {f()}")',
            "    } catch e {",
            '        print(f"{label}: {e}")',
            "    }",
            "}",
            "",
            "fn dump(os: list[Base], lf: list[float], li: list[int]) -> void {",
            '    print(lf, li)',
            "    for o in os {",
            '        print(f"  {o.a} {o.x} {o.on} {o.nxt is null}")',
            "    }",
            "}",
            "",
            "fn main() {",
            f"    var os: list[Base] = [{', '.join(objs)}]",
            "    var d: dict[int, Base] = {}",
            "    for (i, o) in os.enumerate() { d[i] = o }",
            "    var di: dict[int, int] = {1: 5, 2: -3, 3: 9223372036854775807}",
            "    let empty: list[Base] = []",
            "    var lf: list[float] = [0.5, 1.5, -2.0, 3.0, 0.25]",
            "    var li: list[int] = [1, 2, 3, 4, 5]",
            "    var li0: list[int] = []",
        ]
        n = len(objs)
        for _rep in range(self.r.randint(3, 8)):
            r = self.r.random()
            if r < 0.12:
                main.append(f"    let bad{_rep}: any = os[{self.r.randrange(n)}]")
                main.append(f"    bad{_rep}.x = {self.r.randint(-2, 5)}")
            elif r < 0.25:
                main.append(f"    let dd{_rep}: any = d")
                main.append(f"    dd{_rep}[{self.r.randrange(3)}] = Other()")
            elif r < 0.3:
                main.append(
                    f"    os[{self.r.randrange(n)}].nxt = os[{self.r.randrange(n)}]"
                )
            name, kind = self.pick(self.fns)
            k = self.pick(["0", "1", "2", "0", "1", "2", "3", "-1", "9", "4611686018427387904"])
            o = f"os[{self.r.randrange(n)}]"
            if kind == "obj":
                args = f"{o}, {k}"
            elif kind == "obj2":
                args = f"{o}, {self.pick([o, o, f'os[{self.r.randrange(n)}]'])}, {k}"
            elif kind == "list":
                args = f"{self.pick(['os', 'os', 'empty', 'os[1:]'])}, {k}"
            elif kind in ("dict", "dictloop"):
                args = f"d, {k}"
            elif kind == "dicti":
                args = f"di, {k}"
            elif kind == "mixed":
                args = f"{o}, lf, {self.pick(['li', 'li0'])}, {self.pick(['0', '1', '3', '4', '6'])}"
            else:
                args = (
                    f"{o}, {self.pick(['null', o, f'os[{self.r.randrange(n)}]'])}, {k}"
                )
            main.append(f'    show("{name}", || {name}({args}))')
            main.append("    dump(os, lf, li)")
        main.append("}")
        parts.append("\n".join(main))
        return "\n".join(parts) + "\n"
