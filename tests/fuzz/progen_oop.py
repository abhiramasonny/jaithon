# Polymorphic-method and closure program family for progen, drawn from its own random stream so older seeds stay the same.
import random

from progen_program import line

OOP_RATE = 0.5

HOF_RATE = 0.5

OOP_MOD = 1000003


class OopFamily:
    def gen_oop_family(self):
        orr = random.Random(self.prog.seed * 6271 + 15485863)
        if orr.random() < OOP_RATE:
            fname = self.gen_force_sim(orr)
            orr.choice(self.prog.probes).body.append(
                line(f"acc = acc +% sfold({fname}(n))")
            )
        if orr.random() < HOF_RATE:
            fname = self.gen_hof(orr)
            orr.choice(self.prog.probes).body.append(
                line(f"acc = acc +% sfold({fname}(n))")
            )

    def gen_force_sim(self, r):
        body = self.fresh("Pt")
        base = self.fresh("Fo")
        self.prog.classes.append(
            "\n".join(
                [
                    f"class {body} {{",
                    "    pub var x: float",
                    "    pub var v: float",
                    "    pub var a: float",
                    "    pub var hits: int",
                    "    fn init(self, x: float, v: float) {",
                    "        self.x = x",
                    "        self.v = v",
                    "        self.a = 0.0",
                    "        self.hits = 0",
                    "    }",
                    "    pub fn integrate(self, dt: float) {",
                    "        self.v += self.a * dt",
                    "        self.x += self.v * dt",
                    "        self.a = 0.0",
                    "    }",
                    "}",
                ]
            )
        )
        self.prog.classes.append(
            "\n".join(
                [
                    f"class {base} {{",
                    "    fn init(self) {}",
                    "    pub fn apply(self, p) {}",
                    "    pub fn weight(self) -> int { return 1 }",
                    "}",
                ]
            )
        )
        bodies = [
            "p.a -= self.k",
            "p.a -= self.k * p.v",
            "p.a += self.k * (0.5 - p.x)",
            "p.hits = (p.hits + 1) % 1009",
            "p.a += self.k * (1.0 - p.x * p.x * 0.01)",
            "if p.x > self.k { p.a -= 1.0 } else { p.a += 0.5 }",
            "p.hits = (p.hits * 3 + 7) % 1009\n        p.a += 0.125",
        ]
        subs = []
        for _ in range(r.randint(2, 5)):
            name = self.fresh("Fs")
            k = r.choice(["0.5", "0.1", "2.0", "9.81", "0.01", "1.5"])
            src = [
                f"class {name} extends {base} {{",
                "    pub var k: float",
                f"    fn init(self, k: float) {{ self.k = k }}",
                "    pub fn apply(self, p) {",
                f"        {r.choice(bodies)}",
                "    }",
            ]
            if r.random() < 0.5:
                src.append(
                    f"    pub fn weight(self) -> int {{ return {r.randint(2, 9)} }}"
                )
            src.append("}")
            self.prog.classes.append("\n".join(src))
            subs.append((name, k))
        late = None
        if r.random() < 0.4:
            late = self.fresh("Fl")
            self.prog.classes.append(
                "\n".join(
                    [
                        f"class {late} extends {base} {{",
                        "    fn init(self) {}",
                        r.choice(
                            [
                                "    pub fn apply(self, p) { p.v = p.v * 0.5 }",
                                "    pub fn apply(self, p) {\n"
                                "        p.v = p.v * 0.5\n"
                                "        return p.hits\n"
                                "    }",
                            ]
                        ),
                        "    pub fn weight(self) -> int { return 11 }",
                        "}",
                    ]
                )
            )
        fname = self.fresh("sim")
        npts = r.randint(2, 12)
        steps = r.choice([5, 20, 40])
        forces = ", ".join(f"{n}({k})" for n, k in subs)
        out = [
            f"fn {fname}(n: int) {{",
            "    var pts = []",
            f"    for i in 0..{npts} {{ pts.push({body}(float(i % 5) - 2.0,"
            " float(i % 3) * 0.25)) }",
            f"    var forces: list[{base}] = [{forces}]",
        ]
        if r.random() < 0.3:
            out.append(f"    if n % 7 == 0 {{ forces.push({base}()) }}")
        if late is not None:
            out.append(
                f"    if n % {r.choice([13, 50, 300])} == 0 {{ forces[0] = {late}() }}"
            )
        out.append("    var w = 0")
        out.append(f"    for _s in 0..{steps} {{")
        out.append("        for p in pts {")
        out.append("            for f in forces {")
        out.append("                f.apply(p)")
        if r.random() < 0.5:
            out.append("                w = (w + f.weight()) % 1000003")
        out.append("            }")
        out.append(f"            p.integrate({r.choice(['0.001', '0.01', '0.1'])})")
        if r.random() < 0.2:
            out.append("            if p.x > 1e6 { break }")
        out.append("        }")
        out.append("    }")
        out.append("    var sx = 0.0")
        out.append("    var h = 0")
        out.append("    for p in pts {")
        out.append("        sx += p.x + p.v")
        out.append("        h = (h * 31 + p.hits) % 1000003")
        out.append("    }")
        out.append('    return f"{sx}|{h}|{w}"')
        out.append("}")
        self.prog.helpers.append("\n".join(out))
        return fname

    def gen_hof(self, r):
        adder = self.fresh("mkadd")
        scaler = self.fresh("mkscale")
        comp = self.fresh("compose")
        self.prog.helpers.append(f"fn {adder}(k) {{\n    return |x| x + k\n}}")
        self.prog.helpers.append(
            f"fn {scaler}(k) {{\n    return |x| (x * k) % {OOP_MOD}\n}}"
        )
        self.prog.helpers.append(f"fn {comp}(f, g) {{\n    return |x| g(f(x))\n}}")
        fname = self.fresh("hof")
        size = r.choice([0, 1, 5, 40, 200])
        maps = [
            "|x| x * 3 + bias",
            "|x| x // 2",
            "|x| (x * x) % 1009",
            "|x| x - bias",
            "|x| x % 17 + 1",
        ]
        filters = ["|x| x % 2 == 0", "|x| x > bias", "|x| x % 3 != 1", "|x| true"]
        chain = "xs"
        for _ in range(r.randint(1, 4)):
            if r.random() < 0.6:
                chain += f".map({r.choice(maps)})"
            else:
                chain += f".filter({r.choice(filters)})"
        red = r.choice(
            [
                f"|a, b| (a + b) % {OOP_MOD}",
                f"|a, b| (a * 7 + b) % {OOP_MOD}",
                "|a, b| if a > b { a } else { b }",
                f"|a, b| (a + b * bias) % {OOP_MOD}",
                f"|a, b| (a * 3 + b + n) % {OOP_MOD}",
            ]
        )
        out = [
            f"fn {fname}(n: int) {{",
            f"    let xs = [i * 7 % 1000 for i in 0..{size}]",
            "    var acc = 0",
            f"    for r in 0..{r.choice([1, 3, 8])} {{",
            "        let bias = (r + n) % 11",
            f"        acc = (acc + {chain}.reduce(0, {red})) % {OOP_MOD}",
            "    }",
            f"    let h = {comp}({adder}(3), {comp}({scaler}(5), {adder}(n % 13)))",
        ]
        if r.random() < 0.4:
            out.append(f"    let h2 = if n % 2 == 0 {{ h }} else {{ {adder}(1) }}")
        else:
            out.append("    let h2 = h")
        out += [
            "    var t = 0",
            f"    for i in 0..{r.choice([10, 60, 200])} {{"
            f" t = (t + h2(i)) % {OOP_MOD} }}",
            "    var counter = 0",
            "    let bump = fn() -> int {",
            "        counter += 1",
            "        return counter",
            "    }",
            f"    for _i in 0..{r.choice([3, 30])} {{ bump() }}",
        ]
        if r.random() < 0.3:
            out.append("    let fs = [|x| x + 1, |x| x * 2, |x| x - 3]")
            out.append(f"    for i in 0..30 {{ t = (t + fs[i % 3](i)) % {OOP_MOD} }}")
        out.append('    return f"{acc}|{t}|{counter}"')
        out.append("}")
        self.prog.helpers.append("\n".join(out))
        return fname
