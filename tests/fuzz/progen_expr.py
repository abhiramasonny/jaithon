from progen_program import (
    EDGE_INTS, SMALL_INTS, FLOAT_LITS, STR_LITS, CMPS, int_lit,
)


class Expressions:
    # -- expressions ----------------------------------------------------

    def int_expr(self, depth=2):
        r = self.rng
        if depth <= 0 or r.random() < 0.35:
            return self.int_atom()
        pick = r.randrange(10)
        if pick < 3:
            op = r.choice(["+%", "-%", "*%"])
            return f"({self.int_expr(depth - 1)} {op} {self.int_expr(depth - 1)})"
        if pick == 3:
            return f"({self.int_expr(depth - 1)} // {r.randint(1, 64)})"
        if pick == 4:
            return f"({self.int_expr(depth - 1)} % {r.randint(1, 64)})"
        if pick == 5:
            op = r.choice(["&", "|", "^"])
            return f"({self.int_expr(depth - 1)} {op} {self.int_expr(depth - 1)})"
        if pick == 6:
            return f"({self.int_expr(depth - 1)} >> {r.randint(0, 16)})"
        if pick == 7:
            # Bounded by the `%` so the checked shift arm cannot overflow.
            return (f"(({self.int_expr(depth - 1)} % 256) << "
                    f"{r.randint(0, 8)})")
        if pick == 8:
            # The checked `+ - *` arms, on operands a `%` has made small.
            a = f"({self.int_expr(depth - 1)} % 100)"
            return f"({a} * {r.randint(1, 50)} + {r.randint(-100, 100)})"
        fn = r.choice(["min", "max"])
        return f"{fn}({self.int_expr(depth - 1)}, {self.int_expr(depth - 1)})"

    def int_atom(self):
        r = self.rng
        options = [
            lambda: int_lit(r.choice(SMALL_INTS)),
            lambda: int_lit(r.choice(EDGE_INTS)),
            lambda: r.choice(self.ints),
        ]
        # `n` is the only thing that differs between one call and the next, so
        # it is what makes a late iteration take a different path from the
        # early ones the tier specialised on. Worth more than a 1-in-4 share of
        # the variable slot.
        if "n" in self.ints:
            options += [lambda: "n", lambda: f"(n % {r.randint(2, 97)})"]
        if self.use_pow:
            options.append(
                lambda: f"({r.choice(self.ints)} % 5) ** {r.randint(0, 3)}")
        if self.containers:
            options += [
                lambda: "xs.len()",
                lambda: "text.len()",
                lambda: f"xs[{abs(r.randint(0, 40))} % xs.len()]",
            ]
        if self.containers and self.use_dict:
            options += [lambda: "d.len()", lambda: 'd["k"]']
        if self.helpers:
            options.append(self.helper_call)
        if self.insts:
            options.append(self.method_call)
        return r.choice(options)()

    def helper_call(self):
        r = self.rng
        name = r.choice(sorted(self.helpers))
        arity, kind = self.helpers[name]
        if kind == "list":
            if not self.containers:
                return r.choice(self.ints)
            return f"{name}(xs)"
        if kind == "inst":
            names = self.constructible()
            if not names:
                return r.choice(self.ints)
            return f"{name}({self.ctor_of(r.choice(names))}, {self.int_expr(0)})"
        if kind == "rec":
            # Every argument is bounded to 0..11 by a positive modulus, so the
            # depth is bounded too -- an int_expr straight in blows the stack.
            return f"{name}(({self.int_expr(0)}) % 12)"
        args = ", ".join(self.int_expr(0) for _ in range(arity))
        return f"{name}({args})"

    def method_call(self):
        r = self.rng
        var, cls = r.choice(self.insts)
        api = self.api_of(cls)
        if api["maybe"] and r.random() < 0.2:
            return (f"({var}.maybe({self.int_expr(0)}) ?? "
                    f"{r.choice(SMALL_INTS)})")
        if api["opt_int"] and r.random() < 0.2:
            return f"({var}.{api['opt_int']} ?? {r.choice(SMALL_INTS)})"
        if api["fields"] and r.random() < 0.25:
            return f"{var}.{r.choice(api['fields'])}"
        # Deliberately NOT `o.me().geta()`. A call on a call's result has no
        # receiver kind for the tier to read -- SLOT_INT is the zero of
        # SlotKind, so the census calls it "a receiver of kind int" -- and this
        # atom reaches every expression in the program, so one chain here
        # refused a quarter of all probes. st_class_use emits the chain
        # instead, where a refusal costs one statement.
        return self.method_atom(var, r.choice(api["int_methods"]))

    def method_atom(self, var, meth):
        """`var.meth(...)` with the arity that method actually has.

        Two of the shared five take an int and three do not, and three call
        sites need to know. One place, so adding a sixth is one edit and not
        a hunt for the site that still thinks every method is nullary.
        """
        if meth in ("bump", "step"):
            return f"{var}.{meth}({self.int_expr(0)})"
        return f"{var}.{meth}()"

    def float_expr(self, depth=2):
        r = self.rng
        if depth <= 0 or r.random() < 0.4:
            options = [
                lambda: r.choice(FLOAT_LITS),
                lambda: f"float({self.int_expr(0)} % 1000)",
            ]
            if self.floats:
                options.append(lambda: r.choice(self.floats))
            if self.insts:
                cands = [v for v, c in self.insts
                         if self.api_of(c)["float_field"]]
                if cands:
                    options.append(lambda: f"{r.choice(cands)}.b")
            return r.choice(options)()
        pick = r.randrange(5)
        if pick < 3:
            op = r.choice(["+", "-", "*"])
            return (f"({self.float_expr(depth - 1)} {op} "
                    f"{self.float_expr(depth - 1)})")
        if pick == 3:
            # Never by zero: Jaithon raises rather than producing infinity.
            div = r.choice(["2.0", "3.5", "-4.0", "0.25", "10.0", "-1.5"])
            return f"({self.float_expr(depth - 1)} / {div})"
        if self.use_pow:
            return f"({self.float_expr(depth - 1)} ** 2.0)"
        return f"({self.float_expr(depth - 1)} * {r.choice(FLOAT_LITS)})"

    def bool_expr(self, depth=1):
        r = self.rng
        pick = r.randrange(10)
        if depth > 0 and pick == 0:
            op = r.choice(["and", "or"])
            return (f"({self.bool_expr(depth - 1)} {op} "
                    f"{self.bool_expr(depth - 1)})")
        if depth > 0 and pick == 1:
            return f"(not {self.bool_expr(depth - 1)})"
        if pick == 2:
            return (f"({self.float_expr(1)} {r.choice(CMPS)} "
                    f"{self.float_expr(1)})")
        if pick == 3 and self.containers:
            return f"({self.int_expr(1)} % 8 in xs)"
        if pick == 4 and self.containers and self.use_dict:
            return '("k" in d)'
        if pick == 5 and self.strs:
            return (f"({r.choice(self.strs)} {r.choice(['==', '!='])} "
                    f"{r.choice(STR_LITS)})")
        if pick == 6 and self.insts:
            var, _ = r.choice(self.insts)
            return f"({var} {r.choice(['==', '!='])} null)"
        return f"({self.int_expr(1)} {r.choice(CMPS)} {self.int_expr(1)})"

    def str_expr(self, depth=1):
        r = self.rng
        if depth <= 0 or r.random() < 0.45:
            options = [
                lambda: r.choice(STR_LITS),
                lambda: f'f"{{{self.int_expr(1)}}}"',
                lambda: f'f"{{{self.float_expr(1)}}}"',
                lambda: f"str({self.int_expr(1)})",
            ]
            if self.strs:
                options.append(lambda: r.choice(self.strs))
            return r.choice(options)()
        pick = r.randrange(3)
        if pick == 0:
            return f"({self.str_expr(depth - 1)} + {self.str_expr(depth - 1)})"
        if pick == 1:
            return f"{self.str_expr(depth - 1)}.upper()"
        return f'f"{{{self.str_expr(depth - 1)}}}|{{{self.int_expr(1)}}}"'
