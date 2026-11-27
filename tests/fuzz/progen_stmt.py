from progen_program import SMALL_INTS, CLASS_METHODS, Node, line


class Statements:
    # -- statements -----------------------------------------------------

    def trips(self, options):
        """A trip count this loop can still afford. Never empty: the smallest
        option is taken when even that is over budget."""
        ok = [t for t in options if t <= self.trip_budget]
        return self.rng.choice(ok) if ok else min(options)

    def enter_loop(self, trips):
        """Charge `trips` to the budget for the body about to be generated."""
        saved = self.trip_budget
        self.loop_depth += 1
        self.trip_budget = max(2, self.trip_budget // max(1, trips))
        return saved

    def leave_loop(self, saved):
        self.loop_depth -= 1
        self.trip_budget = saved

    def block(self, count, depth):
        """A list of Nodes. May legally be empty -- Jaithon accepts `if c {}`.

        Instances declared inside the block leave scope with it, so a later
        sibling of the PARENT cannot name one.
        """
        mark = len(self.insts)
        nodes = [self.stmt(depth) for _ in range(count)]
        del self.insts[mark:]
        return nodes

    def stmt(self, depth=0):
        r = self.rng
        kinds = [
            (self.st_int, 16),
            (self.st_float, 8),
            (self.st_str, 7),
            (self.st_branch, 12),
            (self.st_for_range, 11),
            (self.st_while, 6),
            (self.st_loop, 4),
            (self.st_for_list, 6),
            (self.st_cond_local, 9),
            (self.st_list_ops, 8),
            (self.st_class_use, 10),
            (self.st_match, 5),
            (self.st_lambda, 4),
            (self.st_try, 4),
            (self.st_labelled, 4),
            (self.st_optional, 4),
            # The class family. A run-time value decides the receiver's class
            # in every one of these, which is the shape that keeps breaking.
            (self.st_poly, 9),
            (self.st_base_typed, 8),
            (self.st_inst_null, 8),
            (self.st_inst_swap, 10),
            # Weighted with st_poly and st_inst_swap rather than below them:
            # this is the only statement here that reaches jit_call_pic.c at
            # all, and at weight 6 it appeared in 35 of 100 programs.
            (self.st_inst_list, 9),
            (self.st_inst_field, 4),
            (self.st_inst_mix, 4),
            (self.st_static_call, 4),
            # An overloaded `+` is an OP_ADD the tier declines outright, so
            # this one is weighted like `**` and a dict: worth generating,
            # not worth putting in every probe.
            (self.st_operator, 2),
        ]
        kinds.append((self.st_mix_join, 8))
        if self.mixers:
            kinds.append((self.st_mix_return, 7))
        if self.use_dict:
            kinds.append((self.st_dict_ops, 5))
            kinds.append((self.st_for_dict, 4))
        if self.loop_depth > 0:
            kinds.append((self.st_early_return, 7))
            kinds.append((self.st_break_continue, 6))
        if depth >= 2:
            # Stop nesting: only the flat kinds, so a program stays small.
            kinds = [(k, w) for k, w in kinds
                     if k in (self.st_int, self.st_float, self.st_str,
                              self.st_list_ops, self.st_dict_ops,
                              self.st_class_use, self.st_cond_local,
                              self.st_inst_null, self.st_static_call,
                              self.st_inst_field)]
        picks = [k for k, w in kinds for _ in range(w)]
        return r.choice(picks)(depth)

    def st_int(self, depth):
        r = self.rng
        target = r.choice(self.assignable) if self.assignable else "acc"
        op = r.choice(["+%", "-%", "*%", "|", "&", "^"])
        return line(f"{target} = {target} {op} {self.int_expr(2)}")

    def st_float(self, depth):
        return line(f"f = {self.float_expr(2)}")

    def st_str(self, depth):
        # Guarded so text stays bounded however deeply this nests.
        return Node("if text.len() < 200 {",
                    [line(f"text = text + {self.str_expr(1)}")],
                    "}")

    def st_branch(self, depth):
        r = self.rng
        parts = [f"if {self.bool_expr()} {{",
                 self.block(r.randint(1, 2), depth + 1)]
        if r.random() < 0.4:
            parts += [f"}} elif {self.bool_expr()} {{",
                      self.block(r.randint(1, 2), depth + 1)]
        if r.random() < 0.6:
            parts += ["} else {", self.block(r.randint(1, 2), depth + 1)]
        parts.append("}")
        return Node(*parts)

    def st_for_range(self, depth):
        r = self.rng
        var = self.fresh("i")
        hi = self.trips([3, 5, 8, 16, 32, 64, 200])
        lo = r.choice([0, 0, 0, 1, -3])
        rng = f"{lo}..{hi}" if r.random() < 0.7 else f"{lo}..={hi}"
        self.ints.append(var)
        saved = self.enter_loop(hi - lo)
        body = self.block(r.randint(1, 3), depth + 1)
        self.leave_loop(saved)
        self.ints.remove(var)
        return Node(f"for {var} in {rng} {{", body, "}")

    def st_while(self, depth):
        r = self.rng
        var = self.fresh("w")
        trips = self.trips([3, 6, 12, 40, 100])
        self.ints.append(var)
        saved = self.enter_loop(trips)
        body = self.block(r.randint(1, 3), depth + 1)
        self.leave_loop(saved)
        self.ints.remove(var)
        # The increment leads the body and is a plain string, not a Node, so
        # neither a generated `continue` nor a shrink step can strand the loop.
        return Node(f"var {var} = 0",
                    f"while {var} < {trips} {{",
                    [f"{var} = {var} + 1"] + body,
                    "}")

    def st_loop(self, depth):
        r = self.rng
        var = self.fresh("l")
        trips = self.trips([2, 5, 10, 30])
        self.ints.append(var)
        saved = self.enter_loop(trips)
        body = self.block(r.randint(1, 2), depth + 1)
        self.leave_loop(saved)
        self.ints.remove(var)
        # Both the increment and the break that consumes it are strings: this
        # loop has no other exit, so a reduction that took either would not
        # terminate.
        return Node(f"var {var} = 0",
                    "loop {",
                    [f"{var} = {var} + 1",
                     f"if {var} > {trips} {{ break }}"] + body,
                    "}")

    def st_for_list(self, depth):
        r = self.rng
        var = self.fresh("e")
        self.ints.append(var)
        # xs is capped at 64 by st_list_ops, so that is its worst case.
        saved = self.enter_loop(64)
        self.iterating.add("xs")
        body = self.block(r.randint(1, 2), depth + 1)
        self.iterating.discard("xs")
        self.leave_loop(saved)
        self.ints.remove(var)
        if r.random() < 0.3:
            idx = self.fresh("p")
            return Node(f"for ({idx}, {var}) in xs.enumerate() {{", body, "}")
        return Node(f"for {var} in xs {{", body, "}")

    def st_for_dict(self, depth):
        r = self.rng
        key = self.fresh("dk")
        val = self.fresh("dv")
        self.ints.append(val)
        self.strs.append(key)
        saved = self.enter_loop(4)
        self.iterating.add("d")
        body = self.block(r.randint(1, 2), depth + 1)
        self.iterating.discard("d")
        self.leave_loop(saved)
        self.ints.remove(val)
        self.strs.remove(key)
        return Node(f"for ({key}, {val}) in d.items() {{", body, "}")

    def st_cond_local(self, depth):
        """A local written on one branch only, then read.

        This is the shape of the SIGSEGV: a local's register home carries no
        tag, so a deopt stub tagged the never-assigned slot VAL_OBJ over a zero
        payload and OSR dereferenced {VAL_OBJ, obj=NULL}.
        """
        r = self.rng
        var = self.fresh("m")
        cond = self.bool_expr()
        style = r.randrange(3)
        if style == 0:
            return Node(f"var {var}: any = null",
                        f"if {cond} {{",
                        [line(f"{var} = {self.int_expr(1)}")],
                        "}",
                        f"if {var} != null {{",
                        [line("acc = acc +% 1")],
                        "}")
        if style == 1:
            return Node(f"var {var}: int? = null",
                        f"if {cond} {{",
                        [line(f"{var} = {self.int_expr(1)}")],
                        "}",
                        f"acc = acc +% ({var} ?? {r.choice(SMALL_INTS)})")
        cls = sorted(self.classes)
        if not cls:
            return Node(f"var {var}: any = null",
                        f"if {cond} {{",
                        [line(f'{var} = "{var}"')],
                        "}",
                        f"if {var} == null {{",
                        [line("acc = acc -% 1")],
                        "}")
        name = r.choice(cls)
        return Node(f"var {var}: any = null",
                    f"if {cond} {{",
                    [line(f"{var} = {self.ctor_of(name)}")],
                    "}",
                    f"if {var} != null {{",
                    [line(f"acc = acc +% {var}.geta()")],
                    "}")

    def st_early_return(self, depth):
        return Node(f"if {self.bool_expr()} {{",
                    [line('return f"E{acc}|{f}"')],
                    "}")

    def st_break_continue(self, depth):
        kw = self.rng.choice(["break", "continue"])
        return Node(f"if {self.bool_expr()} {{", [line(kw)], "}")

    def st_list_ops(self, depth):
        r = self.rng
        if "xs" in self.iterating:
            # Mutating mid-walk raises in every configuration alike, which
            # tests nothing. iter_mutation.py owns that axis deliberately.
            return line("acc = acc +% lfold(xs)")
        pick = r.randrange(6)
        if pick == 0:
            # Capped exactly as `text` is, and for the same reason. Uncapped,
            # a push nested two loops deep grew xs by 25,200 elements per call
            # -- `insert(0, ..)` is linear and every probe ends in lfold(xs)
            # -- and seed 300 took 66s under the interpreter and 120s+ under
            # the runner's parallel load. The runner reads that timeout as a
            # divergence, which is the one false positive this fuzzer must
            # never produce.
            return Node("if xs.len() < 64 {",
                        [line(f"xs.push({self.int_expr(1)})")], "}")
        if pick == 1:
            # Guarded: xs must never empty, or `k % xs.len()` divides by zero.
            return Node("if xs.len() > 1 {", [line("xs.pop()")], "}")
        if pick == 2:
            return line(f"xs[{r.randint(0, 30)} % xs.len()] = "
                        f"{self.int_expr(1)}")
        if pick == 3:
            return Node("if xs.len() < 64 {",
                        [line(f"xs.insert(0, {self.int_expr(1)})")], "}")
        if pick == 4:
            return line("acc = acc +% xs[-1] +% xs[0]")
        return line("acc = acc +% lfold(xs)")

    def st_dict_ops(self, depth):
        r = self.rng
        key = r.choice(['"k"', '"a"', '"b"', '"zz"'])
        if "d" in self.iterating:
            return line('acc = acc +% d["k"]')
        pick = r.randrange(4)
        if pick == 0:
            return line(f"d[{key}] = {self.int_expr(1)}")
        if pick == 1:
            return line('acc = acc +% d["k"]')
        if pick == 2:
            return Node(f"if {key} in d {{",
                        [line(f"acc = acc +% d[{key}]")], "}")
        return line("acc = acc +% d.len()")

    def st_class_use(self, depth):
        r = self.rng
        names = sorted(self.classes)
        if not names:
            return self.st_int(depth)
        name = r.choice(names)
        api = self.classes[name]
        var = self.fresh("o")
        parts = [f"let {var} = {self.ctor_of(name)}"]
        # The empty-init shape: the constructor must evaluate to the object.
        parts.append(f"if {var} == null {{")
        parts.append([line("acc = acc -% 424242")])
        parts.append("}")
        meth = r.choice(api["int_methods"])
        parts.append(f"acc = acc +% {self.method_atom(var, meth)}")
        if api["fields"] and r.random() < 0.6:
            fld = r.choice(api["fields"])
            parts.append(f"{var}.{fld} = {var}.{fld} +% {self.int_expr(0)}")
            parts.append(f"acc = acc ^ {var}.{fld}")
        if api["float_field"] and r.random() < 0.4:
            parts.append(f"f = f + {var}.b")
        if api["me"] and r.random() < 0.4:
            # A call on a call's RESULT, which is what a returned instance is
            # for. Confined to this statement on purpose -- see method_call.
            parts.append(f"acc = acc +% {var}.me().geta()")
        if api["opt_int"] and r.random() < 0.5:
            # A FIELD that is null on one path and an int on the other.
            fld = api["opt_int"]
            parts.append(f"if {self.bool_expr()} {{")
            parts.append([line(f"{var}.{fld} = {self.int_expr(0)}")])
            parts.append("}")
            parts.append(f"acc = acc +% ({var}.{fld} ?? "
                         f"{r.choice(SMALL_INTS)})")
        # Stays visible to later siblings; block() drops it at the brace.
        self.insts.append((var, name))
        return Node(*parts)

    def st_poly(self, depth):
        """One variable, a different class down each branch.

        The receiver's class is settled by the run-time value and by nothing
        else, so a call site that reconstructed it from a compile-time kind is
        wrong here. This is the inline cache's own path.
        """
        r = self.rng
        names = self.constructible()
        if len(names) < 2:
            return self.st_class_use(depth)
        r.shuffle(names)
        var = self.fresh("v")
        parts = [f"var {var}: any = {self.ctor_of(names[0])}",
                 f"if {self.bool_expr()} {{",
                 [line(f"{var} = {self.ctor_of(names[1])}")]]
        if len(names) > 2 and r.random() < 0.45:
            parts += [f"}} elif {self.bool_expr()} {{",
                      [line(f"{var} = {self.ctor_of(names[2])}")]]
        parts.append("}")
        meth = r.choice(CLASS_METHODS)
        parts.append(f"acc = acc +% {self.method_atom(var, meth)}")
        if r.random() < 0.5:
            parts.append(f"acc = acc ^ {var}.kind()")
        self.insts.append((var, None))
        return Node(*parts)

    def st_base_typed(self, depth):
        """An override reached through a variable typed as the BASE."""
        r = self.rng
        bases = [n for n, a in sorted(self.classes.items()) if a["subs"]]
        if not bases:
            return self.st_poly(depth)
        base = r.choice(bases)
        subs = self.classes[base]["subs"]
        var = self.fresh("bv")
        parts = [f"var {var}: {base} = {self.ctor_of(base)}",
                 f"if {self.bool_expr()} {{",
                 [line(f"{var} = {self.ctor_of(subs[0])}")]]
        if len(subs) > 1:
            parts += [f"}} elif {self.bool_expr()} {{",
                      [line(f"{var} = {self.ctor_of(subs[1])}")]]
        parts.append("}")
        parts.append(f"acc = acc +% {var}.geta() +% {var}.kind()")
        if r.random() < 0.5:
            parts.append(f"acc = acc -% {var}.twice()")
        self.insts.append((var, base))
        return Node(*parts)

    def st_inst_null(self, depth):
        """A nullable instance that only a run-time branch fills in.

        Exactly the kind whose tag the tier reconstructs, and the third style
        goes further: the slot holds an int on one path and an object on the
        other, and an f-string reads whichever arrived.
        """
        r = self.rng
        names = self.constructible()
        if not names:
            return self.st_int(depth)
        cls = r.choice(names)
        var = self.fresh("p")
        style = r.randrange(3)
        if style == 0:
            return Node(f"var {var}: {cls}? = null",
                        f"if {self.bool_expr()} {{",
                        [line(f"{var} = {self.ctor_of(cls)}")],
                        "}",
                        f"if {var} != null {{",
                        [line(f"acc = acc +% {var}.geta()")],
                        "}",
                        f"acc = acc +% ({var}?.kind() ?? "
                        f"{r.choice(SMALL_INTS)})")
        if style == 1:
            return Node(f"var {var}: {cls}? = {self.ctor_of(cls)}",
                        f"if {self.bool_expr()} {{",
                        [line(f"{var} = null")],
                        "}",
                        f"acc = acc +% ({var}?.twice() ?? "
                        f"{r.choice(SMALL_INTS)})",
                        f"if {var} == null {{",
                        [line("acc = acc -% 3")],
                        "}")
        return Node(f"var {var}: any = {self.int_expr(0)}",
                    f"if {self.bool_expr()} {{",
                    [line(f"{var} = {self.ctor_of(cls)}")],
                    "}",
                    "if text.len() < 200 {",
                    [line(f'text = text + f"{{{var}}}"')],
                    "}")

    def st_inst_field(self, depth):
        """A method call that goes through a FIELD rather than a local."""
        r = self.rng
        holders = [n for n, a in sorted(self.classes.items())
                   if a["inst_field"]]
        if not holders:
            return self.st_class_use(depth)
        cls = r.choice(holders)
        fld = self.classes[cls]["inst_field"]
        var = self.fresh("hd")
        parts = [f"let {var} = {self.ctor_of(cls)}",
                 f"acc = acc +% {var}.{fld}.geta()",
                 f"acc = acc ^ {var}.{fld}.kind()"]
        held = self.holdable_by(cls)
        if held and r.random() < 0.6:
            # The field's class changes under the same read site.
            parts.append(f"{var}.{fld} = {self.ctor_of(r.choice(held))}")
            parts.append(f"acc = acc +% {var}.{fld}.twice()")
        parts.append(f"acc = acc +% {var}.geta()")
        self.insts.append((var, cls))
        return Node(*parts)

    def st_inst_list(self, depth):
        """A list of mixed classes walked by one loop.

        One call site, a new receiver class every trip, inside the OSR tier --
        and the ONLY shape in this file that reaches the polymorphic inline
        cache. `emitInvokePic1` wants a receiver that is SLOT_INST with no
        class pinned, and src/vm/jit/README.md enumerates the single producer
        of one: the head of a list loop the OSR tier entered at, over a list
        holding more than one class. Four things here are therefore load-
        bearing rather than taste, and the census in that section is what says
        so -- the earlier form of this statement reached the arm 0 times in 100
        programs:

          - TWO DISTINCT classes at least, sampled without replacement. Drawing
            each element from one pool independently left a real fraction of
            lists monomorphic, and a monomorphic list pins the head by design.
          - SIX elements or more. The head has to collect a SIGPROF tick of its
            own to become an osrTop; a two-trip loop rides its caller's instead
            and takes emitForIterBind's ordinary arm, which pins.
          - `step` and not `kind`/`geta`, because `step` is the one method
            whose body is checked arithmetic. A callee whose walk stops at a
            wrapping operator records no return kind and the arm drops that
            way.
          - the call FIRST in the body, and its own line. The tier walks no
            wrapping operator, so the `acc +% ...` fold below stops the loop's
            walk where it stands -- which is fine after the invoke and fatal
            before it.
        """
        r = self.rng
        names = self.constructible()
        if len(names) < 2:
            return self.st_class_use(depth)
        picked = r.sample(names, 2)
        if len(names) > 2 and r.random() < 0.5:
            picked.append(r.choice([n for n in names if n not in picked]))
        # Drawn against the budget like any other trip count: a nine-element
        # list inside a 200-trip range is 1,800 iterations of a probe CALL.
        nelem = self.trips([6, 7, 8, 9])
        order = [picked[i % len(picked)] for i in range(nelem)]
        r.shuffle(order)
        var = self.fresh("ol")
        elems = ", ".join(self.ctor_of(n) for n in order)
        e = self.fresh("q")
        self.insts.append((e, None))
        saved = self.enter_loop(nelem)
        body = self.block(r.randint(0, 1), depth + 1)
        self.leave_loop(saved)
        self.insts = [p for p in self.insts if p[0] != e]
        self.dispatch_loops += 1
        return Node(f"var {var} = [{elems}]",
                    f"for {e} in {var} {{",
                    [f"acc = {e}.step(acc)",
                     f"acc = acc +% {e}.kind() +% {e}.geta()"] + body,
                    "}")

    def st_inst_swap(self, depth):
        """A receiver whose class changes on every trip of a loop.

        The variable survives the back-edge, so whatever the first trip made
        the site speculate on is wrong by the second.
        """
        r = self.rng
        names = self.constructible()
        if len(names) < 2:
            return self.st_poly(depth)
        r.shuffle(names)
        a, b = names[0], names[1]
        var = self.fresh("sw")
        idx = self.fresh("t")
        # Nested inside a 200-trip range this is 200 x trips
        # constructions per call, so the top of the range is kept
        # modest -- a program nobody can wait for is a program the
        # runner times out and misreads as a divergence.
        trips = self.trips([4, 8, 16])
        self.ints.append(idx)
        saved = self.enter_loop(trips)
        body = self.block(r.randint(0, 1), depth + 1)
        self.leave_loop(saved)
        self.ints.remove(idx)
        # Both lines are strings: the swap and the call it feeds are the whole
        # point of this statement and a reduction may not separate them.
        return Node(f"var {var}: any = {self.ctor_of(a)}",
                    f"for {idx} in 0..{trips} {{",
                    [f"if {idx} % 2 == 0 {{ {var} = {self.ctor_of(b)} }}"
                     f" else {{ {var} = {self.ctor_of(a)} }}",
                     f"acc = acc +% {var}.kind()"] + body,
                    "}",
                    f"acc = acc +% {var}.geta()")

    def st_inst_mix(self, depth):
        """A method whose RETURN kind only the argument decides."""
        r = self.rng
        mixers = [n for n, a in sorted(self.classes.items()) if a["mix"]]
        if not mixers:
            return self.st_class_use(depth)
        cls = r.choice(mixers)
        var = self.fresh("mx")
        parts = [f"let {var} = {self.ctor_of(cls)}",
                 "if text.len() < 200 {",
                 [line(f'text = text + f"{{{var}.mix({self.int_expr(0)})}}"')],
                 "}"]
        if self.classes[cls]["maybe"]:
            parts.append(f"acc = acc +% ({var}.maybe({self.int_expr(0)}) ?? "
                         f"{r.choice(SMALL_INTS)})")
        self.insts.append((var, cls))
        return Node(*parts)

    def st_static_call(self, depth):
        """A static factory: a call on the CLASS, not on an instance."""
        r = self.rng
        cands = [n for n, a in sorted(self.classes.items()) if a["static"]]
        if not cands:
            return self.st_class_use(depth)
        cls = r.choice(cands)
        name = self.classes[cls]["static"]
        return line(f"acc = acc +% {cls}.{name}({self.int_expr(0)}).geta()")

    def st_operator(self, depth):
        """`+`, `==` and an f-string routed through a class's own methods."""
        r = self.rng
        cands = [n for n, a in sorted(self.classes.items()) if a["ops"]]
        if not cands:
            return self.st_class_use(depth)
        cls = r.choice(cands)
        x, y = self.fresh("x"), self.fresh("y")
        parts = [f"let {x} = {self.ctor_of(cls)}",
                 f"let {y} = {self.ctor_of(cls)}",
                 f"acc = acc +% ({x} + {y})",
                 f"if {x} == {y} {{",
                 [line(f"acc = acc -% {r.randint(1, 999)}")],
                 "}"]
        if r.random() < 0.5:
            parts += ["if text.len() < 200 {",
                      [line(f'text = text + f"{{{x}}}"')],
                      "}"]
        self.insts.append((x, cls))
        return Node(*parts)

    def st_match(self, depth):
        r = self.rng
        a, b, c, e = (r.randint(-99, 99) for _ in range(4))
        return line(f"acc = acc +% match ({self.int_expr(1)} % 5) {{\n"
                    f"    0 => {a},\n"
                    f"    1 | 2 => {b},\n"
                    f"    3..=4 => {c},\n"
                    f"    _ => {e},\n"
                    f"}}")

    def st_lambda(self, depth):
        r = self.rng
        pick = r.randrange(3)
        if pick == 0:
            return line(f"acc = acc +% lfold(xs.map(|v| v *% "
                        f"{r.randint(2, 9)}))")
        if pick == 1:
            return line(f"acc = acc +% lfold(xs.filter(|v| v % "
                        f"{r.randint(2, 7)} == 0))")
        return line("acc = acc +% xs.reduce(0, |t, v| t +% v)")

    def st_try(self, depth):
        """A checked overflow that is caught, so the program survives it.

        The uncaught arm is covered too, rarely, by st_late_raise.
        """
        r = self.rng
        big = r.choice(["9223372036854775807", "-9223372036854775808",
                        "4611686018427387904"])
        op = r.choice(["+", "-", "*"])
        return Node("try {",
                    [line(f"acc = acc +% ({big} {op} {self.int_expr(0)})")],
                    "} catch _e: OverflowError {",
                    [line(f"acc = acc -% {r.randint(1, 9999)}")],
                    "}")

    def st_labelled(self, depth):
        r = self.rng
        outer = self.fresh("r")
        inner = self.fresh("c")
        label = f"'L{self.uid}"
        self.ints += [outer, inner]
        hi_out, hi_in = r.randint(2, 8), r.randint(2, 8)
        saved = self.enter_loop(hi_out * hi_in)
        body = self.block(1, depth + 1)
        self.leave_loop(saved)
        self.ints.remove(outer)
        self.ints.remove(inner)
        kw = r.choice(["break", "continue"])
        return Node(f"{label}: for {outer} in 0..{hi_out} {{",
                    [Node(f"for {inner} in 0..{hi_in} {{",
                          body + [line(f"if {outer} *% {inner} > "
                                       f"{r.randint(1, 20)} {{ {kw} {label} }}")],
                          "}")],
                    "}")

    def st_optional(self, depth):
        r = self.rng
        var = self.fresh("q")
        return Node(f"var {var}: int? = {self.int_expr(0)}",
                    f"if {self.bool_expr()} {{",
                    [line(f"{var} = null")],
                    "}",
                    f"acc = acc +% ({var} ?? {r.choice(SMALL_INTS)})")

    def st_late_raise(self, depth):
        """An uncaught overflow, thrown only once the tier has compiled.

        The traceback has to match the interpreter's exactly, and it fires late
        enough that everything before it still ran warm.
        """
        r = self.rng
        at = max(1, self.prog.warm - r.randint(2, 20))
        return Node(f"if n == {at} {{",
                    [line("acc = acc +% (9223372036854775807 + 1)")],
                    "}")
