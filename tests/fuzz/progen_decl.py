from progen_program import (
    FLOAT_LITS, CLASS_METHODS, STEP_MOD, step_method, COMMON_API, Node,
    MIX_RETURN_PAIRS,
)


class Declarations:
    # -- declarations ---------------------------------------------------

    def add_class(self, name, src, ctor, **api):
        """Record one class and what may legally be written about it.

        Everything the generator needs to keep a program legal lives here:
        which fields exist (a write to an absent one is a checker error), which
        of the optional members were rolled, and which class is whose base.
        """
        self.prog.classes.append(src)
        info = dict(COMMON_API)
        info["ctor"] = ctor
        info["int_methods"] = list(CLASS_METHODS)
        info["subs"] = []
        info.update(api)
        self.classes[name] = info
        return info

    def api_of(self, cls):
        """The API of a receiver, or the shared contract when None."""
        return self.classes[cls] if cls is not None else COMMON_API

    def constructible(self):
        return sorted(self.classes)

    def plain_classes(self):
        """Classes whose constructor needs no instance -- what a holder holds.

        Kept separate so a holder can never be asked to hold a holder, which
        would recurse without bound in ctor_of.
        """
        return [n for n, a in sorted(self.classes.items())
                if "INST" not in a["ctor"]]

    def holdable_by(self, cls):
        """What may legally be stored in `cls`'s instance field.

        A field write is checked at run time (LANGUAGE.md), so a declared
        `Box` field takes a Box or any subclass of one and nothing else.
        """
        want = self.classes[cls]["inst_type"]
        if want is None:
            return self.plain_classes()
        return [want] + list(self.classes[want]["subs"])

    def ctor_of(self, name):
        """A construction expression, every placeholder filled in.

        ARG2 before ARG: the other order rewrites the `ARG` inside `ARG2`.
        """
        ctor = self.classes[name]["ctor"]
        if "INST" in ctor:
            held = self.holdable_by(name)
            inner = self.ctor_of(self.rng.choice(held)) if held else "0"
            ctor = ctor.replace("INST", inner)
        return ctor.replace("ARG2", self.int_expr(0)).replace(
            "ARG", self.int_expr(0))

    def gen_classes(self):
        r = self.rng
        if r.random() < 0.7:
            self.gen_empty()
        base = self.gen_box() if r.random() < 0.9 else None
        if base is not None:
            # At least one, so a base-typed variable always exists: a variable
            # declared `any` gives the whole-function tier no kind for its
            # receiver at all (SLOT_INT is the zero of SlotKind, which is why
            # the census reads "a receiver of kind int"), and that tier then
            # declines the body. A variable typed as the BASE is polymorphic
            # in the way that matters and still compiles.
            for _ in range(r.choice([1, 1, 2, 2])):
                self.gen_sub(base)
        if r.random() < 0.7:
            # Inheritance is not what makes a receiver interchangeable. A cache
            # keyed on shape has to cope with two classes that share nothing
            # but their method names.
            self.gen_peer()
        if self.classes and r.random() < 0.5:
            self.gen_holder()
        if r.random() < 0.4:
            self.gen_node()

    def gen_empty(self):
        """An empty initialiser that must still evaluate to the new object.

        A one-instruction OP_RETURN_NULL body once made this return null.
        """
        r = self.rng
        name = self.fresh("Empty")
        tag = r.randint(1, 99)
        self.add_class(
            name,
            f"class {name} {{\n"
            f"    fn init(self) {{}}\n"
            f"    pub fn kind(self) -> int {{ return {tag} }}\n"
            f"    pub fn geta(self) -> int {{ return {tag} *% 3 }}\n"
            f"    pub fn twice(self) -> int {{"
            f" return self.geta() +% self.geta() }}\n"
            f"    pub fn bump(self, k: int) -> int {{"
            f" return self.kind() +% k }}\n"
            f"{step_method(str(tag))}\n"
            f"}}",
            f"{name}()")
        return name

    def gen_box(self):
        """The field-storing class, with the optional members rolled per run."""
        r = self.rng
        name = self.fresh("Box")
        lit = r.choice(FLOAT_LITS)
        tag = r.randint(1, 99)
        ops = r.random() < 0.45
        static = r.random() < 0.4
        maybe = r.random() < 0.45
        me = r.random() < 0.35
        opt = r.random() < 0.45
        src = [f"class {name} {{",
               "    pub var a: int",
               "    pub var b: float",
               "    pub var s: str"]
        if opt:
            src.append("    pub var o: int?")
        src += ["    fn init(self, a: int) {",
                "        self.a = a",
                f"        self.b = {lit}",
                f'        self.s = "{name.lower()}"']
        if opt:
            src.append("        self.o = null")
        src += ["    }",
                "    pub fn geta(self) -> int { return self.a }",
                f"    pub fn kind(self) -> int {{ return {tag} }}",
                "    pub fn twice(self) -> int {"
                " return self.geta() +% self.geta() }",
                "    pub fn bump(self, k: int) -> int {",
                "        self.a = self.a +% k",
                "        return self.geta()",
                "    }",
                step_method(f"self.a % {STEP_MOD}")]
        if ops:
            src += [f"    pub fn __add__(self, o: {name}) -> int {{"
                    " return self.a +% o.a }",
                    f"    pub fn __eq__(self, o: {name}) -> bool {{"
                    " return self.a == o.a }",
                    '    pub fn __str__(self) -> str'
                    ' { return f"<{self.a}>" }']
        if static:
            src.append(f"    pub static fn make(k: int) -> {name} {{"
                       f" return {name}(k % 1000) }}")
        if maybe:
            src += ["    pub fn maybe(self, k: int) -> int? {",
                    f"        if k % {r.randint(2, 5)} == 0 {{ return null }}",
                    "        return self.a +% k",
                    "    }"]
        # A return whose KIND only the run-time value decides: an instance on
        # one path and an int on the other, out of one signature.
        src += ["    pub fn mix(self, k: int) -> any {",
                f"        if k % {r.randint(2, 4)} == 0 {{ return self }}",
                "        return self.a +% k",
                "    }"]
        if me:
            src.append(f"    pub fn me(self) -> {name} {{ return self }}")
        src.append("}")
        self.add_class(name, "\n".join(src), f"{name}(ARG)",
                       fields=["a"], float_field=True,
                       opt_int="o" if opt else None, ops=ops,
                       static="make" if static else None, maybe=maybe,
                       me=me, mix=True)
        return name

    def gen_sub(self, base):
        """A subclass whose override is reached through the base's own self."""
        r = self.rng
        name = self.fresh("Sub")
        tag = r.randint(1, 99)
        style = r.randrange(3)
        src = [f"class {name} extends {base} {{",
               "    pub var c: int",
               "    fn init(self, a: int, c: int) {",
               "        super(a)",
               "        self.c = c",
               "    }",
               f"    pub fn kind(self) -> int {{ return {tag} }}"]
        if style == 0:
            src.append("    pub fn geta(self) -> int {"
                       " return self.a +% self.c }")
        elif style == 1:
            src.append("    pub fn geta(self) -> int {"
                       " return super.geta() *% 2 +% self.c }")
        # style 2 inherits geta untouched, so one call site can see two classes
        # sharing a single method implementation.
        # `step` is overridden on two styles of three, so a base and its
        # subclass in one list are sometimes two ways of the site and sometimes
        # one -- both are cases the arm has to get right.
        if style != 2:
            src.append(step_method(f"self.c % {STEP_MOD}"))
        src.append("}")
        parent = self.classes[base]
        self.add_class(name, "\n".join(src), f"{name}(ARG, ARG2)",
                       fields=["a", "c"], float_field=True, base=base,
                       opt_int=parent["opt_int"], ops=parent["ops"],
                       maybe=parent["maybe"], me=parent["me"],
                       mix=parent["mix"])
        parent["subs"].append(name)
        return name

    def gen_peer(self):
        """Same method names, no relation. The duck-typed half of the cache."""
        r = self.rng
        name = self.fresh("Peer")
        tag = r.randint(1, 99)
        mult = r.randint(2, 9)
        self.add_class(
            name,
            f"class {name} {{\n"
            f"    pub var a: int\n"
            f"    fn init(self, a: int) {{ self.a = a }}\n"
            f"    pub fn kind(self) -> int {{ return {tag} }}\n"
            f"    pub fn geta(self) -> int {{ return self.a *% {mult} }}\n"
            f"    pub fn twice(self) -> int {{"
            f" return self.geta() +% self.geta() }}\n"
            f"    pub fn bump(self, k: int) -> int {{\n"
            f"        self.a = self.a -% k\n"
            f"        return self.geta()\n"
            f"    }}\n"
            f"{step_method(f'self.a % {STEP_MOD}')}\n"
            f"}}",
            f"{name}(ARG)", fields=["a"])
        return name

    def gen_holder(self):
        """A class whose field is an instance, so a call goes through a FIELD.

        `geta` forwards to whatever is in the field -- a polymorphic call
        inside a method. The field is declared as a class where one exists
        rather than always `any`: an `any` field has no declared kind for the
        tier to read a receiver off, so it refuses the whole enclosing body,
        and a base class is polymorphic enough (every subclass fits it).
        """
        r = self.rng
        name = self.fresh("Hold")
        tag = r.randint(1, 99)
        holdable = [n for n in self.plain_classes()
                    if self.classes[n]["base"] is None]
        held = r.choice(holdable) if holdable and r.random() < 0.7 else None
        decl = held if held else "any"
        self.add_class(
            name,
            f"class {name} {{\n"
            f"    pub var inner: {decl}\n"
            f"    pub var a: int\n"
            f"    fn init(self, inner: {decl}) {{\n"
            f"        self.inner = inner\n"
            f"        self.a = {r.randint(0, 99)}\n"
            f"    }}\n"
            f"    pub fn kind(self) -> int {{ return {tag} }}\n"
            f"    pub fn geta(self) -> int {{"
            f" return self.a +% self.inner.geta() }}\n"
            f"    pub fn twice(self) -> int {{"
            f" return self.geta() +% self.geta() }}\n"
            f"    pub fn bump(self, k: int) -> int {{\n"
            f"        self.a = self.a +% k\n"
            f"        return self.a +% self.inner.kind()\n"
            f"    }}\n"
            f"{step_method(f'self.a % {STEP_MOD}')}\n"
            f"}}",
            f"{name}(INST)", fields=["a"], inst_field="inner",
            inst_type=held)
        return name

    def gen_node(self):
        """A nullable instance FIELD, walked to a literal bound."""
        r = self.rng
        name = self.fresh("Node")
        tag = r.randint(1, 99)
        cap = r.randint(2, 8)
        self.add_class(
            name,
            f"class {name} {{\n"
            f"    pub var a: int\n"
            f"    pub var next: {name}?\n"
            f"    fn init(self, a: int) {{\n"
            f"        self.a = a\n"
            f"        self.next = null\n"
            f"    }}\n"
            f"    pub fn kind(self) -> int {{ return {tag} }}\n"
            f"    pub fn geta(self) -> int {{ return self.a }}\n"
            f"    pub fn twice(self) -> int {{"
            f" return self.geta() +% self.geta() }}\n"
            f"    pub fn bump(self, k: int) -> int {{\n"
            f"        self.a = self.a +% k\n"
            f"        return self.geta()\n"
            f"    }}\n"
            f"    pub fn walk(self) -> int {{\n"
            f"        var t = 0\n"
            f"        var cur: {name}? = self\n"
            f"        var g = 0\n"
            f"        while g < {cap} {{\n"
            f"            g = g + 1\n"
            f"            if cur == null {{ break }}\n"
            f"            t = t *% 31 +% (cur?.a ?? 0)\n"
            f"            cur = cur?.next\n"
            f"        }}\n"
            f"        return t\n"
            f"    }}\n"
            f"{step_method(f'self.a % {STEP_MOD}')}\n"
            f"}}",
            f"{name}(ARG)", fields=["a"], walk=True,
            int_methods=CLASS_METHODS + ["walk"])
        return name

    def gen_helpers(self):
        r = self.rng
        if r.random() < 0.8:
            name = self.fresh("h")
            saved = self.scoped(["a", "b"], [], [])
            body = [f"fn {name}(a: int, b: int) -> int {{",
                    f"    if {self.bool_expr()} {{",
                    f"        return {self.int_expr(2)}",
                    "    }",
                    f"    var t = {self.int_expr(1)}",
                    f"    for q in 0..{r.randint(2, 12)} {{",
                    f"        t = t +% (q *% {r.randint(1, 9)})",
                    f"        if t % {r.randint(2, 17)} == 0 {{ return t }}",
                    "    }",
                    "    return t +% a +% b",
                    "}"]
            self.unscope(saved)
            self.prog.helpers.append("\n".join(body))
            self.helpers[name] = (2, "int")

        if r.random() < 0.8:
            name = self.fresh("rec")
            body = [f"fn {name}(k: int) -> int {{",
                    "    if k <= 0 { return 1 }",
                    f"    return (k *% {r.randint(2, 9)}) +% {name}(k - 1)",
                    "}"]
            self.prog.helpers.append("\n".join(body))
            self.helpers[name] = (1, "rec")

        if r.random() < 0.4:
            even = self.fresh("mutA")
            odd = self.fresh("mutB")
            self.prog.helpers.append(
                f"fn {even}(k: int) -> int {{\n"
                f"    if k <= 0 {{ return 2 }}\n"
                f"    return 1 +% {odd}(k - 1)\n"
                f"}}\n\n"
                f"fn {odd}(k: int) -> int {{\n"
                f"    if k <= 0 {{ return 3 }}\n"
                f"    return {r.randint(2, 5)} *% {even}(k - 1)\n"
                f"}}")
            self.helpers[even] = (1, "rec")

        if r.random() < 0.5:
            name = self.fresh("lst")
            self.prog.helpers.append(
                f"fn {name}(v: list) -> int {{\n"
                f"    var t = 0\n"
                f"    for x in v {{\n"
                f"        if x % {r.randint(2, 9)} == 0 {{ continue }}\n"
                f"        t = t +% x\n"
                f"    }}\n"
                f"    return t\n"
                f"}}")
            self.helpers[name] = (1, "list")

        # An instance crossing a call boundary. The callee's parameter is
        # specialised on whatever class arrived first, and every later call
        # site hands it a different one.
        if self.classes and r.random() < 0.6:
            name = self.fresh("oh")
            guard = r.choice(["k % 2 == 0", "k < 0", "k > 40"])
            self.prog.helpers.append(
                f"fn {name}(o: any, k: int) -> int {{\n"
                f"    if {guard} {{ return o.kind() }}\n"
                f"    return o.geta() +% (o.kind() *% (k % 8))\n"
                f"}}")
            self.helpers[name] = (2, "inst")

        # JIT_MAX_ARITY is 4; a 4-argument function is the widest the
        # whole-function tier will take.
        if r.random() < 0.4:
            name = self.fresh("quad")
            self.prog.helpers.append(
                f"fn {name}(a: int, b: int, c: int, e: int) -> int {{\n"
                f"    return ((a +% b) *% 3) +% (c -% e)\n"
                f"}}")
            self.helpers[name] = (4, "int")


        # A function whose two RETURN edges carry different KINDS. This is the
        # one shape a whole corpus can be blind to: 200 generated programs and
        # 159 checked-in files all passed while a body returning `1.5` on one
        # edge and a string on the other compiled to a segfault, because the
        # join check packed only two bits of a fifteen-value SlotKind and four
        # pairs collided. Nothing here drew two different kinds out of one
        # function, so nothing ever reached the check.
        #
        # The pairs are chosen to span the tag classes rather than to be
        # exotic: a raw double against a heap pointer, a one-byte bool against
        # a pointer-or-zero, a defined zero against an object. Instances are
        # deliberately NOT printed -- their rendering is not stable enough to
        # diff -- so the object edges are strings and lists.
        for _ in range(r.randint(1, 2)):
            name = self.fresh("mix")
            a, b = r.choice(MIX_RETURN_PAIRS)
            third = r.random() < 0.4
            c = r.choice([e for (x, y) in MIX_RETURN_PAIRS
                          for e in (x, y) if e not in (a, b)]) if third else None
            form = r.random()
            if form < 0.45:
                # A TERNARY, which is the shape that actually reaches the join
                # check: both edges land in ONE stack slot and the walk carries
                # on from there. The if-return form below never does -- each
                # edge leaves by its own OP_RETURN, so mergeReturnKind sees it
                # and the join check never runs. Sixty programs of the
                # if-return form alone found nothing with the two-bit hash
                # restored; the ternary finds it in the first few.
                body = [f"fn {name}(k: int) -> any {{",
                        f"    return k % 3 == 0 ? {a} : {b}",
                        "}"]
            elif form < 0.75:
                # The joined value used before it leaves, so the disagreement
                # has to survive a store and a load rather than going straight
                # out through x0.
                body = [f"fn {name}(k: int) -> any {{",
                        f"    let v = k % 3 == 0 ? {a} : {b}",
                        "    if k < 0 { return null }",
                        "    return v",
                        "}"]
            else:
                # Two OP_RETURNs, which is mergeReturnKind's own path -- the
                # one SLOT_MAYBE_OBJ widens.
                body = [f"fn {name}(k: int) -> any {{",
                        f"    if k % 3 == 0 {{ return {a} }}"]
                if c is not None:
                    body.append(f"    if k % 3 == 1 {{ return {c} }}")
                body.append(f"    return {b}")
                body.append("}")
            self.prog.helpers.append("\n".join(body))
            self.mixers.append(name)

    def st_mix_join(self, depth):
        """A ternary whose two edges carry different kinds, in the PROBE body.

        The helper form reaches the join too, but only if that helper happens
        to get hot; the probe is called `warm` times by construction, so this
        one is always in compiled code. Both halves matter -- the value is
        printed AND compared against null, since a join that survives to a use
        is a different path from one that goes straight out through x0.
        """
        r = self.rng
        a, b = r.choice(MIX_RETURN_PAIRS)
        var = self.fresh("j")
        cond = r.choice([f"n % {r.randint(2, 5)} == 0", self.bool_expr()])
        out = [f"let {var} = {cond} ? {a} : {b}",
               f"print({var})"]
        if r.random() < 0.5:
            out.append(f"if {var} == null {{ acc = acc +% 1 }}")
        return Node(*out)

    def st_mix_return(self, depth):
        """Print what a kind-disagreeing function returned.

        Printed rather than consumed: the value has no single type, so there is
        nothing to do with it arithmetically, and stdout is what the runner
        diffs anyway. The modulus keeps every edge reachable.
        """
        r = self.rng
        name = r.choice(self.mixers)
        return Node(f"print({name}(n % {r.randint(3, 12)}))")
