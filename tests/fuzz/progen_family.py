from progen_program import Node, line


class Families:
    def try_call(self, tr):
        """A `try` around a CALL whose compiled callee raises.

        st_try only ever raises inline, where the overflow guard resumes at its
        own instruction inside the region. A raise that comes back OUT of a
        compiled callee takes the caller's exception exit instead, and a
        compiled body has no frame for the unwinder to search -- so a call arm
        that forgets to decline inside a `try` lets the error escape the
        handler. The closure-in-a-local arm did exactly that
        (tests/lang/test_jit_try_across_calls.jai), and nothing here could
        reach it: no call was ever made inside a `try`, and no function value
        was ever called at all.

        Returns the helpers it needs and the statement. Every raise is an
        OverflowError and every site catches it, so no configuration may let
        one escape.
        """
        limit = tr.randint(3, 40)
        big = "4611686018427387904"
        raiser = self.fresh("ovf")
        helpers = []
        if tr.random() < 0.5:
            helpers.append(
                f"fn {raiser}(k: int) -> int {{\n"
                f"    if k < {limit} {{ return k *% {tr.randint(2, 9)} +% 1 }}\n"
                f"    return {big} * (k - {limit} + 2)\n"
                f"}}")
        else:
            # Raised two frames down, by a recursive body too big to inline
            # that doubles 2^62 once per level.
            deep = self.fresh("ovfr")
            helpers.append(
                f"fn {deep}(k: int) -> int {{\n"
                f"    if k <= 0 {{ return {big} }}\n"
                f"    return {deep}(k - 1) * 2\n"
                f"}}")
            helpers.append(
                f"fn {raiser}(k: int) -> int {{\n"
                f"    if k < {limit} {{ return k *% 3 }}\n"
                f"    return {deep}(k - {limit}) +% 1\n"
                f"}}")
        # Two different answers, so a handler that is skipped for the one
        # outside it changes the result rather than reproducing it.
        miss = tr.randint(1, 9999)
        outer = miss + tr.randint(1, 9999)
        holder = self.fresh("tc")
        helpers.append(
            f"fn {holder}(f: fn(int) -> int, k: int) -> int {{\n"
            f"    try {{\n"
            f"        return f(k)\n"
            f"    }} catch _e: OverflowError {{\n"
            f"        return -{miss}\n"
            f"    }}\n"
            f"}}")
        arg = f"n % {limit + tr.randint(2, 20)}"

        def guarded(call):
            return Node("try {",
                        [line(f"acc = acc +% {call}")],
                        "} catch _e: OverflowError {",
                        [line(f"acc = acc -% {outer}")],
                        "}")

        site = tr.randrange(4)
        if site == 0:
            # Through a function parameter, the try in the callee's caller.
            node = line(f"acc = acc +% {holder}({raiser}, {arg})")
        elif site == 1:
            # A direct call, the try in the probe itself.
            node = guarded(f"{raiser}({arg})")
        elif site == 2:
            # A function value held in a local, called inside the probe's try.
            g = self.fresh("g")
            node = Node(f"let {g}: fn(int) -> int = {raiser}",
                        *guarded(f"{g}({arg})").parts)
        else:
            # The try inside a loop, so the loop head is outside the region.
            q = self.fresh("q")
            node = Node(f"for {q} in 0..{tr.randint(2, 4)} {{",
                        [guarded(f"{holder}({raiser}, ({arg}) + {q})")],
                        "}")
        return helpers, node

    def deopt_call(self, dr):
        """A callee that writes, then deoptimises after the write.

        Every callee here reads `holder.k` AFTER its effect, and `holder` is a
        global the probe swaps from the base class to a subclass part-way
        through the run -- after the callee has compiled against the base. So
        from that call on, the compiled callee stops at the field read with its
        write already done, and answers its caller "finish me from here". A
        call arm that instead runs the call again from the top repeats the
        write: the closure-call arm did, one `push` becoming two
        (tests/lang/test_jit_deopt_runs_once.jai). The count of every effect
        is folded into `acc` after each call, so the first repeat changes the
        digest.

        Returns the classes, the helpers and the probe statement. Everything
        the statement needs is in its own strings, so a reduction can drop the
        whole thing but not half of it.
        """
        warm = self.prog.warm
        base = self.fresh("DkBase")
        wide = self.fresh("DkWide")
        holder = self.fresh("dkh")
        log = self.fresh("dkl")
        bump = self.fresh("dkg")
        tobj = self.fresh("dkt")
        classes = [
            f"class {base} {{\n"
            f"    pub var k: int\n"
            f"    pub var hits: int\n"
            f"    pub fn init(self, k: int) {{\n"
            f"        self.k = k\n"
            f"        self.hits = 0\n"
            f"    }}\n"
            f"    pub fn hit(self, x: int) -> int {{\n"
            f"        self.hits = self.hits +% 1\n"
            f"        {log}.push(x)\n"
            f"        return {holder}.k +% x\n"
            f"    }}\n"
            f"}}",
            f"class {wide} extends {base} {{\n"
            f"    pub var extra: int\n"
            f"    fn init(self, k: int) {{\n"
            f"        super.init(k)\n"
            f"        self.extra = 7\n"
            f"    }}\n"
            f"}}",
        ]
        helpers = [
            f"var {holder}: {base} = {base}({dr.randint(1, 9)})\n"
            f"var {log}: list[int] = []\n"
            f"var {bump} = 0\n"
            f"var {tobj}: {base} = {base}(0)",
        ]
        effect = dr.choice([
            f"{log}.push(x)",
            f"{bump} = {bump} +% x +% 1",
            f"{tobj}.hits = {tobj}.hits +% x +% 1",
        ])
        callee = self.fresh("dkc")
        helpers.append(
            f"fn {callee}(x: int) -> int {{\n"
            f"    {effect}\n"
            f"    return {holder}.k +% x\n"
            f"}}")
        arg = f"n % {dr.randint(3, 11)}"
        lines = []
        site = dr.randrange(7)
        if site == 0:
            # Through a function parameter: the closure-call arm. `r + 0`
            # (not `+%`) keeps the forwarder small enough for the inliner,
            # which used to admit it and run the call inside the inline;
            # `r` is a small int, so the checked add cannot raise.
            via = self.fresh("dkv")
            helpers.append(
                f"fn {via}(f: fn(int) -> int, x: int) -> int {{\n"
                f"    let r = f(x)\n"
                f"    return r + 0\n"
                f"}}")
            lines.append(f"acc = acc +% {via}({callee}, {arg})")
        elif site == 1:
            # A function value held in the probe's own local.
            g = self.fresh("g")
            lines.append(f"let {g}: fn(int) -> int = {callee}")
            lines.append(f"acc = acc +% {g}({arg})")
        elif site == 2:
            # A direct call to the global function.
            lines.append(f"acc = acc +% {callee}({arg})")
        elif site == 3:
            # A method that writes its receiver and a global list.
            lines.append(f"acc = acc +% {tobj}.hit({arg})")
        elif site == 4:
            # The callee only writes; its CALLER deoptimises after the call,
            # and that caller is called directly by one holding the function
            # value in a register.
            plain = self.fresh("dkp")
            outer = self.fresh("dko")
            drive = self.fresh("dkd")
            helpers.append(
                f"fn {plain}(x: int) -> int {{\n"
                f"    {effect}\n"
                f"    return x +% 1\n"
                f"}}")
            helpers.append(
                f"fn {outer}(f: fn(int) -> int, x: int) -> int {{\n"
                f"    let r = f(x)\n"
                f"    return r +% {holder}.k\n"
                f"}}")
            helpers.append(
                f"fn {drive}(f: fn(int) -> int, x: int) -> int {{\n"
                f"    let r = {outer}(f, x)\n"
                f"    return r +% 0\n"
                f"}}")
            lines.append(f"acc = acc +% {drive}({plain}, {arg})")
        elif site == 5:
            # A forwarder small enough to inline, called in a loop: the
            # inliner used to admit its call through `f`, and the closure
            # arm then ran inside the inline with the caller's registers.
            fwd = self.fresh("dkf")
            loop = self.fresh("dkr")
            helpers.append(
                f"fn {fwd}(f: fn(int) -> int, x: int) -> int {{\n"
                f"    let r = f(x)\n"
                f"    return r + 0\n"
                f"}}")
            # The second accumulator moves the register the arm misread
            # onto one holding an int, where the load faulted every run.
            helpers.append(
                f"fn {loop}(f: fn(int) -> int, k: int, m: int) -> int {{\n"
                f"    var t = 0\n"
                f"    var u = 3\n"
                f"    for i in 0..k {{\n"
                f"        u = u +% m\n"
                f"        t = t +% {fwd}(f, i) +% u\n"
                f"    }}\n"
                f"    return t\n"
                f"}}")
            lines.append(f"acc = acc +% {loop}({callee}, {arg}, n)")
        else:
            # A parameter the callee never reads while it compiles: null on
            # every early call, and the read sits past a lambda, which the
            # tier has no arm for, so the rest is interpreted. The caller
            # that later passes a real value is warmed with one.
            lazy = self.fresh("dkz")
            drive = self.fresh("dku")
            helpers.append(
                f"fn {lazy}(x: int, d: int?) -> int {{\n"
                f"    {effect}\n"
                f"    if x < 100000 {{\n"
                f"        let gg = |y| y + x\n"
                f"        if d is not null {{\n"
                f"            return x +% d\n"
                f"        }}\n"
                f"        return x +% 1\n"
                f"    }}\n"
                f"    return x\n"
                f"}}")
            helpers.append(
                f"fn {drive}(x: int, d: int?) -> int {{\n"
                f"    let r = {lazy}(x, d)\n"
                f"    return r +% 0\n"
                f"}}")
            half = max(1, warm // 2)
            lines.append(f"if n < {half} {{ acc = acc +% {lazy}({arg}, null) }}")
            lines.append(f"if n >= {half} {{ acc = acc +% {drive}({arg}, n % 5) }}")
        lo = max(1, warm // 4)
        hi = max(lo, (3 * warm) // 4)
        swap = dr.randint(lo, hi)
        head = f"if n == {swap} {{ {holder} = {wide}({dr.randint(1, 9)}) }}"
        tail = (f"acc = acc +% {log}.len() +% {bump} +% {tobj}.hits")
        return classes, helpers, Node(head, *lines, tail)

    def self_call(self, sr):
        """A recursive callee whose effect runs in a tail it never compiled.

        The compiled walk stops at a lambda (the tier has no arm for one), so
        whatever follows it -- here the effect -- is interpreted. Every leaf
        activation therefore deoptimises, and the compiled self-call one level
        up FINISHES it in the interpreter, effect included, then carries on
        compiled. Or the effect sits in a non-recursive callee's own
        interpreted tail, and the finish runs that. Either way no compiled
        instruction of the recursive body writes, and a self-call used not to
        count as a write, so the body advertised jitFuncNoWrite; when it then
        deoptimised AFTER its self-call (the `holder` swap, or a finished call
        answering null where the self-call took an int), a compiled caller ran
        it again from the top and the effect happened twice
        (tests/lang/test_jit_self_call_runs_once.jai). JAITHON_JIT_DEOPT_STRESS
        cannot find this: it fails guards, and nothing here needs one to.

        Returns the classes, the helpers and the probe statement, like
        deopt_call.
        """
        warm = self.prog.warm
        base = self.fresh("ScBase")
        wide = self.fresh("ScWide")
        holder = self.fresh("sch")
        log = self.fresh("scl")
        bump = self.fresh("scg")
        tobj = self.fresh("sct")
        flag = self.fresh("scz")
        classes = [
            f"class {base} {{\n"
            f"    pub var k: int\n"
            f"    pub var hits: int\n"
            f"    pub fn init(self, k: int) {{\n"
            f"        self.k = k\n"
            f"        self.hits = 0\n"
            f"    }}\n"
            f"}}",
            f"class {wide} extends {base} {{\n"
            f"    pub var extra: int\n"
            f"    fn init(self, k: int) {{\n"
            f"        super.init(k)\n"
            f"        self.extra = 7\n"
            f"    }}\n"
            f"}}",
        ]
        helpers = [
            f"var {holder}: {base} = {base}({sr.randint(1, 9)})\n"
            f"var {log}: list[int] = []\n"
            f"var {bump} = 0\n"
            f"var {tobj}: {base} = {base}(0)\n"
            f"var {flag} = false",
        ]
        effect = sr.choice([
            f"{log}.push(n +% 1)",
            f"{bump} = {bump} +% n +% 1",
            f"{tobj}.hits = {tobj}.hits +% n +% 1",
        ])
        # The nullable form deoptimises on the self-call's own result record
        # rather than on a guard: the outer level returns what it got, so the
        # compiled self-call takes an int and the finished leaf answers null.
        nullable = sr.random() < 0.25
        rt = "int?" if nullable else "int"
        rec = self.fresh("scr")
        if nullable:
            helpers.append(
                f"fn {rec}(n: int) -> int? {{\n"
                f"    if n > 0 {{\n"
                f"        let v = {rec}(n - 1)\n"
                f"        return v\n"
                f"    }}\n"
                f"    let gg = |y| y + n\n"
                f"    {effect}\n"
                f"    if {flag} {{\n"
                f"        return null\n"
                f"    }}\n"
                f"    return {sr.randint(0, 9)}\n"
                f"}}")
        elif sr.random() < 0.5:
            helpers.append(
                f"fn {rec}(n: int) -> int {{\n"
                f"    if n > 0 {{\n"
                f"        let v = {rec}(n - 1)\n"
                f"        return v + {holder}.k\n"
                f"    }}\n"
                f"    let gg = |y| y + n\n"
                f"    {effect}\n"
                f"    return {sr.randint(0, 9)}\n"
                f"}}")
        else:
            # Every instruction of the recursive body compiles and none of
            # them writes; the effect is in the callee's interpreted tail.
            tw = self.fresh("scw")
            helpers.append(
                f"fn {tw}(n: int) -> int {{\n"
                f"    if n > 100000 {{\n"
                f"        return n\n"
                f"    }}\n"
                f"    let gg = |y| y + n\n"
                f"    {effect}\n"
                f"    return {sr.randint(0, 9)}\n"
                f"}}")
            helpers.append(
                f"fn {rec}(n: int) -> int {{\n"
                f"    if n > 0 {{\n"
                f"        let v = {rec}(n - 1)\n"
                f"        return v + {holder}.k\n"
                f"    }}\n"
                f"    return {tw}(n) + 0\n"
                f"}}")
        # The caller has to answer null; any non-null answer is a small int.
        miss = sr.randint(10, 99)
        settle = (f"    if q is null {{\n"
                  f"        return {miss}\n"
                  f"    }}\n") if nullable else ""
        arg = f"n % {sr.randint(2, 4)} + {sr.randint(0, 1)}"
        lines = []
        # Every site is a compiled helper rather than the probe itself: a
        # probe rarely compiles whole, and over 400 seeds a call made from
        # one found the bug in none of the 42 programs that drew it.
        site = sr.randrange(5)
        if site == 0:
            # Through a function parameter: the closure-call arm.
            via = self.fresh("scv")
            helpers.append(
                f"fn {via}(f: fn(int) -> {rt}, x: int) -> int {{\n"
                f"    let q = f(x)\n"
                f"{settle}"
                f"    return q + 0\n"
                f"}}")
            lines.append(f"acc = acc +% {via}({rec}, {arg})")
        elif site == 1:
            # A direct call from a compiled forwarder: emitDirectCall.
            drive = self.fresh("scd")
            helpers.append(
                f"fn {drive}(x: int) -> int {{\n"
                f"    let q = {rec}(x)\n"
                f"{settle}"
                f"    return q + 0\n"
                f"}}")
            lines.append(f"acc = acc +% {drive}({arg})")
        elif site == 2:
            # One level further out: the forwarder reads `holder` after the
            # call, so it is the body that deoptimises -- and it wrote nothing
            # it compiled either, because its callee claimed not to.
            fw = self.fresh("sco")
            drive = self.fresh("scd")
            helpers.append(
                f"fn {fw}(x: int) -> int {{\n"
                f"    let q = {rec}(x)\n"
                f"{settle}"
                f"    return q + {holder}.k\n"
                f"}}")
            helpers.append(
                f"fn {drive}(x: int) -> int {{\n"
                f"    let q = {fw}(x)\n"
                f"    return q + 0\n"
                f"}}")
            lines.append(f"acc = acc +% {drive}({arg})")
        elif site == 3:
            # A method that calls it and then reads `holder`: the method
            # itself writes nothing it compiled, so its own compiled caller
            # re-ran it when the read deoptimised.
            user = self.fresh("ScUse")
            uobj = self.fresh("scu")
            drive = self.fresh("scm")
            msettle = (f"        if r is null {{\n"
                       f"            return {miss}\n"
                       f"        }}\n") if nullable else ""
            classes.append(
                f"class {user} {{\n"
                f"    pub var u: int\n"
                f"    pub fn init(self) {{\n"
                f"        self.u = 1\n"
                f"    }}\n"
                f"    pub fn go(self, x: int) -> int {{\n"
                f"        let r = {rec}(x)\n"
                f"{msettle}"
                f"        return r + {holder}.k\n"
                f"    }}\n"
                f"}}")
            helpers.append(f"var {uobj}: {user} = {user}()")
            helpers.append(
                f"fn {drive}(x: int) -> int {{\n"
                f"    let q = {uobj}.go(x)\n"
                f"    return q + 0\n"
                f"}}")
            lines.append(f"acc = acc +% {drive}({arg})")
        else:
            # A loop calling it through a parameter, for the OSR tier.
            loop = self.fresh("scp")
            use = (f"        if q is not null {{\n"
                   f"            t = t + q\n"
                   f"        }}\n") if nullable else f"        t = t + q\n"
            helpers.append(
                f"fn {loop}(f: fn(int) -> {rt}, k: int) -> int {{\n"
                f"    var t = 0\n"
                f"    for i in 0..k {{\n"
                f"        let q = f(i % 3 + 1)\n"
                f"{use}"
                f"    }}\n"
                f"    return t\n"
                f"}}")
            lines.append(f"acc = acc +% {loop}({rec}, n % 4 + 1)")
        lo = max(1, warm // 4)
        hi = max(lo, (3 * warm) // 4)
        swap = sr.randint(lo, hi)
        head = Node(f"if n == {swap} {{",
                    [line(f"{holder} = {wide}({sr.randint(1, 9)})"),
                     line(f"{flag} = true")],
                    "}")
        tail = (f"acc = acc +% {log}.len() +% {bump} +% {tobj}.hits")
        return classes, helpers, Node(*head.parts, *lines, tail)

    def labelled_iter(self, lr):
        """A labelled `continue` or `break` out of a nested `for x in <list>`.

        st_labelled nests a range in a range, and a range keeps nothing on the
        operand stack. A `for x in <list>` keeps its iterator there, and an OSR
        region that ends at a labelled `continue` (findLoopEnd's prefix) leaves
        by branching out WITH it: the exit stub used to hand back the locals
        only, the interpreter ran the rest of the body one entry short, and the
        inner loop's next step raised "for-loop expected an iterator"
        (tests/golden/jit_osr_exit_keeps_stack.jai). The nested range loop in
        front is what gets the body its first compiled form early, so the
        outer head's back edge reaches the safepoint that compiles it.

        Returns the helper and the probe statement.
        """
        name = self.fresh("lit")
        label = f"'LI{self.uid}"
        elems = [lr.randint(-9, 9) for _ in range(lr.randint(2, 5))]
        pick = lr.choice(elems)
        hi = lr.randint(3, 40)
        if lr.random() < 0.5:
            src = "[" + ", ".join(str(v) for v in elems) + "]"
            prelude = ""
        else:
            # A list built at run time, so its storage is the unboxed kind a
            # push makes rather than a boxed literal.
            src = self.fresh("lv")
            prelude = (f"    var {src}: list[int] = []\n"
                       f"    for v in [{', '.join(str(v) for v in elems)}] "
                       f"{{ {src}.push(v +% (n % 3)) }}\n")
            pick = f"({pick} +% (n % 3))"
        if lr.random() < 0.5:
            head = f"{label}: for i in 0..(n % {hi} +% 2) {{"
        else:
            # The outer loop over a list too: its iterator is below the model,
            # the inner one on it.
            head = (f"{label}: for i in "
                    f"[{', '.join(str(lr.randint(0, 50)) for _ in range(lr.randint(2, 6)))}] {{")
        warm = (f"        for k in 0..{lr.randint(1, 16)} {{ s = s +% k }}\n"
                if lr.random() < 0.7 else "")
        jump = lr.choice(["continue", "continue", "break"])
        stop = (f"            if i == {lr.randint(0, 8)} {{ break {label} }}\n"
                if lr.random() < 0.4 else "")
        tail = (f"        total = total +% {lr.randint(1, 99)}\n"
                if lr.random() < 0.5 else "")
        helper = (f"fn {name}(n: int) -> int {{\n"
                  f"    var total = 0\n"
                  f"    var s = 0\n"
                  f"{prelude}"
                  f"    {head}\n"
                  f"{warm}"
                  f"        for x in {src} {{\n"
                  f"            if x == {pick} {{ {jump} {label} }}\n"
                  f"{stop}"
                  f"            total = total *% 31 +% (i *% x +% s)\n"
                  f"        }}\n"
                  f"{tail}"
                  f"    }}\n"
                  f"    return total +% s\n"
                  f"}}")
        return helper, line(f"acc = acc +% {name}(n)")
