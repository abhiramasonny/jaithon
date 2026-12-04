#: Bare-metal front end for the typed tier: checks the allocation-free subset and emits one C unit.
#: `firmware_c` is what `scripts/baremetal/build.sh` runs; the unit links against the Cortex-M runtime.
from jaithon.ast import Node, NodeKind, OpKind, DeclKind
from jaithon.compile.mod import read_text
from jaithon.compile.check.ctx import arg_value
from .build import kind_code, Unit
from .mod import front, gather
from .cgen import emit_unit_with, C_PRELUDE
from .ir import S_FALLBACK
from jaithon.compile.check.modsig.path import resolve_module_path

let _ALLOWED_MODULES: list[str] = ["std.math", "std.linalg", "std.baremetal"]
let _NO_MODULES: list[str] = ["std.gpu", "std.isolate", "std.thread", "std.device", "std.shm"]
let _HEAP_BUILTINS: list[str] = [
    "list",
    "dict",
    "set",
    "str",
    "tuple",
    "sorted",
    "reversed",
    "zip",
    "enumerate",
    "map",
    "filter",
    "input",
    "open",
    "repr",
    "spawn",
    "Isolate",
]
let _HEAP_METHODS: list[str] = [
    "append",
    "push",
    "pop",
    "insert",
    "extend",
    "remove",
    "clear",
    "keys",
    "values",
    "items",
    "add",
    "join",
    "split",
    "format",
    "copy",
    "sort",
    "reverse",
]
let _BANNED_KINDS: dict[NodeKind, str] = {
    NodeKind.DictLit: "dicts need the heap",
    NodeKind.SetLit: "sets need the heap",
    NodeKind.Comprehension: "comprehensions allocate",
    NodeKind.Lambda: "closures allocate",
    NodeKind.AnonFn: "closures allocate",
    NodeKind.Slice: "slices allocate",
    NodeKind.Throw: "exceptions are limited to compiler-inserted guard failures",
    NodeKind.ThrowExpr: "exceptions are limited to compiler-inserted guard failures",
    NodeKind.Try: "exceptions are limited to compiler-inserted guard failures",
    NodeKind.Defer: "exceptions are limited to compiler-inserted guard failures",
    NodeKind.Assert: "exceptions are limited to compiler-inserted guard failures",
    NodeKind.Yield: "generators and async need the heap",
    NodeKind.Await: "generators and async need the heap",
    NodeKind.NullLit: "optionals are not available",
    NodeKind.Coalesce: "optionals are not available",
    NodeKind.OptMember: "optionals are not available",
    NodeKind.MatchExpr: "match is not available",
    NodeKind.Match: "match is not available",
    NodeKind.TupleLit: "tuples are not available",
}
let _INTRINSIC_DECL: dict[str, str] = {
    "wait_tick": "fn wait_tick() -> void { return }",
    "ticks": "fn ticks() -> int { return 0 }",
    "cycles": "fn cycles() -> int { return 0 }",
    "overruns": "fn overruns() -> int { return 0 }",
    "__bm_puts": "fn __bm_puts(id: int) -> void { return }",
    "__bm_putint": "fn __bm_putint(x: int) -> void { return }",
    "__bm_putf": "fn __bm_putf(x: float, digits: int) -> void { return }",
    "__bm_putnl": "fn __bm_putnl() -> void { return }",
    "__bm_attach": "fn __bm_attach(irq: int, handler: int) -> void { return }",
}
let _INTRINSIC_C: dict[str, str] = {
    "wait_tick": "bm_wait_tick(); return 0;",
    "ticks": "out[0] = bm_ticks(); return 0;",
    "cycles": "out[0] = bm_cycles(); return 0;",
    "overruns": "out[0] = bm_overruns(); return 0;",
    "__bm_puts": "bm_puts(bm_strings[xs[0]]); return 0;",
    "__bm_putint": "bm_putint(xs[0]); return 0;",
    "__bm_putf": "bm_putf(ds[0], xs[0]); return 0;",
    "__bm_putnl": "bm_putnl(); return 0;",
    "__bm_attach": "bm_irq_handlers[xs[0]] = bm_isr_table[xs[1]]; return 0;",
}
#: C bodies of the `@intrinsic` functions any firmware module may declare (jaistm32.hw declares
#: them with host stand-ins): volatile register access, barriers, interrupt masking, shared slots.
let _HW_C: dict[str, str] = {
    "reg_read": "out[0] = (int64_t)*(volatile uint32_t *)(uintptr_t)xs[0]; return 0;",
    "reg_write": "*(volatile uint32_t *)(uintptr_t)xs[0] = (uint32_t)xs[1]; return 0;",
    "reg_read16": "out[0] = (int64_t)*(volatile uint16_t *)(uintptr_t)xs[0]; return 0;",
    "reg_write16": "*(volatile uint16_t *)(uintptr_t)xs[0] = (uint16_t)xs[1]; return 0;",
    "reg_read8": "out[0] = (int64_t)*(volatile uint8_t *)(uintptr_t)xs[0]; return 0;",
    "reg_write8": "*(volatile uint8_t *)(uintptr_t)xs[0] = (uint8_t)xs[1]; return 0;",
    "dsb": "__asm volatile(\"dsb\" ::: \"memory\"); return 0;",
    "isb": "__asm volatile(\"isb\" ::: \"memory\"); return 0;",
    "wfi": "__asm volatile(\"wfi\" ::: \"memory\"); return 0;",
    "irq_off": "uint32_t m; __asm volatile(\"mrs %0, primask\\n cpsid i\" : \"=r\"(m) :: \"memory\"); out[0] = m; return 0;",
    "irq_restore": "if (xs[0] == 0) __asm volatile(\"cpsie i\" ::: \"memory\"); return 0;",
    "shared_load": "if ((uint64_t)xs[2] >= (uint64_t)xs[1]) { out[0] = xs[2]; out[1] = xs[1]; return 2; } out[0] = ((volatile int64_t *)(intptr_t)xs[0])[xs[2]]; return 0;",
    "shared_store": "if ((uint64_t)xs[2] >= (uint64_t)xs[1]) { out[0] = xs[2]; out[1] = xs[1]; return 2; } ((volatile int64_t *)(intptr_t)xs[0])[xs[2]] = xs[3]; __asm volatile(\"\" ::: \"memory\"); return 0;",
    "core_hz": "out[0] = bm_core_hz(); return 0;",
    "set_core_hz": "bm_set_core_hz((uint32_t)xs[0]); return 0;",
    "board_id": "out[0] = BM_BOARD; return 0;",
    "str_char": "out[0] = (unsigned char)bm_strings[xs[0]][xs[1]]; return 0;",
}
#: The strings `jaistm32.text` reaches by id (`S_PANIC` ...), first in every firmware's table.
let _RESERVED_STRINGS: list[str] = [
    "panic: ",
    "tier entry guard failed",
    "IndexError: list index ",
    " out of range for length ",
    "OverflowError: integer overflow in unary '-'",
    "OverflowError: abs(INT_MIN) is 2**63, too large for an int",
    "OverflowError: integer overflow in '",
    "'; use '",
    "%' to wrap",
    "DivisionByZeroError: integer division by zero",
    "DivisionByZeroError: float division by zero",
    "DivisionByZeroError: division by zero",
    "ValueError: negative shift count",
    "TypeError: ordered comparison with NaN",
    "ValueError: sqrt is undefined for a negative argument, got ",
    "ValueError: int() of a float outside the int range: ",
    "runtime error, status ",
    "nan",
    "inf",
    "+",
    "-",
    "*",
    "//",
    "-",
    "**",
]
#: Print and console functions the lowering calls, from `jaistm32.text` and `jaistm32.console`.
let _TEXT_IMPORTS: str = "from jaistm32.text import put_str as __bm_puts, put_int as __bm_putint, put_fixed as __bm_putf, put_nl as __bm_putnl, panic_status as __bm_panic_status\nfrom jaistm32.console import init as __bm_console_init\nfn __bm_panic(status: int, a: int, b: int, f: float) -> void {\n    __bm_panic_status(status, a, b, f)\n}\n"
let _PRINT_NAMES: list[str] = ["__bm_puts", "__bm_putint", "__bm_putf", "__bm_putnl"]

let _LIST_TYPES: dict[str, str] = {
    "f": "list[float]",
    "i": "list[int]",
    "b": "list[bool]",
    "s": "list[f32]",
}
let _LIST_C: dict[str, str] = {"f": "double", "i": "int64_t", "b": "uint8_t", "s": "float"}

class _Static {
    pub var name: str
    pub var code: str
    pub var size: int
    #: C initializer items for a list of constants, empty when main fills it.
    pub var data: list[str]

    pub fn init(self, name: str, code: str, size: int) {
        self.name = name
        self.code = code
        self.size = size
        self.data = []
    }
}

class _Lowering {
    pub var path: str
    pub var text: str
    pub var unit: Unit
    pub var errors: list[str]
    pub var repls: list[tuple[int, int, str]]
    pub var strings: list[str]
    pub var used: set[str]
    pub var statics: list[_Static]
    #: `attach_interrupt` handlers in order: name and the node that named it.
    pub var handlers: list[str]
    pub var handler_nodes: list[Node]
    pub var attachable: set[str]
    pub var consts_tail: list[str]
    pub var imported_ints: dict[str, int]

    pub fn init(self, path: str, text: str, unit: Unit) {
        self.path = path
        self.text = text
        self.unit = unit
        self.errors = []
        self.repls = []
        self.strings = _RESERVED_STRINGS.copy()
        self.used = set()
        self.statics = []
        self.handlers = []
        self.handler_nodes = []
        self.attachable = set()
        self.consts_tail = []
        self.imported_ints = {}
    }

    pub fn err(self, node: Node, what: str) -> void {
        let (line, col) = node.span.line_column(self.text)
        self.errors.push(f"{self.path}:{line}:{col}: error: {what}")
    }

    fn blank(self, start: int, end: int) -> str {
        var out = ""
        for ch in self.text[start:end] {
            if ch == "\n" { out += "\n" }
        }
        return out
    }

    fn string_id(self, chars: str) -> int {
        for (k, s) in self.strings.enumerate() {
            if s == chars { return k }
        }
        self.strings.push(chars)
        return self.strings.len() - 1
    }

    fn const_int(self, node: Node) -> int? {
        let kind = node.kind
        if kind == NodeKind.IntLit { return node.number("intLit") }
        if kind == NodeKind.Ident {
            let name = node.text("name")
            if name in self.unit.consts { return self.const_int(self.unit.consts[name]) }
            if name in self.imported_ints { return self.imported_ints[name] }
            return null
        }
        if kind == NodeKind.Unary and node.op() == OpKind.Neg {
            let v = self.const_int(node.require("operand"))
            if v is null { return null }
            return -(v ?? 0)
        }
        if kind == NodeKind.Binary {
            let a = self.const_int(node.require("left"))
            let b = self.const_int(node.require("right"))
            if a is null or b is null { return null }
            let x = a ?? 0
            let y = b ?? 0
            let op = node.op()
            if op == OpKind.Add { return x + y }
            if op == OpKind.Sub { return x - y }
            if op == OpKind.Mul { return x * y }
            if op == OpKind.FloorDiv and y != 0 { return x // y }
            if op == OpKind.Shl and y >= 0 and y < 32 { return x << y }
        }
        return null
    }

    fn is_zero(self, node: Node) -> bool {
        if node.kind == NodeKind.IntLit { return node.number("intLit") == 0 }
        if node.kind == NodeKind.BoolLit { return not node.flag("boolLit") }
        if node.kind == NodeKind.FloatLit {
            let v: float = node.get("floatLit")
            return v == 0.0 and self.text[node.span.start:node.span.start + 1] != "-"
        }
        return false
    }

    fn is_list_init(self, init: Node) -> bool {
        if init.kind == NodeKind.ListLit { return true }
        if init.kind == NodeKind.Binary and init.op() == OpKind.Mul {
            return init.require("left").kind == NodeKind.ListLit or
                init.require("right").kind == NodeKind.ListLit
        }
        return false
    }

    fn static_list(self, decl: Node) -> bool {
        let pat = decl.require("pattern")
        let init = _uncast(decl.require("init"))
        if pat.kind != NodeKind.PatBind {
            self.err(decl, "list declarations must bind a single name")
            return true
        }
        let name = pat.text("name")
        var code = kind_code(self.unit.ctx.type_of(pat))
        let declared = decl.type_field("declaredType")
        if declared is not null {
            let t = (declared ?? (throw ValueError("type"))).to_source().replace(" ", "")
            if t == "list[f32]" or t == "list[float32]" { code = "s" }
        }
        if code not in _LIST_TYPES {
            self.err(decl, f"`{name}` must be a list of float, int or bool")
            return true
        }
        var lit: Node = init
        var size = -1
        var fill: Node? = null
        if init.kind == NodeKind.ListLit {
            size = init.child_list("items").len()
        } else {
            var count: Node = init.require("right")
            lit = init.require("left")
            if lit.kind != NodeKind.ListLit {
                lit = init.require("right")
                count = init.require("left")
            }
            let items = lit.child_list("items")
            let n = self.const_int(count)
            if items.len() != 1 or n is null {
                self.err(
                    decl,
                    f"the size of `{name}` must be a compile-time constant: write `[value] * SIZE` with a literal or const SIZE"
                )
                return true
            }
            size = n ?? 0
            fill = items[0]
        }
        if size < 1 or size > 65536 {
            self.err(decl, f"`{name}` must hold between 1 and 65536 elements, got {size}")
            return true
        }
        var lines: list[str] = []
        let items = lit.child_list("items")
        let st = _Static(name, code, size)
        if fill is null and items.len() > 0 {
            var data: list[str] = []
            for item in items {
                let c = self.c_const(item, code)
                if c == "" { break }
                data.push(c)
            }
            if data.len() == items.len() {
                st.data = data
                self.statics.push(st)
                self.repls.push(
                    (decl.span.start, decl.span.end, self.blank(decl.span.start, decl.span.end))
                )
                return true
            }
        }
        if fill is null {
            for (k, item) in items.enumerate() {
                if not self.is_zero(item) {
                    self.walk(item, "main")
                    lines.push(f"{name}[{k}] = {self.text[item.span.start:item.span.end]}")
                }
            }
        } else {
            let f = fill ?? lit
            self.walk(f, "main")
            if not self.is_zero(f) {
                lines.push(
                    f"for __bm_i in 0..{size} {{ {name}[__bm_i] = {self.text[f.span.start:f.span.end]} }}"
                )
            }
        }
        self.statics.push(st)
        self.repls.push(
            (
                decl.span.start,
                decl.span.end,
                "\n".join(lines) + self.blank(decl.span.start, decl.span.end)
            )
        )
        return true
    }

    #: The C text of a constant list item for storage `code`, or "" when it is not a constant.
    fn c_const(self, item: Node, code: str) -> str {
        var node = _uncast(item)
        var neg = false
        if node.kind == NodeKind.Unary and node.op() == OpKind.Neg {
            neg = true
            node = _uncast(node.require("operand"))
        }
        let sign = if neg { "-" } else { "" }
        if node.kind == NodeKind.IntLit and code == "i" {
            return f"{sign}{node.number('intLit')}LL"
        }
        if node.kind == NodeKind.BoolLit and code == "b" and not neg {
            return if node.flag("boolLit") { "1" } else { "0" }
        }
        if code == "f" or code == "s" {
            if node.kind == NodeKind.FloatLit {
                let t = self.text[node.span.start:node.span.end]
                for ch in t {
                    if not (ch >= "0" and ch <= "9" or ch == "." or ch == "e" or ch == "E" or ch == "-" or ch == "+") {
                        return ""
                    }
                }
                return sign + t
            }
            if node.kind == NodeKind.Ident and node.text("name") == "NAN" and not neg {
                return "NAN"
            }
            if node.kind == NodeKind.Ident and node.text("name") == "INF" {
                return sign + "INFINITY"
            }
        }
        return ""
    }

    fn attach(self, call: Node, stmt: Node) -> void {
        let args = call.records("args")
        if args.len() != 2 {
            self.err(call, "attach_interrupt takes an IRQ number and a handler function")
            return
        }
        let irq = arg_value(args[0]) ?? call
        let h = arg_value(args[1]) ?? call
        let n = self.const_int(irq)
        if n is null or (n ?? 0) < 0 or (n ?? 0) >= 240 {
            self.err(irq, "the IRQ number must be a constant from 0 to 239")
            return
        }
        if h.kind != NodeKind.Ident or h.text("name") not in self.unit.fns {
            self.err(h, "the handler must name a function of this file")
            return
        }
        let name = h.text("name")
        var k = self.handlers.len()
        for (j, other) in self.handlers.enumerate() {
            if other == name { k = j }
        }
        if k == self.handlers.len() {
            self.handlers.push(name)
            self.handler_nodes.push(h)
        }
        self.used.add("__bm_attach")
        self.repls.push((stmt.span.start, stmt.span.end, f"__bm_attach({n ?? 0}, {k})"))
    }

    fn print_stmt(self, call: Node, stmt: Node) -> void {
        let args = call.records("args")
        var lines: list[str] = []
        if args.len() > 1 {
            self.err(call, "print() takes one string literal or f-string on bare metal")
            return
        }
        if args.len() == 1 {
            let a = arg_value(args[0]) ?? call
            if a.kind == NodeKind.StrLit {
                lines.push(f"__bm_puts({self.string_id(a.opt_text('chars') ?? '')})")
            } elif a.kind == NodeKind.FString {
                for part in a.child_list("parts") {
                    self.interpolation(part, lines)
                }
            } else {
                self.err(a, "print() takes a string literal or f-string on bare metal")
                return
            }
        }
        lines.push("__bm_putnl()")
        for n in ["__bm_puts", "__bm_putint", "__bm_putf", "__bm_putnl"] { self.used.add(n) }
        self.repls.push((stmt.span.start, stmt.span.end, "\n".join(lines)))
    }

    fn interpolation(self, part: Node, lines: list[str]) -> void {
        if part.kind == NodeKind.StrLit {
            let chars = part.opt_text("chars") ?? ""
            if chars != "" { lines.push(f"__bm_puts({self.string_id(chars)})") }
            return
        }
        var expr: Node = part
        var spec = ""
        if part.kind == NodeKind.Call {
            let callee = part.child("callee")
            if callee is not null {
                let c = callee ?? part
                if c.kind == NodeKind.Member and c.text("name") == "__format__" {
                    expr = c.child("object") ?? part
                    let spec_args = part.records("args")
                    let sn = arg_value(spec_args[0])
                    spec = (sn ?? part).opt_text("chars") ?? ""
                }
            }
        }
        self.walk(expr, "print")
        let code = kind_code(self.unit.ctx.type_of(expr))
        let source = self.render(expr.span.start, expr.span.end, self.repls)
        if spec.starts_with(".") and spec.ends_with("f") and spec.len() > 2 {
            let digits = spec[1:spec.len() - 1]
            for ch in digits {
                if ch < "0" or ch > "9" {
                    self.err(part, f"unsupported format spec `{spec}`")
                    return
                }
            }
            if code == "F" {
                lines.push(f"__bm_putf({source}, {digits})")
            } elif code == "I" {
                lines.push(f"__bm_putf(float({source}), {digits})")
            } else {
                self.err(part, "only int and float values can be printed")
            }
        } elif spec == "" or spec == "d" {
            if code == "I" {
                lines.push(f"__bm_putint({source})")
            } elif code == "F" {
                self.err(
                    part,
                    "a float in print() needs an explicit precision, for example {x:.6f}"
                )
            } else {
                self.err(part, "only int and float values can be printed")
            }
        } else {
            self.err(part, f"unsupported format spec `{spec}`")
        }
    }

    fn walk(self, n: Node, fname: str) -> void {
        let kind = n.kind
        if kind in _BANNED_KINDS {
            self.err(n, f"{_BANNED_KINDS[kind]} (in `{fname}`)")
            return
        }
        if kind == NodeKind.FnDecl or kind == NodeKind.ClassDecl {
            self.err(n, "nested declarations are not available on bare metal")
            return
        }
        if kind == NodeKind.Member {
            let obj = n.child("object")
            if obj is not null and (obj ?? n).kind == NodeKind.Ident {
                let alias = (obj ?? n).text("name")
                if alias in self.unit.user_mods {
                    let mu: Unit = self.unit.user_mods[alias]
                    let name = n.text("name")
                    if name in mu.consts {
                        let v = _const_text(mu, mu.consts[name], mu.text)
                        if v == "" {
                            self.err(
                                n,
                                f"constant `{alias}.{name}` is not an int or float literal expression"
                            )
                        } else {
                            self.repls.push((n.span.start, n.span.end, f"({v})"))
                        }
                        return
                    }
                }
            }
        }
        if kind == NodeKind.StrLit {
            self.err(n, f"strings are only allowed as print() literals (in `{fname}`)")
            return
        }
        if kind == NodeKind.FString {
            self.err(n, f"f-strings are only allowed inside print() (in `{fname}`)")
            return
        }
        if kind == NodeKind.ListLit or
            kind == NodeKind.Binary and n.op() == OpKind.Mul and self.is_list_init(n) {
            self.err(
                n,
                f"lists are fixed-size statics: declare them at the top level of main with a literal size, not inside `{fname}`"
            )
            return
        }
        if kind == NodeKind.ExprStmt {
            let e = n.require("expr")
            if e.kind == NodeKind.Call and self.is_print(e) {
                self.print_stmt(e, n)
                return
            }
            if e.kind == NodeKind.Call and self.is_attach(e) {
                if fname != "main" {
                    self.err(e, "attach_interrupt is only allowed in main")
                } else {
                    self.attach(e, n)
                }
                return
            }
        }
        if kind == NodeKind.Call {
            let callee = n.require("callee")
            if callee.kind == NodeKind.Ident {
                let name = callee.text("name")
                if name == "print" { self.err(n, "print() is only allowed as a statement") }
                if name in _HEAP_BUILTINS and name not in self.unit.fns {
                    self.err(
                        n,
                        f"`{name}` needs heap allocation, which is not available on bare metal"
                    )
                }
            } elif callee.kind == NodeKind.Member and callee.text("name") in _HEAP_METHODS {
                self.err(
                    n,
                    f"`.{callee.text('name')}()` needs heap allocation, which is not available on bare metal"
                )
            }
        }
        for c in n.children() { self.walk(c, fname) }
    }

    fn is_print(self, call: Node) -> bool {
        let callee = call.require("callee")
        return callee.kind == NodeKind.Ident and
            callee.text("name") == "print" and
            "print" not in self.unit.fns
    }

    fn is_attach(self, call: Node) -> bool {
        let callee = call.require("callee")
        return callee.kind == NodeKind.Ident and
            callee.text("name") == "attach_interrupt" and
            "attach_interrupt" in self.attachable
    }

    fn calls_of(self, n: Node, out: set[str]) -> void {
        if n.kind == NodeKind.Call {
            let callee = n.require("callee")
            if callee.kind == NodeKind.Ident { out.add(callee.text("name")) }
        }
        if n.kind == NodeKind.Ident and n.text("name") in self.unit.fns { out.add(n.text("name")) }
        for c in n.children() { self.calls_of(c, out) }
    }

    fn module_file(self, stmt: Node) -> str {
        let source: str = stmt.get("path")
        var search: list[str] = []
        for entry in __prim__.module_path() { search.push(entry) }
        var dir = self.path
        while dir.len() > 0 and not dir.ends_with("/") { dir = dir[:dir.len() - 1] }
        let found = resolve_module_path(source, dir[:max(dir.len() - 1, 0)], search)
        if found is null or (found ?? "") not in self.unit.deps { return "" }
        return found ?? ""
    }

    fn user_module(self, stmt: Node) -> bool {
        if stmt.kind == NodeKind.Import {
            if not stmt.has("alias") { return false }
            let alias: str? = stmt.get("alias")
            return alias is not null and (alias ?? "") in self.unit.user_mods
        }
        let file = self.module_file(stmt)
        if file == "" { return false }
        self.import_consts(stmt, file)
        return true
    }

    #: Compiled code sees only its own module's constants, so imported integer and float constants
    #: are copied into the firmware source and dropped from the import.
    fn import_consts(self, stmt: Node, file: str) -> void {
        let text = read_text(file)
        let (mu, _p) = front(file, text)
        var kept: list[str] = []
        var copied = false
        for item in stmt.records("items") {
            let name: str = item["name"]
            let alias: str? = item.get("alias", null)
            if name in mu.consts {
                let v = _const_text(mu, mu.consts[name], text)
                if v == "" {
                    self.err(
                        stmt,
                        f"constant `{name}` of `{file}` is not an int or float literal expression"
                    )
                } else {
                    self.consts_tail.push(
                        f"const {alias ?? name}: {if v.contains('.') or v.contains('e') { 'float' } else { 'int' }} = {v}"
                    )
                    copied = true
                    let iv = _const_int(mu, mu.consts[name])
                    if iv is not null { self.imported_ints[alias ?? name] = iv ?? 0 }
                }
            } else {
                kept.push(if alias is null { name } else { f"{name} as {alias ?? name}" })
            }
        }
        if not copied { return }
        let source: str = stmt.get("path")
        let line = if kept.len() == 0 { "" } else { f"from {source} import {', '.join(kept)}" }
        self.repls.push(
            (stmt.span.start, stmt.span.end, line + self.blank(stmt.span.start, stmt.span.end))
        )
    }

    fn imports(self, program: Node) -> void {
        for stmt in program.child_list("stmts") {
            let kind = stmt.kind
            if kind != NodeKind.Import and kind != NodeKind.FromImport { continue }
            let source: str = stmt.get("path")
            if source in _NO_MODULES {
                self.err(
                    stmt,
                    f"`{source}` (isolates, threads and GPU) is not available on bare metal"
                )
            } elif source not in _ALLOWED_MODULES and
                (source.starts_with("std.") or source.starts_with("jaithon.")) {
                self.err(
                    stmt,
                    f"module `{source}` is not available on bare metal; only {', '.join(_ALLOWED_MODULES)} and compiled user modules are"
                )
            } elif source not in _ALLOWED_MODULES {
                if not self.user_module(stmt) {
                    self.err(
                        stmt,
                        f"module `{source}` is not available on bare metal: it must be a user module with @compile functions"
                    )
                }
            } elif source == "std.baremetal" {
                if kind != NodeKind.FromImport {
                    self.err(stmt, "use `from std.baremetal import ...`")
                    continue
                }
                for item in stmt.records("items") {
                    let name: str = item["name"]
                    let alias: str? = item.get("alias", null)
                    if name == "attach_interrupt" and alias is null {
                        self.attachable.add(name)
                    } elif alias is not null or
                        name not in _INTRINSIC_DECL or
                        name.starts_with("__") {
                        self.err(stmt, f"`{name}` is not a std.baremetal function (or is aliased)")
                    } else {
                        self.used.add(name)
                    }
                }
                self.repls.push(
                    (stmt.span.start, stmt.span.end, self.blank(stmt.span.start, stmt.span.end))
                )
            }
        }
    }

    pub fn run(self, program: Node) -> void {
        self.imports(program)
        var decls: dict[str, Node] = {}
        var compiled: list[str] = []
        var main_decl: Node? = null
        for stmt in program.child_list("stmts") {
            if stmt.kind == NodeKind.FnDecl {
                let name = stmt.text("name")
                decls[name] = stmt
                let ds: list[str]? = if stmt.has("decorators") {
                    stmt.get("decorators")
                } else {
                    null
                }
                for d in ds ?? [] {
                    if d == "compile" {
                        compiled.push(name)
                    } elif d == "gpu_kernel" or d == "kernel" {
                        self.err(stmt, "GPU kernels are not available on bare metal")
                    }
                }
                if name == "main" { main_decl = stmt }
            } elif stmt.kind == NodeKind.VarDecl {
                let init = stmt.child("init")
                if stmt.get("varDeclKind") != DeclKind.Const {
                    self.err(stmt, "module-level state is not available on bare metal; use const")
                } elif init is not null and (init ?? stmt).kind == NodeKind.ListLit {
                    self.err(
                        stmt,
                        "module-level lists are not available; declare lists inside main"
                    )
                }
            } elif stmt.kind != NodeKind.Import and
                stmt.kind != NodeKind.FromImport and
                stmt.kind != NodeKind.ClassDecl {
                self.err(stmt, "only functions, consts and imports are allowed at the top level")
            }
        }
        if main_decl is null {
            self.errors.push(f"{self.path}: error: no `fn main() -> void` entry point")
            return
        }
        let m = main_decl ?? program
        let rt = m.type_field("returnType")
        if m.records("params").len() > 0 or
            rt is not null and (rt ?? (throw ValueError("returnType"))).to_source() != "void" {
            self.err(m, "the entry point must be `fn main() -> void`")
        }
        var reach: set[str] = set()
        var work: list[str] = ["main"]
        for c in compiled { work.push(c) }
        while work.len() > 0 {
            let name = work.pop()
            if name in reach or name not in decls { continue }
            reach.add(name)
            var out: set[str] = set()
            self.calls_of(decls[name], out)
            for c in out { work.push(c) }
        }
        for name in decls.keys() {
            if name == "main" or name not in reach { continue }
            self.walk(decls[name].require("body"), name)
        }
        let body = m.require("body")
        for stmt in body.child_list("stmts") {
            if stmt.kind == NodeKind.VarDecl {
                let init = stmt.child("init")
                if init is not null and self.is_list_init(_uncast(init ?? stmt)) {
                    self.static_list(stmt)
                    continue
                }
            }
            self.walk(stmt, "main")
        }
    }

    fn render(self, start: int, end: int, repls: list[tuple[int, int, str]]) -> str {
        var inside = repls.copy()
        inside.sort(|r| r[0])
        var out = ""
        var at = start
        for (a, b, t) in inside {
            if a < start or b > end or a < at { continue }
            out += self.text[at:a] + t
            at = b
        }
        return out + self.text[at:end]
    }

    pub fn source(self, program: Node) -> str {
        let m = program.child_list("stmts").filter(|s| s.kind == NodeKind.FnDecl and s.text("name") == "main")[0]
        let body = m.require("body")
        let main_text = self.render(body.span.start, body.span.end, self.repls)
        var outside: list[tuple[int, int, str]] = []
        for r in self.repls {
            if r[0] < m.span.start or r[1] > m.span.end { outside.push(r) }
        }
        outside.push((m.span.start, m.span.end, self.blank(m.span.start, m.span.end)))
        var params: list[str] = []
        for s in self.statics { params.push(f"{s.name}: {_LIST_TYPES[s.code]}") }
        var tail = "\n"
        for c in self.consts_tail { tail += c + "\n" }
        tail += _TEXT_IMPORTS
        for name in self.used {
            if name not in _PRINT_NAMES { tail += _INTRINSIC_DECL[name] + "\n" }
        }
        let body_text = "{\n    __bm_console_init()" + main_text[1:]
        tail += f"fn __bm_main({', '.join(params)}) -> void {body_text}\n"
        return self.render(0, self.text.len(), outside) + tail
    }
}

fn _const_int(u: Unit, node: Node) -> int? {
    let kind = node.kind
    if kind == NodeKind.IntLit { return node.number("intLit") }
    if kind == NodeKind.Ident {
        let name = node.text("name")
        if name in u.consts { return _const_int(u, u.consts[name]) }
        return null
    }
    if kind == NodeKind.Unary and node.op() == OpKind.Neg {
        let v = _const_int(u, node.require("operand"))
        if v is null { return null }
        return -(v ?? 0)
    }
    if kind == NodeKind.Binary {
        let a = _const_int(u, node.require("left"))
        let b = _const_int(u, node.require("right"))
        if a is null or b is null { return null }
        let x = a ?? 0
        let y = b ?? 0
        let op = node.op()
        if op == OpKind.Add { return x + y }
        if op == OpKind.Sub { return x - y }
        if op == OpKind.Mul { return x * y }
        if op == OpKind.FloorDiv and y != 0 { return x // y }
        if op == OpKind.Shl and y >= 0 and y < 63 { return x << y }
        if op == OpKind.Shr and y >= 0 and y < 63 { return x >> y }
        if op == OpKind.Bor { return x | y }
        if op == OpKind.Band { return x & y }
    }
    return null
}

fn _const_text(u: Unit, node: Node, text: str) -> str {
    let v = _const_int(u, node)
    if v is not null { return f"{v ?? 0}" }
    var n = node
    var sign = ""
    if n.kind == NodeKind.Unary and n.op() == OpKind.Neg {
        sign = "-"
        n = n.require("operand")
    }
    if n.kind == NodeKind.FloatLit { return sign + text[n.span.start:n.span.end] }
    return ""
}

fn _uncast(node: Node) -> Node {
    var n = node
    while n.kind == NodeKind.Cast { n = n.require("operand") }
    return n
}

fn _is_ascii(text: str) -> bool {
    for ch in text {
        if ord(ch) > 127 { return false }
    }
    return true
}

fn _c_string(s: str) -> str {
    var out = "\""
    for ch in s {
        let c = ord(ch)
        if ch == "\\" {
            out += "\\\\"
        } elif ch == "\"" {
            out += "\\\""
        } elif ch == "\n" {
            out += "\\n"
        } elif c < 32 or c > 126 {
            out += f"\\{c // 64}{c // 8 % 8}{c % 8}"
        } else {
            out += ch
        }
    }
    return out + "\""
}

fn _has_decorator(decl: Node, name: str) -> bool {
    let ds: list[str]? = if decl.has("decorators") { decl.get("decorators") } else { null }
    for d in ds ?? [] {
        if d == name { return true }
    }
    return false
}

#: Every user unit reachable from `unit` through imports, `unit` first.
fn _units(unit: Unit) -> list[Unit] {
    var out: list[Unit] = [unit]
    var k = 0
    while k < out.len() {
        let u = out[k]
        var next: list[Unit] = []
        for name in u.imported.keys() {
            let (m, _n) = u.imported[name]
            let mu: Unit = m
            next.push(mu)
        }
        for alias in u.user_mods.keys() {
            let mu: Unit = u.user_mods[alias]
            next.push(mu)
        }
        for mu in next {
            var seen = false
            for o in out {
                if o is mu { seen = true }
            }
            if not seen and mu.lib == "" { out.push(mu) }
        }
        k += 1
    }
    return out
}

#: Mark the `@intrinsic` functions of every reachable unit non-inlinable; returns their names.
fn _mark_intrinsics(unit: Unit) -> set[str] {
    var names: set[str] = set()
    for u in _units(unit) {
        for name in u.fns.keys() {
            let info = u.fns[name]
            if not _has_decorator(info.decl, "intrinsic") { continue }
            if name not in _HW_C {
                throw ValueError(f"`{name}` is marked @intrinsic but has no bare-metal body")
            }
            info.recursive = true
            names.add(name)
        }
    }
    return names
}

fn _check_handlers(lw: _Lowering) -> void {
    for (k, name) in lw.handlers.enumerate() {
        let decl = lw.unit.fns[name].decl
        let rt = decl.type_field("returnType")
        if rt is not null and (rt ?? (throw ValueError("returnType"))).to_source() != "void" {
            lw.err(lw.handler_nodes[k], f"interrupt handler `{name}` must return void")
        }
        for record in decl.records("params") {
            let pname: str = record["name"]
            var found = false
            for st in lw.statics {
                if st.name == pname { found = true }
            }
            if not found {
                lw.err(
                    lw.handler_nodes[k],
                    f"interrupt handler `{name}`: parameter `{pname}` must name a list declared in main"
                )
            }
        }
    }
}

fn _list_args(lw: _Lowering, names: list[str]) -> str {
    var setup: list[str] = []
    for (j, pname) in names.enumerate() {
        for (k, st) in lw.statics.enumerate() {
            if st.name == pname {
                setup.push(
                    f"xs[{2 * j}] = (int64_t)(intptr_t)bm_list_{k}; xs[{2 * j + 1}] = {st.size};"
                )
            }
        }
    }
    return " ".join(setup)
}

fn _call(index: int, slow: int, indent: str) -> str {
    var t = f"{indent}int64_t status = tier_fn_{index}(xs, ds, out);\n"
    if slow >= 0 {
        t += f"{indent}if (status == {S_FALLBACK}) status = tier_fn_{slow}(xs, ds, out);\n"
    }
    return t + f"{indent}if (status != 0) bm_fail(status, out);\n"
}

#: The C text of the firmware for the Jaithon file at `path`: the tier's C for `main` and
#: everything it calls, the print, timer and hardware intrinsics, the interrupt handlers, and
#: `bm_main` that runs it over static lists. Throws a `ValueError` listing every use of a
#: feature the bare-metal subset excludes.
pub fn firmware_c(path: str) -> str {
    let text = read_text(path)
    if not _is_ascii(text) { throw ValueError(f"{path}: bare-metal sources must be ASCII") }
    let (unit, program) = front(path, text)
    let lw = _Lowering(path, text, unit)
    lw.run(program)
    _check_handlers(lw)
    if lw.errors.len() > 0 { throw ValueError("\n".join(lw.errors)) }
    let source = lw.source(program)
    let (unit2, _p) = front(path, source)
    for name in lw.used {
        if name in unit2.fns { unit2.fns[name].recursive = true }
    }
    for name in _PRINT_NAMES {
        if name in unit2.imported {
            let (tu, tn) = unit2.imported[name]
            let text_unit: Unit = tu
            text_unit.fns[tn].recursive = true
        }
    }
    let hw = _mark_intrinsics(unit2)
    var roots: list[str] = ["__bm_main"]
    for h in lw.handlers { roots.push(h) }
    roots.push("__bm_panic")
    let panic_k = roots.len() - 1
    let c = gather(unit2, roots, [], false)
    var bodies: dict[int, str] = {}
    for (k, name) in c.names.enumerate() {
        if name in _INTRINSIC_C and name in lw.used and name not in _PRINT_NAMES {
            bodies[k] = _INTRINSIC_C[name]
        }
        if name in hw { bodies[k] = _HW_C[name] }
    }
    var out: list[str] = ["#include \"rt.h\""]
    var quoted: list[str] = ["\"\""]
    for s in lw.strings { quoted.push(_c_string(s)) }
    if lw.strings.len() > 0 { quoted = quoted[1:] }
    out.push("static const char *const bm_strings[] = {" + ", ".join(quoted) + "};")
    out.push(f"extern void (*const bm_isr_table[{max(lw.handlers.len(), 1)}])(void);")
    out.push(C_PRELUDE + emit_unit_with(c.fns, "tier_fn_", bodies))
    out.push(
        f"static void bm_fail(int64_t status, const int64_t *out) {{\n    int64_t xs[3] = {{status, out[0], out[1]}}; double ds[1]; int64_t o[16];\n    memcpy(&ds[0], &out[8], 8);\n    tier_fn_{panic_k}(xs, ds, o);\n    bm_exit(1);\n}}"
    )
    var names: list[str] = []
    for (k, s) in lw.statics.enumerate() {
        names.push(s.name)
        let section = if s.size * 8 > 4096 { " __attribute__((section(\".bm_big\")))" } else { "" }
        if s.data.len() > 0 {
            let ds = if s.size * 8 > 4096 {
                " __attribute__((section(\".bm_bigdata\")))"
            } else {
                ""
            }
            out.push(
                f"static {_LIST_C[s.code]} bm_list_{k}[{s.size}]{ds} = {{" +
                    ", ".join(s.data) +
                    "};"
            )
        } else {
            out.push(f"static {_LIST_C[s.code]} bm_list_{k}[{s.size}]{section};")
        }
    }
    var isrs: list[str] = []
    for (j, h) in lw.handlers.enumerate() {
        let k = j + 1
        var params: list[str] = []
        for record in unit2.fns[h].decl.records("params") {
            let pname: str = record["name"]
            params.push(pname)
        }
        out.push(
            f"static void bm_isr_{j}(void) {{\n    int64_t xs[{2 * params.len() + 1}]; double ds[1] = {{0.0}}; int64_t out[16];\n    {_list_args(lw, params)}\n" +
                _call(k, c.slow[k], "    ") +
                "}"
        )
        isrs.push(f"bm_isr_{j}")
    }
    if isrs.len() == 0 { isrs.push("0") }
    out.push("void (*const bm_isr_table[])(void) = {" + ", ".join(isrs) + "};")
    out.push(
        f"int bm_main(void) {{\n    int64_t xs[{2 * lw.statics.len() + 1}]; double ds[1] = {{0.0}}; int64_t out[16];\n    {_list_args(lw, names)}"
    )
    out.push(_call(0, c.slow[0], "    ") + "    return 0;\n}")
    return "\n".join(out) + "\n"
}

#: The rewritten Jaithon source `firmware_c` compiles for the file at `path` (for debugging the lowering).
pub fn firmware_source(path: str) -> str {
    let text = read_text(path)
    let (unit, program) = front(path, text)
    let lw = _Lowering(path, text, unit)
    lw.run(program)
    if lw.errors.len() > 0 { throw ValueError("\n".join(lw.errors)) }
    return lw.source(program)
}

#: The source files the firmware for `path` is built from: the file itself and every compiled user module it reaches.
pub fn firmware_deps(path: str) -> list[str] {
    let (unit, _p) = front(path, read_text(path))
    var out: list[str] = [path]
    for d in unit.deps { out.push(d) }
    return out
}
