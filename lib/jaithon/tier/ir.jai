#: Typed SSA for the typed tier: values, basic blocks with block parameters, and a printer.

#: No value.
pub const T_VOID: int = 0
#: A 64-bit signed integer.
pub const T_I64: int = 1
#: A binary64 float.
pub const T_F64: int = 2
#: A comparison result.
pub const T_BOOL: int = 3
#: The element pointer of a `list[float]` view.
pub const T_PTR: int = 4
#: Two f64 lanes in one NEON register.
pub const T_V2: int = 5

pub const O_ARG: int = 1
pub const O_PARAM: int = 2
pub const O_CONST_I: int = 3
pub const O_CONST_F: int = 4
pub const O_IADD: int = 10
pub const O_ISUB: int = 11
pub const O_IMUL: int = 12
pub const O_IAND: int = 13
pub const O_IOR: int = 14
pub const O_IXOR: int = 15
pub const O_ISHL: int = 16
pub const O_ISHR: int = 17
pub const O_INEG: int = 18
pub const O_FADD: int = 20
pub const O_FSUB: int = 21
pub const O_FMUL: int = 22
pub const O_FDIV: int = 23
pub const O_FNEG: int = 24
pub const O_I2F: int = 25
pub const O_ICMP: int = 30
pub const O_FCMP: int = 31
pub const O_LOAD: int = 40
pub const O_STORE: int = 41
pub const O_GUARD: int = 42
pub const O_VLOAD: int = 50
pub const O_VSTORE: int = 51
pub const O_VFADD: int = 52
pub const O_VFMUL_S: int = 53
pub const O_VZERO: int = 54
pub const O_VDUP: int = 55
pub const O_VLANE: int = 56
pub const O_VPACK: int = 57
pub const O_VFSUB: int = 58
pub const O_VFMUL: int = 59
pub const O_LDF: int = 60
pub const O_STF: int = 61
pub const O_ADDR: int = 62
pub const O_VLDF: int = 63
pub const O_VSTF: int = 64

#: Comparison conditions, numbered as the arm64 condition codes they lower to.
pub const C_EQ: int = 0
pub const C_NE: int = 1
pub const C_GE: int = 10
pub const C_LT: int = 11
pub const C_GT: int = 12
pub const C_LE: int = 13

pub const K_JMP: int = 1
pub const K_BR: int = 2
pub const K_RET: int = 3

let _OP_NAMES: dict[int, str] = {
    O_ARG: "arg",
    O_PARAM: "param",
    O_CONST_I: "consti",
    O_CONST_F: "constf",
    O_IADD: "iadd",
    O_ISUB: "isub",
    O_IMUL: "imul",
    O_IAND: "iand",
    O_IOR: "ior",
    O_IXOR: "ixor",
    O_ISHL: "ishl",
    O_ISHR: "ishr",
    O_INEG: "ineg",
    O_FADD: "fadd",
    O_FSUB: "fsub",
    O_FMUL: "fmul",
    O_FDIV: "fdiv",
    O_FNEG: "fneg",
    O_I2F: "i2f",
    O_ICMP: "icmp",
    O_FCMP: "fcmp",
    O_LOAD: "load",
    O_STORE: "store",
    O_GUARD: "guard",
    O_VLOAD: "vload",
    O_VSTORE: "vstore",
    O_VFADD: "vfadd",
    O_VFMUL_S: "vfmul_s",
    O_VZERO: "vzero",
    O_VDUP: "vdup",
    O_VLANE: "vlane",
    O_VPACK: "vpack",
    O_VFSUB: "vfsub",
    O_VFMUL: "vfmul",
    O_LDF: "ldf",
    O_STF: "stf",
    O_ADDR: "addr",
    O_VLDF: "vldf",
    O_VSTF: "vstf",
}

let _TY_NAMES: list[str] = ["void", "i64", "f64", "bool", "ptr", "v2f64"]

#: One SSA value: an instruction or a block parameter.
pub class Val {
    pub var id: int
    pub var op: int
    pub var ty: int
    pub var args: list[int]
    pub var imm: int
    pub var fimm: float
    pub var block: int

    pub fn init(
        self,
        id: int,
        op: int,
        ty: int,
        args: list[int],
        imm: int,
        fimm: float,
        block: int
    ) {
        self.id = id
        self.op = op
        self.ty = ty
        self.args = args
        self.imm = imm
        self.fimm = fimm
        self.block = block
    }
}

#: A basic block: parameters, a straight run of instructions, one terminator.
pub class Block {
    pub var id: int
    pub var params: list[int]
    pub var insts: list[int]
    pub var kind: int
    pub var cond: int
    pub var succ: list[int]
    pub var succ_args: list[list[int]]
    pub var ret: int

    pub fn init(self, id: int) {
        self.id = id
        self.params = []
        self.insts = []
        self.kind = 0
        self.cond = -1
        self.succ = []
        self.succ_args = []
        self.ret = -1
    }
}

#: One function in typed SSA form.
pub class Func {
    pub var name: str
    pub var vals: list[Val]
    pub var blocks: list[Block]
    #: Parameter kinds for the entry trampoline: `L` list[float], `I` int, `F` float.
    pub var sig: str
    pub var ret_ty: int

    pub fn init(self, name: str) {
        self.name = name
        self.vals = []
        self.blocks = []
        self.sig = ""
        self.ret_ty = T_VOID
    }

    #: Append a new empty block and return its id.
    pub fn new_block(self) -> int {
        let b = Block(self.blocks.len())
        self.blocks.push(b)
        return b.id
    }

    #: Create a value without placing it in a block's instruction list.
    pub fn make(self, op: int, ty: int, args: list[int], imm: int, fimm: float, block: int) -> int {
        let v = Val(self.vals.len(), op, ty, args, imm, fimm, block)
        self.vals.push(v)
        return v.id
    }

    #: True when `id` is an integer constant.
    pub fn is_ci(self, id: int) -> bool { return self.vals[id].op == O_CONST_I }

    #: Every value id each block's instructions, parameters and terminator use.
    pub fn use_counts(self) -> list[int] {
        var counts: list[int] = [0] * self.vals.len()
        for b in self.blocks {
            for i in b.insts {
                for a in self.vals[i].args { counts[a] += 1 }
            }
            if b.cond >= 0 { counts[b.cond] += 1 }
            if b.ret >= 0 { counts[b.ret] += 1 }
            for args in b.succ_args {
                for a in args { counts[a] += 1 }
            }
        }
        return counts
    }

    #: A readable listing, one instruction per line.
    pub fn dump(self) -> str {
        var lines: list[str] = [f"fn {self.name} sig={self.sig} ret={_TY_NAMES[self.ret_ty]}"]
        for b in self.blocks {
            var ps: list[str] = []
            for p in b.params { ps.push(f"v{p}:{_TY_NAMES[self.vals[p].ty]}") }
            lines.push(f"b{b.id}({', '.join(ps)}):")
            for i in b.insts { lines.push("    " + self.show(i)) }
            lines.push("    " + self._show_term(b))
        }
        return "\n".join(lines)
    }

    #: One instruction as text.
    pub fn show(self, id: int) -> str {
        let v = self.vals[id]
        var parts: list[str] = []
        for a in v.args { parts.push(f"v{a}") }
        var extra = ""
        if v.op == O_CONST_I or
            v.op == O_ARG or
            v.op == O_ICMP or
            v.op == O_FCMP or
            v.op == O_VLANE or
            v.op == O_LDF or
            v.op == O_STF or
            v.op == O_VLDF or
            v.op == O_VSTF {
            extra = f" #{v.imm}"
        } elif v.op == O_CONST_F {
            extra = f" #{v.fimm}"
        }
        let name = _OP_NAMES.get(v.op, f"op{v.op}")
        return f"v{id}:{_TY_NAMES[v.ty]} = {name} {', '.join(parts)}{extra}"
    }

    fn _show_term(self, b: Block) -> str {
        if b.kind == K_RET {
            return if b.ret >= 0 { f"ret v{b.ret}" } else { "ret" }
        }
        var parts: list[str] = []
        for (k, s) in b.succ.enumerate() {
            var args: list[str] = []
            for a in b.succ_args[k] { args.push(f"v{a}") }
            parts.push(f"b{s}({', '.join(args)})")
        }
        if b.kind == K_BR { return f"br v{b.cond}, {', '.join(parts)}" }
        return f"jmp {', '.join(parts)}"
    }
}
