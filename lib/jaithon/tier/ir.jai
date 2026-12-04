#: Typed SSA for the typed tier: values, basic blocks with block parameters, CFG analyses
#: (predecessors, reverse postorder, dominators, natural loops) and a printer.
pub const T_VOID: int = 0
pub const T_I64: int = 1
pub const T_F64: int = 2
pub const T_BOOL: int = 3
pub const T_PTR: int = 4
pub const T_V2: int = 5
#: A float32 value in the low lane of a v register; arithmetic on it is single precision.
pub const T_F32: int = 6
#: Four float32 lanes in one q register.
pub const T_V4: int = 7

#: True for the scalar float types.
pub fn is_float_ty(ty: int) -> bool { return ty == T_F64 or ty == T_F32 }

#: True for the vector types.
pub fn is_vec_ty(ty: int) -> bool { return ty == T_V2 or ty == T_V4 }

#: List storage kinds, numbered as the runtime's `ListStore`.
pub const E_I64: int = 1
pub const E_F64: int = 2
pub const E_U8: int = 3
pub const E_F32: int = 4
pub const E_I32: int = 5
#: A zero-extending load from 32-bit integer storage.
pub const E_U32: int = 6
#: A `bytes` object's data: read-only bytes, each loaded as an int in [0, 255].
pub const E_B8: int = 7

#: Bytes per element of storage kind `elem`.
pub fn elem_width(elem: int) -> int {
    if elem == E_U8 or elem == E_B8 { return 1 }
    if elem == E_F32 or elem == E_I32 or elem == E_U32 { return 4 }
    return 8
}

pub const O_NOP: int = 0
pub const O_ARG: int = 1
pub const O_PARAM: int = 2
pub const O_CI: int = 3
pub const O_CF: int = 4
pub const O_IADD: int = 10
pub const O_ISUB: int = 11
pub const O_IMUL: int = 12
pub const O_IAND: int = 13
pub const O_IOR: int = 14
pub const O_IXOR: int = 15
pub const O_ISHL: int = 16
pub const O_ISHR: int = 17
pub const O_INEG: int = 18
pub const O_IDIVF: int = 19
pub const O_IMODF: int = 20
pub const O_ISHRU: int = 21
pub const O_IMIN: int = 22
pub const O_IMAX: int = 23
pub const O_FADD: int = 30
pub const O_FSUB: int = 31
pub const O_FMUL: int = 32
pub const O_FDIV: int = 33
pub const O_FNEG: int = 34
pub const O_FABS: int = 35
pub const O_FSQRT: int = 36
pub const O_FMIN: int = 37
pub const O_FMAX: int = 38
pub const O_FFLOOR: int = 39
pub const O_FCEIL: int = 40
pub const O_FTRUNC: int = 41
pub const O_I2F: int = 42
pub const O_ICMP: int = 50
pub const O_FCMP: int = 51
pub const O_NOT: int = 52
pub const O_SEL: int = 53
pub const O_LOAD: int = 60
pub const O_STORE: int = 61
pub const O_CALL: int = 62
pub const O_ADDO: int = 70
pub const O_SUBO: int = 71
pub const O_MULO: int = 72
pub const O_NEGO: int = 73
pub const O_DIVO: int = 74
pub const O_MODO: int = 75
pub const O_INDEX: int = 76
pub const O_FDIVC: int = 77
pub const O_SQRTC: int = 78
pub const O_F2I: int = 79
pub const O_ITDIVC: int = 80
pub const O_SHLC: int = 81
pub const O_SHRC: int = 82
pub const O_ABSO: int = 83
pub const O_UCHK: int = 84
pub const O_VLOAD: int = 90
pub const O_VSTORE: int = 91
pub const O_VADD: int = 92
pub const O_VSUB: int = 93
pub const O_VMUL: int = 94
pub const O_VDIV: int = 95
pub const O_VSPLAT: int = 96
pub const O_VPACK: int = 97
pub const O_VLANE: int = 98
pub const O_VMULL: int = 99
pub const O_VNEG: int = 100
pub const O_VSQRT: int = 101
pub const O_ADDR: int = 110
pub const O_LDX: int = 111
pub const O_STX: int = 112
pub const O_VLDX: int = 113
pub const O_VSTX: int = 114
pub const O_COPY: int = 115
pub const O_FRND: int = 116
pub const O_EXT: int = 117
pub const O_F2IS: int = 118
#: Atomic read-modify-write on a list element (GPU kernels only): imm 0 add, 1 min, 2 max, 3 cas.
pub const O_ATOM: int = 119
#: SME matrix multiply over list storage (`sme.jai`); x0-style status 0 done, 1 declined.
#: Args: A, A offset, A row and k strides, B, B offset, B k and column strides, C, C offset,
#: C row stride, M, N, K. imm: bit 0 f32, bits 1-3 the store mode.
pub const O_GEMM: int = 120
#: Fused multiply-add of args (a, b, c): imm 0 is a*b + c, 1 is c - a*b, 2 is a*b - c.
pub const O_FMA: int = 121
#: Ops 150 to 169 widen the CPU tier: C helper calls, bit ops, stack lists.
#: A call to C helper `imm` (see `H_*`): pure, no status, clobbers caller-saved registers.
pub const O_CCALL: int = 150
#: Bit ops on the low `imm` bits (64 or 32): population count, leading and trailing zeros.
pub const O_POPCNT: int = 151
pub const O_CLZ: int = 152
pub const O_CTZ: int = 153
#: Rotate right by `args[1]` modulo `imm` bits (64 or 32).
pub const O_ROR: int = 154
#: The address of a zeroed stack array of `imm` 8-byte slots, live for the whole call.
pub const O_SALLOC: int = 155

#: Ops 171 to 179 are native float32: `O_FEXT` widens a `T_F32` value to `T_F64` (exact).
pub const O_FEXT: int = 171

#: Ops 181 to 189 reach heap objects (instances, dicts, boxed list storage). Same operands as
#: `O_LOAD`/`O_STORE`, but no pass moves, forwards or vectorizes them: object bases may be null
#: until checked and may alias each other. Backends lower them as plain loads and stores.
pub const O_OLOAD: int = 181
pub const O_OSTORE: int = 182

pub const O_LIMIT: int = 190

#: C helpers `O_CCALL` reaches through the blob's relocated literal slots.
pub const H_SIN: int = 1
pub const H_COS: int = 2
pub const H_TAN: int = 3
pub const H_ASIN: int = 4
pub const H_ACOS: int = 5
pub const H_ATAN: int = 6
pub const H_ATAN2: int = 7
pub const H_EXP: int = 8
pub const H_LOG: int = 9

#: Conditions, numbered as the arm64 condition codes signed integer compares lower to.
pub const C_EQ: int = 0
pub const C_NE: int = 1
#: Float only: true when either operand is NaN.
pub const C_UO: int = 6
#: Float only: less than, at most, greater than; each also true when an operand is NaN.
pub const C_ULT: int = 7
pub const C_ULE: int = 8
pub const C_UGT: int = 9
pub const C_GE: int = 10
pub const C_LT: int = 11
pub const C_GT: int = 12
pub const C_LE: int = 13

pub const K_NONE: int = 0
pub const K_JMP: int = 1
pub const K_BR: int = 2
pub const K_RET: int = 3

#: Status codes a compiled function returns in x0; nonzero ones carry operands in x1, x2, d0.
pub const S_OK: int = 0
pub const S_FALLBACK: int = 1
pub const S_INDEX: int = 2
pub const S_OVERFLOW: int = 3
pub const S_IDIV0: int = 4
pub const S_FDIV0: int = 5
pub const S_SQRT: int = 6
pub const S_F2I: int = 7
pub const S_DIV0: int = 8
pub const S_SHIFT: int = 9
pub const S_NANCMP: int = 10
#: A class or value check failed before any side effect: the stub reruns the call interpreted.
pub const S_DEOPT: int = 11
#: A `std.math` domain error: x1 the helper, d0 the argument; the stub re-raises it.
pub const S_MATH: int = 40

#: Operator symbols for `S_OVERFLOW`, carried in x1.
pub const OV_ADD: int = 0
pub const OV_SUB: int = 1
pub const OV_MUL: int = 2
pub const OV_FLOORDIV: int = 3
pub const OV_NEG: int = 4
pub const OV_POW: int = 5
pub const OV_ABS: int = 6

let _F_PURE: int = 1
let _F_TRAP: int = 2
let _F_EFFECT: int = 4
let _F_READ: int = 8

fn _flags() -> list[int] {
    var f: list[int] = [_F_PURE] * O_LIMIT
    for op in [O_NOP, O_ARG, O_PARAM, O_LOAD, O_VLOAD, O_LDX, O_VLDX] { f[op] = 0 }
    for op in [O_LOAD, O_VLOAD, O_LDX, O_VLDX] { f[op] = _F_READ }
    for op in [O_STORE, O_VSTORE, O_STX, O_VSTX] { f[op] = _F_EFFECT }
    f[O_OLOAD] = _F_READ
    f[O_OSTORE] = _F_EFFECT
    f[O_CALL] = _F_EFFECT | _F_TRAP | _F_READ
    f[O_ATOM] = _F_EFFECT | _F_READ
    f[O_GEMM] = _F_EFFECT | _F_READ
    for op in [
        O_ADDO,
        O_SUBO,
        O_MULO,
        O_NEGO,
        O_DIVO,
        O_MODO,
        O_INDEX,
        O_FDIVC,
        O_SQRTC,
        O_F2I,
        O_ITDIVC,
        O_SHLC,
        O_SHRC,
        O_ABSO,
        O_UCHK,
    ] {
        f[op] = _F_TRAP
    }
    f[O_SALLOC] = _F_EFFECT
    return f
}

let _FLAGS: list[int] = _flags()

#: True when the op has no side effect and may be moved, merged or removed.
pub fn is_pure(op: int) -> bool { return _FLAGS[op] & _F_PURE != 0 }

#: True when the op can leave the function with an error status.
pub fn is_trap(op: int) -> bool { return _FLAGS[op] & _F_TRAP != 0 }

#: True when the op writes memory or calls.
pub fn is_effect(op: int) -> bool { return _FLAGS[op] & _F_EFFECT != 0 }

#: True when the op reads list memory.
pub fn reads_mem(op: int) -> bool { return _FLAGS[op] & _F_READ != 0 }

#: True when the op must stay where it is: traps, stores, calls, arguments.
pub fn is_pinned(op: int) -> bool {
    return _FLAGS[op] & (_F_TRAP | _F_EFFECT) != 0 or op == O_ARG or op == O_PARAM
}

let _NAMES: dict[int, str] = {
    O_NOP: "nop",
    O_ARG: "arg",
    O_PARAM: "param",
    O_CI: "ci",
    O_CF: "cf",
    O_IADD: "iadd",
    O_ISUB: "isub",
    O_IMUL: "imul",
    O_IAND: "iand",
    O_IOR: "ior",
    O_IXOR: "ixor",
    O_ISHL: "ishl",
    O_ISHR: "ishr",
    O_INEG: "ineg",
    O_IDIVF: "idivf",
    O_IMODF: "imodf",
    O_ISHRU: "ishru",
    O_IMIN: "imin",
    O_IMAX: "imax",
    O_FADD: "fadd",
    O_FSUB: "fsub",
    O_FMUL: "fmul",
    O_FDIV: "fdiv",
    O_FNEG: "fneg",
    O_FABS: "fabs",
    O_FSQRT: "fsqrt",
    O_FMIN: "fmin",
    O_FMAX: "fmax",
    O_FFLOOR: "ffloor",
    O_FCEIL: "fceil",
    O_FTRUNC: "ftrunc",
    O_I2F: "i2f",
    O_ICMP: "icmp",
    O_FCMP: "fcmp",
    O_NOT: "not",
    O_SEL: "sel",
    O_LOAD: "load",
    O_STORE: "store",
    O_CALL: "call",
    O_ADDO: "addo",
    O_SUBO: "subo",
    O_MULO: "mulo",
    O_NEGO: "nego",
    O_DIVO: "divo",
    O_MODO: "modo",
    O_INDEX: "index",
    O_FDIVC: "fdivc",
    O_SQRTC: "sqrtc",
    O_F2I: "f2i",
    O_ITDIVC: "itdivc",
    O_SHLC: "shlc",
    O_SHRC: "shrc",
    O_ABSO: "abso",
    O_UCHK: "uchk",
    O_VLOAD: "vload",
    O_VSTORE: "vstore",
    O_VADD: "vadd",
    O_VSUB: "vsub",
    O_VMUL: "vmul",
    O_VDIV: "vdiv",
    O_VSPLAT: "vsplat",
    O_VPACK: "vpack",
    O_VLANE: "vlane",
    O_VMULL: "vmull",
    O_VNEG: "vneg",
    O_VSQRT: "vsqrt",
    O_ADDR: "addr",
    O_LDX: "ldx",
    O_STX: "stx",
    O_VLDX: "vldx",
    O_VSTX: "vstx",
    O_COPY: "copy",
    O_FRND: "frnd",
    O_EXT: "ext",
    O_F2IS: "f2is",
    O_ATOM: "atom",
    O_CCALL: "ccall",
    O_POPCNT: "popcnt",
    O_CLZ: "clz",
    O_CTZ: "ctz",
    O_ROR: "ror",
    O_SALLOC: "salloc",
    O_GEMM: "gemm",
    O_FMA: "fma",
    O_FEXT: "fext",
    O_OLOAD: "oload",
    O_OSTORE: "ostore",
}

let _TY_NAMES: list[str] = ["void", "i64", "f64", "bool", "ptr", "v2", "f32", "v4"]

#: One SSA value: an instruction or a block parameter.
pub class Val {
    pub var id: int
    pub var op: int
    pub var ty: int
    pub var args: list[int]
    pub var imm: int
    pub var fimm: float
    pub var block: int
    #: For a trap: `(pointer, index, value, storage)` stores to flush before leaving.
    pub var flush: list[int]
    #: For a load or store: the storage kind, kept after addressing reuses `imm`.
    pub var elem: int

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
        self.flush = []
        self.elem = 0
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
    pub var rets: list[int]
    pub var preds: list[int]
    pub var dead: bool
    #: Expected branch direction: 0 none, 1 first successor hot, 2 second hot.
    pub var hint: int

    pub fn init(self, id: int) {
        self.id = id
        self.params = []
        self.insts = []
        self.kind = K_NONE
        self.cond = -1
        self.succ = []
        self.succ_args = []
        self.rets = []
        self.preds = []
        self.dead = false
        self.hint = 0
    }
}

#: A natural loop: header, member blocks, latches and exits, outermost first in `Func.loops`.
pub class Loop {
    pub var header: int
    pub var blocks: set[int]
    pub var latches: list[int]
    pub var parent: int
    pub var depth: int

    pub fn init(self, header: int) {
        self.header = header
        self.blocks = set()
        self.latches = []
        self.parent = -1
        self.depth = 1
    }
}

#: One function in typed SSA form.
pub class Func {
    pub var name: str
    pub var vals: list[Val]
    pub var blocks: list[Block]
    #: One character per source parameter: `I` int, `F` float, `B` bool, `f`/`i`/`b` lists.
    pub var sig: str
    #: Result types, in order; empty for `void`.
    pub var rets: list[int]
    pub var ci_cache: dict[int, int]
    pub var cb_cache: dict[int, int]
    pub var cf_cache: dict[int, int]
    pub var rpo: list[int]
    pub var idom: list[int]
    pub var loops: list[Loop]
    pub var loop_of: list[int]
    #: Set when the function calls another compiled function directly.
    pub var calls: bool
    #: Lists the function stores to, by parameter position.
    pub var written: set[int]
    #: Compares whose only use is the branch or check right after them: flags, no register.
    pub var fused: set[int]
    #: Set when the function may not fall back (other compiled code calls it directly).
    pub var strict: bool
    #: List pointer pairs `(p, q)` that passes assumed do not overlap; guarded at entry.
    pub var distinct: list[tuple[int, int]]
    #: Loop parameters that hold a promoted list element, as `(pointer, constant index)`.
    pub var elem_params: dict[int, tuple[int, int]]
    #: Values the builder typed float32 (held as `T_F64` until `native_f32` retypes them).
    pub var f32s: set[int]
    pub var cf32_cache: dict[int, int]
    #: Kernel code: float32 must flush denormals the way the conversions do, so it stays in doubles.
    pub var kernel: bool
    #: Arguments that point at heap objects (instances, dicts, object list storage): they may alias.
    pub var objs: set[int]

    pub fn init(self, name: str) {
        self.name = name
        self.vals = []
        self.blocks = []
        self.sig = ""
        self.rets = []
        self.ci_cache = {}
        self.cb_cache = {}
        self.cf_cache = {}
        self.rpo = []
        self.idom = []
        self.loops = []
        self.loop_of = []
        self.calls = false
        self.written = set()
        self.fused = set()
        self.strict = true
        self.distinct = []
        self.elem_params = {}
        self.f32s = set()
        self.cf32_cache = {}
        self.kernel = false
        self.objs = set()
    }

    #: Append a new empty block and return its id.
    pub fn new_block(self) -> int {
        let b = Block(self.blocks.len())
        self.blocks.push(b)
        return b.id
    }

    #: Create a value without placing it.
    pub fn make(
        self,
        op: int,
        ty: int,
        args: list[int],
        imm: int = 0,
        fimm: float = 0.0,
        block: int = -1
    ) -> int {
        let v = Val(self.vals.len(), op, ty, args, imm, fimm, block)
        self.vals.push(v)
        return v.id
    }

    #: Create a value and append it to block `b`.
    pub fn emit(
        self,
        b: int,
        op: int,
        ty: int,
        args: list[int],
        imm: int = 0,
        fimm: float = 0.0
    ) -> int {
        let id = self.make(op, ty, args, imm, fimm, b)
        self.blocks[b].insts.push(id)
        return id
    }

    #: A new block parameter of type `ty` on block `b`.
    pub fn add_param(self, b: int, ty: int) -> int {
        let id = self.make(O_PARAM, ty, [], 0, 0.0, b)
        self.blocks[b].params.push(id)
        return id
    }

    #: The shared integer constant `value`. Constants live in no block; backends use them in place.
    pub fn ci(self, value: int, ty: int = T_I64) -> int {
        let cache = if ty == T_BOOL { self.cb_cache } else { self.ci_cache }
        let hit = cache.get(value, -1)
        if hit >= 0 { return hit }
        let id = self.make(O_CI, ty, [], value, 0.0, 0)
        cache[value] = id
        return id
    }

    #: The shared float constant with the bits of `value`.
    pub fn cf(self, value: float, bits: int) -> int {
        let hit = self.cf_cache.get(bits, -1)
        if hit >= 0 { return hit }
        let id = self.make(O_CF, T_F64, [], bits, value, 0)
        self.cf_cache[bits] = id
        return id
    }

    #: The shared float32 constant `value`, which must be exact in float32; `imm` keeps its double bits.
    pub fn cf32(self, value: float, bits: int) -> int {
        let hit = self.cf32_cache.get(bits, -1)
        if hit >= 0 { return hit }
        let id = self.make(O_CF, T_F32, [], bits, value, 0)
        self.cf32_cache[bits] = id
        return id
    }

    #: True when `id` is an integer or bool constant.
    pub fn is_ci(self, id: int) -> bool { return self.vals[id].op == O_CI }

    #: Recompute `preds` from the successor lists of live blocks.
    pub fn compute_preds(self) -> void {
        for b in self.blocks { b.preds = [] }
        for b in self.blocks {
            if b.dead { continue }
            for s in b.succ { self.blocks[s].preds.push(b.id) }
        }
    }

    #: Reverse postorder of the blocks reachable from the entry; marks the rest dead.
    pub fn compute_rpo(self) -> void {
        let n = self.blocks.len()
        var seen: list[bool] = [false] * n
        var post: list[int] = []
        var stack: list[int] = [0]
        var next: list[int] = [0] * n
        seen[0] = true
        while stack.len() > 0 {
            let b = stack[stack.len() - 1]
            let blk = self.blocks[b]
            if next[b] < blk.succ.len() {
                let s = blk.succ[next[b]]
                next[b] += 1
                if not seen[s] {
                    seen[s] = true
                    stack.push(s)
                }
            } else {
                stack.pop()
                post.push(b)
            }
        }
        post.reverse()
        self.rpo = post
        for b in self.blocks {
            if not seen[b.id] { b.dead = true }
        }
        self.compute_preds()
    }

    #: Immediate dominators (Cooper, Harvey and Kennedy), after `compute_rpo`.
    pub fn compute_dom(self) -> void {
        let n = self.blocks.len()
        var order: list[int] = [-1] * n
        for (k, b) in self.rpo.enumerate() { order[b] = k }
        var idom: list[int] = [-1] * n
        idom[0] = 0
        var changed = true
        while changed {
            changed = false
            for b in self.rpo {
                if b == 0 { continue }
                var nd = -1
                for p in self.blocks[b].preds {
                    if idom[p] < 0 { continue }
                    if nd < 0 {
                        nd = p
                    } else {
                        var x = p
                        var y = nd
                        while x != y {
                            while order[x] > order[y] { x = idom[x] }
                            while order[y] > order[x] { y = idom[y] }
                        }
                        nd = x
                    }
                }
                if nd != idom[b] {
                    idom[b] = nd
                    changed = true
                }
            }
        }
        self.idom = idom
    }

    #: True when block `a` dominates block `b`.
    pub fn dominates(self, a: int, b: int) -> bool {
        var x = b
        while true {
            if x == a { return true }
            if x == 0 { return false }
            let up = self.idom[x]
            if up < 0 or up == x { return false }
            x = up
        }
        return false
    }

    #: Natural loops from back edges, with nesting; needs `compute_dom`.
    pub fn compute_loops(self) -> void {
        var by_header: dict[int, int] = {}
        var loops: list[Loop] = []
        for b in self.rpo {
            for s in self.blocks[b].succ {
                if not self.dominates(s, b) { continue }
                var li = by_header.get(s, -1)
                if li < 0 {
                    li = loops.len()
                    by_header[s] = li
                    let lp = Loop(s)
                    lp.blocks.add(s)
                    loops.push(lp)
                }
                let lp = loops[li]
                lp.latches.push(b)
                var work: list[int] = [b]
                while work.len() > 0 {
                    let x = work.pop()
                    if x in lp.blocks { continue }
                    lp.blocks.add(x)
                    for p in self.blocks[x].preds { work.push(p) }
                }
            }
        }
        loops.sort(|lp| -lp.blocks.len())
        var loop_of: list[int] = [-1] * self.blocks.len()
        for (k, lp) in loops.enumerate() {
            for b in lp.blocks {
                let inner = loop_of[b]
                loop_of[b] = k
                if b == lp.header and inner >= 0 and inner != k { lp.parent = inner }
            }
        }
        for (k, lp) in loops.enumerate() {
            var parent = -1
            for (j, other) in loops.enumerate() {
                if j == k or other.blocks.len() <= lp.blocks.len() { continue }
                if lp.header in other.blocks {
                    if parent < 0 or loops[parent].blocks.len() > other.blocks.len() { parent = j }
                }
            }
            lp.parent = parent
        }
        for lp in loops {
            var d = 1
            var p = lp.parent
            while p >= 0 {
                d += 1
                p = loops[p].parent
            }
            lp.depth = d
        }
        self.loops = loops
        self.loop_of = loop_of
    }

    #: Run the CFG analyses every pass relies on.
    pub fn analyze(self) -> void {
        self.compute_rpo()
        self.compute_dom()
        self.compute_loops()
    }

    #: Exits of loop `lp`: `(from, to)` edges leaving it.
    pub fn exits(self, lp: Loop) -> list[tuple[int, int]] {
        var out: list[tuple[int, int]] = []
        for b in lp.blocks {
            for s in self.blocks[b].succ {
                if s not in lp.blocks { out.push((b, s)) }
            }
        }
        return out
    }

    #: Rewrite every use through `fwd` (a value id to its replacement, -1 for none).
    pub fn apply_fwd(self, fwd: list[int]) -> void {
        fn res(x: int) -> int {
            var y = x
            while y >= 0 and y < fwd.len() and fwd[y] >= 0 and fwd[y] != y { y = fwd[y] }
            return y
        }
        for b in self.blocks {
            if b.dead { continue }
            for i in b.insts {
                let v = self.vals[i]
                for (k, a) in v.args.enumerate() { v.args[k] = res(a) }
                for (k, a) in v.flush.enumerate() {
                    if k % 4 != 3 { v.flush[k] = res(a) }
                }
            }
            if b.cond >= 0 { b.cond = res(b.cond) }
            for (k, r) in b.rets.enumerate() { b.rets[k] = res(r) }
            for args in b.succ_args {
                for (k, a) in args.enumerate() { args[k] = res(a) }
            }
        }
    }

    #: Use counts over live blocks.
    pub fn use_counts(self) -> list[int] {
        var counts: list[int] = [0] * self.vals.len()
        for b in self.blocks {
            if b.dead { continue }
            for i in b.insts {
                let v = self.vals[i]
                for a in v.args { counts[a] += 1 }
                for (k, a) in v.flush.enumerate() {
                    if k % 4 != 3 { counts[a] += 1 }
                }
            }
            if b.cond >= 0 { counts[b.cond] += 1 }
            for r in b.rets { counts[r] += 1 }
            for args in b.succ_args {
                for a in args { counts[a] += 1 }
            }
        }
        return counts
    }

    #: Number of live instructions, a size measure for heuristics.
    pub fn size(self) -> int {
        var n = 0
        for b in self.blocks {
            if not b.dead { n += b.insts.len() }
        }
        return n
    }

    #: A readable listing, one instruction per line.
    pub fn dump(self) -> str {
        var lines: list[str] = [f"fn {self.name} sig={self.sig}"]
        for b in self.blocks {
            if b.dead { continue }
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
        if v.op == O_CF {
            extra = f" #{v.fimm}"
        } elif v.imm != 0 or v.op == O_CI or v.op == O_ARG {
            extra = f" #{v.imm}"
        }
        if v.flush.len() > 0 { extra += f" flush{v.flush}" }
        let name = _NAMES.get(v.op, f"op{v.op}")
        return f"v{id}:{_TY_NAMES[v.ty]} = {name} {', '.join(parts)}{extra}"
    }

    fn _show_term(self, b: Block) -> str {
        if b.kind == K_RET {
            var rs: list[str] = []
            for r in b.rets { rs.push(f"v{r}") }
            return f"ret {', '.join(rs)}"
        }
        var parts: list[str] = []
        for (k, s) in b.succ.enumerate() {
            var args: list[str] = []
            for a in b.succ_args[k] { args.push(f"v{a}") }
            parts.push(f"b{s}({', '.join(args)})")
        }
        if b.kind == K_BR { return f"br v{b.cond}, {', '.join(parts)}" }
        if b.kind == K_JMP { return f"jmp {', '.join(parts)}" }
        return "<open>"
    }
}

#: The condition with its operands swapped: `a < b` is `b > a`.
pub fn swap_cond(c: int) -> int {
    if c == C_LT { return C_GT }
    if c == C_GT { return C_LT }
    if c == C_LE { return C_GE }
    if c == C_GE { return C_LE }
    return c
}

#: The negated condition: not `a < b` is `a >= b` (for integers).
pub fn negate_cond(c: int) -> int { return c ^ 1 }

#: True when list pointers `p` and `q` may share storage. In a function that can fall back,
#: two different list parameters are assumed apart and the pair is recorded for an entry guard.
pub fn may_alias(f: Func, p: int, q: int) -> bool {
    if p == q { return true }
    if f.vals[p].op == O_SALLOC or f.vals[q].op == O_SALLOC { return false }
    if f.strict or p in f.objs or q in f.objs { return true }
    if f.vals[p].op != O_ARG or f.vals[q].op != O_ARG { return true }
    let a = if p < q { p } else { q }
    let b = if p < q { q } else { p }
    if (a, b) not in f.distinct { f.distinct.push((a, b)) }
    return false
}
