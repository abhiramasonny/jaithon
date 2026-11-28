#: Deferred elementwise dispatches, encoded as one fused kernel when anything
#: else touches the device.
#:
#: An elementwise op that would take a dense fast path records itself here
#: instead of dispatching: its output is allocated and every check has run, so
#: shapes, dtypes and errors are settled at the call exactly as before. Only
#: the encoding waits. `std.gpu` reports every bind, read-back, flush and
#: synchronise to `_on_touch`, which encodes what is pending first, so nothing
#: can observe a pending output early or overwrite a pending input late.
#:
#: The pending ops share one element count, and each reads its operands either
#: from a buffer (dense, one value, or a row that repeats) or straight from an
#: earlier pending op's result at the same element. A flush of one op replays
#: its own eager kernel; a flush of several compiles one kernel that computes
#: them all per element and stores every result whose array is still live, so
#: an intermediate freed before the flush is never written. Each result goes
#: through the same `nf_convert` its own kernel applies, and every operand read
#: goes through an integer XOR with a runtime zero, salted per operand, so fast
#: math can neither contract nor reorder across an op boundary nor fold `x == x`
#: the way it cannot when the two sides arrive through separate pointers.
#:
#: `JAINUM_FUSE=0` turns the whole thing off and every op dispatches at once.
import std.gpu as gpu
from std.gpu import Buffer, Kernel
from std.os import env_or

let _ENABLED = env_or("JAINUM_FUSE", "1") != "0"
const _MOST_NODES = 16
const _MOST_BINDINGS = 30
const _CONST = -1
#: How many times a chain must be flushed before it is compiled. Building a
#: library costs tens of milliseconds, a thousand dispatches' worth, so a
#: chain met once replays its own kernels and only a chain met again, which is
#: what a loop body is, earns one.
const _COMPILE_AFTER = 2
#: How many times an op that last flushed alone dispatches at once before it
#: is queued again to see whether anything follows it now. Queuing an op that
#: ends up alone is pure host cost, and in a loop the same op is alone every
#: time.
const _SOLO_SKIPS = 16

class _Node {
    pub let out: Buffer
    pub let expr: str
    pub let names: list[str]
    pub let inputs: list[Buffer?]
    pub let steps: list[int]
    pub let consts: list[int]
    pub let params: list[int]
    pub let mode: int
    pub let low: int
    pub let high: int
    pub let kernel: Kernel
    pub let buffers: list[Buffer]
    pub let threads: int
    pub let scalars: list[int]
    pub var live: bool
    pub var store: bool
    pub var args: list[int]

    pub fn init(
        self,
        out: Buffer,
        expr: str,
        names: list[str],
        inputs: list[Buffer?],
        steps: list[int],
        consts: list[int],
        params: list[int],
        mode: int,
        low: int,
        high: int,
        kernel: Kernel,
        buffers: list[Buffer],
        threads: int,
        scalars: list[int]
    ) {
        self.out = out
        self.expr = expr
        self.names = names
        self.inputs = inputs
        self.steps = steps
        self.consts = consts
        self.params = params
        self.mode = mode
        self.low = low
        self.high = high
        self.kernel = kernel
        self.buffers = buffers
        self.threads = threads
        self.scalars = scalars
        self.live = true
        self.store = true
        self.args = []
    }

    pub fn replay(self) -> void {
        self.kernel.dispatch_async(self.buffers, self.threads, self.scalars)
    }
}

var _base = ""
var _ready = false
var _nodes: list[_Node] = []
var _owned: list[Buffer] = []
var _released: list[Buffer] = []
var _count = 0
var _flushing = false
var _fused_kernels: dict[str, Kernel] = {}
var _seen: dict[str, int] = {}
var _param_counts: dict[str, int] = {}
var _solo: dict[str, int] = {}
var _stats = [0, 0, 0]

#: Hand the fuser the Metal its kernels are built on: the `nf_` helpers every
#: table expression calls. Until it has them every op dispatches at once.
pub fn set_fused_base(source: str) -> void {
    _base = source
    _ready = _ENABLED and source != ""
}

#: Whether elementwise ops are being deferred and fused.
pub fn fusion_enabled() -> bool { return _ready }

#: Forget which ops were last seen alone, so the next one is queued whatever
#: came before. For tests that compare a fused run against a stepwise one.
pub fn forget_lone_ops() -> void { _solo = {} }

#: Ops recorded, fused kernels dispatched, and ops those kernels covered,
#: since the process started.
pub fn fusion_stats() -> list[int] { return [count for count in _stats] }

fn _contains(buffers: list[Buffer], buffer: Buffer) -> bool {
    for held in buffers {
        if held == buffer { return true }
    }
    return false
}

fn _reads(node: _Node, buffer: Buffer) -> bool {
    for input in node.inputs {
        if input == buffer { return true }
    }
    return false
}

fn _referenced(buffer: Buffer) -> bool {
    for node in _nodes {
        if node.out == buffer or _reads(node, buffer) { return true }
    }
    return _contains(_owned, buffer)
}

fn _on_touch(subject: any, kind: int) -> void {
    if _flushing or _nodes.len() == 0 { return }
    if kind == 0 or subject is null or _referenced(subject) { flush_pending() }
}

#: Whether freeing `buffer` can wait for the flush: it is a pending result
#: that a later pending op reads. The caller must then not free it; the fuser
#: does, after the flush, and skips writing it when nothing needs it in
#: memory.
pub fn release_pending(buffer: Buffer) -> bool {
    if _flushing or _nodes.len() == 0 { return false }
    var at = -1
    for index in 0.._nodes.len() {
        if _nodes[index].out == buffer { at = index }
    }
    if at < 0 or not _nodes[at].live { return false }
    for later in at + 1.._nodes.len() {
        if _reads(_nodes[later], buffer) {
            _nodes[at].live = false
            _released.push(buffer)
            return true
        }
    }
    return false
}

fn _used_params(expr: str, params: list[int]) -> list[int] {
    if params.len() == 0 { return params }
    var most = _param_counts.get(expr, -1)
    if most < 0 {
        most = 0
        for index in 0..params.len() {
            if expr.contains(f"p{index}") { most = index + 1 }
        }
        _param_counts[expr] = most
    }
    if most == params.len() { return params }
    return [params[index] for index in 0..most]
}

#: Whether an elementwise op over `expr` should be queued with `elementwise`
#: rather than dispatched at once. False while fusion is off, during a flush,
#: and for an op that would start a queue and was last seen flushing alone.
pub fn deferring(expr: str) -> bool {
    if not _ready or _flushing { return false }
    if _nodes.len() > 0 { return true }
    let skips = _solo.get(expr, 0)
    if skips == 0 { return true }
    _solo[expr] = skips - 1
    return false
}

#: Queue one elementwise op, or dispatch it now when it cannot be queued.
#:
#: `kernel`, `buffers`, `threads` and `scalars` are the op's own eager
#: dispatch, replayed unchanged when it ends up alone. `expr` is its Metal
#: expression over `names`; operand `i` reads `inputs[i]` at `steps[i]` (0 one
#: value, 1 dense, `n` a run of `n` that repeats, a multiple of four), or the
#: float bits `consts[i]` when `inputs[i]` is null. `params` are the bits of
#: `p0` upward. `owned` are temporaries the op held only for this dispatch,
#: freed once it is encoded.
pub fn elementwise(
    out: Buffer,
    count: int,
    expr: str,
    names: list[str],
    inputs: list[Buffer?],
    steps: list[int],
    consts: list[int],
    params: list[int],
    mode: int,
    low: int,
    high: int,
    kernel: Kernel,
    buffers: list[Buffer],
    threads: int,
    scalars: list[int],
    owned: list[Buffer] = []
) -> void {
    if not _ready or _flushing {
        kernel.dispatch_async(buffers, threads, scalars)
        for held in owned { held.free() }
        return
    }
    for input in inputs {
        if input is not null and input.is_freed() {
            throw RuntimeError("this Buffer has already been freed")
        }
    }
    if _nodes.len() > 0 {
        if _released.len() > 0 {
            for input in inputs {
                if input is not null and _contains(_released, input) {
                    throw RuntimeError("this Buffer has already been freed")
                }
            }
        }
        if count != _count or _nodes.len() >= _MOST_NODES { flush_pending() }
    }
    if _nodes.len() == 0 {
        _count = count
        gpu.set_touch_hook(_on_touch)
    }
    for held in owned { _owned.push(held) }
    _nodes.push(
        _Node(
            out, expr, names, inputs, steps, consts, _used_params(expr, params), mode, low, high,
            kernel, buffers, threads, scalars
        )
    )
    _stats[0] += 1
}

#: Encode everything pending. Every device access does this first, so a
#: caller only needs it to put queued work in front of the GPU sooner.
pub fn flush_pending() -> void {
    if _flushing or _nodes.len() == 0 { return }
    _flushing = true
    gpu.set_touch_hook(null)
    let nodes = _nodes
    let owned = _owned
    let released = _released
    _nodes = []
    if owned.len() > 0 { _owned = [] }
    if released.len() > 0 { _released = [] }
    if nodes.len() == 1 {
        _solo[nodes[0].expr] = _SOLO_SKIPS
        nodes[0].replay()
    } else {
        _plan(nodes, _count)
    }
    for held in owned { held.free() }
    for held in released { held.free() }
    _flushing = false
}

#: Split the pending ops into runs one kernel can compute, and dispatch them
#: in order. A run ends where an op reads an earlier result other than at its
#: own element, or where the kernel would run out of argument slots; a result
#: a later run reads is stored even if its array was freed.
fn _plan(nodes: list[_Node], count: int) -> void {
    var first = 0
    var leaves: list[Buffer] = []
    var steps: list[int] = []
    var bindings = 2
    var index = 0
    while index < nodes.len() {
        let node = nodes[index]
        var args: list[int] = []
        var added = 1 + node.params.len()
        var split = false
        var fresh: list[Buffer] = []
        var fresh_steps: list[int] = []
        for operand in 0..node.inputs.len() {
            let input = node.inputs[operand]
            if input is null {
                args.push(_CONST)
                added += 1
                continue
            }
            let step = node.steps[operand]
            var producer = -1
            var back = index - 1
            while back >= first {
                if nodes[back].out == input {
                    producer = back
                    break
                }
                back -= 1
            }
            if producer >= 0 {
                if step != 1 { split = true }
                args.push(producer - first)
                continue
            }
            var leaf = -1
            for slot in 0..leaves.len() {
                if leaves[slot] == input and steps[slot] == step { leaf = slot }
            }
            for slot in 0..fresh.len() {
                if fresh[slot] == input and fresh_steps[slot] == step { leaf = leaves.len() + slot }
            }
            if leaf < 0 {
                leaf = leaves.len() + fresh.len()
                fresh.push(input)
                fresh_steps.push(step)
                added += if step > 1 { 2 } else { 1 }
            }
            args.push(-2 - leaf)
        }
        if index > first and (split or bindings + added > _MOST_BINDINGS) {
            _run(nodes, first, index, leaves, steps, count)
            first = index
            leaves = []
            steps = []
            bindings = 2
            continue
        }
        node.args = args
        for slot in 0..fresh.len() {
            leaves.push(fresh[slot])
            steps.push(fresh_steps[slot])
        }
        bindings += added
        index += 1
    }
    _run(nodes, first, nodes.len(), leaves, steps, count)
}

fn _run(
    nodes: list[_Node],
    first: int,
    end: int,
    leaves: list[Buffer],
    steps: list[int],
    count: int
) -> void {
    if end - first == 1 {
        nodes[first].replay()
        return
    }
    let group = [nodes[at] for at in first..end]
    var key = ""
    for step in steps { key += if step == 0 { "s" } elif step == 1 { "d" } else { "r" } }
    var bound: list[Buffer] = []
    for node in group {
        node.store = node.live
        if not node.store {
            for later in end..nodes.len() {
                if _reads(nodes[later], node.out) { node.store = true }
            }
        }
        key += f"|{node.expr}#{node.mode},{node.low},{node.high}#{node.args}#{node.params.len()}"
        if node.store {
            key += "!"
            bound.push(node.out)
        }
    }
    var kernel = _fused_kernels.get(key, null)
    if kernel is null {
        let seen = _seen.get(key, 0) + 1
        _seen[key] = seen
        if seen < _COMPILE_AFTER {
            for node in group { node.replay() }
            return
        }
        try {
            kernel = Kernel.compile(_source(group, steps), "nfz_fused")
        } catch _error: Error {
            for node in group { node.replay() }
            return
        }
        _fused_kernels[key] = kernel
    }
    for leaf in leaves { bound.push(leaf) }
    var scalars = [count, 0]
    for step in steps {
        if step > 1 { scalars.push(step) }
    }
    for node in group {
        for operand in 0..node.args.len() {
            if node.args[operand] == _CONST { scalars.push(node.consts[operand]) }
        }
        for bits in node.params { scalars.push(bits) }
    }
    kernel.dispatch_async(bound, (count + 3) // 4, scalars)
    _stats[1] += 1
    _stats[2] += group.len()
}

fn _source(nodes: list[_Node], steps: list[int]) -> str {
    var head: list[str] = []
    var slot = 0
    for index in 0..nodes.len() {
        if nodes[index].store {
            head.push(f"device float* o{index} [[buffer({slot})]]")
            slot += 1
        }
    }
    for index in 0..steps.len() {
        head.push(f"device const float* l{index} [[buffer({slot})]]")
        slot += 1
    }
    head.push(f"constant uint& count [[buffer({slot})]]")
    head.push(f"constant uint& zero [[buffer({slot + 1})]]")
    slot += 2
    var wraps: list[str] = []
    for index in 0..steps.len() {
        if steps[index] > 1 {
            head.push(f"constant uint& w{index} [[buffer({slot})]]")
            wraps.push(f"w{index}")
            slot += 1
        } else {
            wraps.push(f"{steps[index]}u")
        }
    }
    var uniforms: list[list[str]] = []
    var params: list[list[str]] = []
    for index in 0..nodes.len() {
        let node = nodes[index]
        var mine: list[str] = []
        for arg in node.args {
            if arg == _CONST {
                head.push(f"constant uint& u{slot} [[buffer({slot})]]")
                mine.push(f"u{slot}")
                slot += 1
            } else {
                mine.push("")
            }
        }
        uniforms.push(mine)
        var named: list[str] = []
        for _bits in node.params {
            head.push(f"constant uint& u{slot} [[buffer({slot})]]")
            named.push(f"u{slot}")
            slot += 1
        }
        params.push(named)
    }
    let body4 = _body(nodes, steps, wraps, uniforms, params, "float4", "nf_load4", "at")
    let body1 = _body(nodes, steps, wraps, uniforms, params, "float", "nf_load1", "k")
    var store4 = ""
    var store1 = ""
    for index in 0..nodes.len() {
        if nodes[index].store {
            store4 += f"        *((device float4*)(o{index} + at)) = v{index};\n"
            store1 += f"        o{index}[k] = v{index};\n"
        }
    }
    let signature = ",\n                      ".join(head)
    let kernel = _FUSED.replace("@HEAD@", signature).replace("@BODY4@", body4 + store4)
    return _base + _LAUNDER + kernel.replace("@BODY1@", body1 + store1)
}

let _FUSED = """
kernel void nfz_fused(@HEAD@,
                      uint id [[thread_position_in_grid]]) {
    uint at = id * 4u;
    if (at + 4u <= count) {
@BODY4@        return;
    }
    for (uint k = at; k < count; k++) {
@BODY1@    }
}
"""

fn _body(
    nodes: list[_Node],
    steps: list[int],
    wraps: list[str],
    uniforms: list[list[str]],
    params: list[list[str]],
    vector: str,
    load: str,
    at: str
) -> str {
    var text = ""
    for index in 0..steps.len() {
        text += f"        {vector} L{index} = {load}(l{index}, {at}, {wraps[index]});\n"
    }
    for index in 0..nodes.len() {
        let node = nodes[index]
        text += f"        {vector} v{index};\n" + "        {\n"
        for operand in 0..node.args.len() {
            let arg = node.args[operand]
            let name = node.names[operand]
            let salt = f"zero * {operand + 1}u"
            if arg == _CONST {
                let bits = uniforms[index][operand]
                text += f"            {vector} {name} = {vector}(as_type<float>({bits}));\n"
            } elif arg >= 0 {
                text += f"            {vector} {name} = nf_launder(v{arg}, {salt});\n"
            } else {
                let leaf = -2 - arg
                text += f"            {vector} {name} = nf_launder(L{leaf}, {salt});\n"
            }
        }
        for which in 0..params[index].len() {
            if node.expr.contains(f"p{which}") {
                let bits = params[index][which]
                text += f"            float p{which} = as_type<float>({bits});\n"
            }
        }
        let convert = f"{node.mode}u, as_type<float>({node.low}u), as_type<float>({node.high}u)"
        text += f"            v{index} = nf_convert({node.expr}, {convert});\n"
        text += "        }\n"
    }
    return text
}

let _LAUNDER = """
inline float nf_launder(float v, uint zero) { return as_type<float>(as_type<uint>(v) ^ zero); }
inline float4 nf_launder(float4 v, uint zero) { return as_type<float4>(as_type<uint4>(v) ^ zero); }
"""
