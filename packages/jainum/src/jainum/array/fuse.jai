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

class _Node {
    pub let out: Buffer
    pub let expr: str
    pub let names: list[str]
    pub let args: list[int]
    pub let consts: list[int]
    pub let params: list[int]
    pub let convert: str
    pub let kernel: Kernel
    pub let buffers: list[Buffer]
    pub let threads: int
    pub let scalars: list[int]
    pub var live: bool
    pub var consumers: int

    pub fn init(
        self,
        out: Buffer,
        expr: str,
        names: list[str],
        args: list[int],
        consts: list[int],
        params: list[int],
        convert: str,
        kernel: Kernel,
        buffers: list[Buffer],
        threads: int,
        scalars: list[int]
    ) {
        self.out = out
        self.expr = expr
        self.names = names
        self.args = args
        self.consts = consts
        self.params = params
        self.convert = convert
        self.kernel = kernel
        self.buffers = buffers
        self.threads = threads
        self.scalars = scalars
        self.live = true
        self.consumers = 0
    }

    pub fn replay(self) -> void {
        self.kernel.dispatch_async(self.buffers, self.threads, self.scalars)
    }
}

var _base = ""
var _nodes: list[_Node] = []
var _leaf_buffers: list[Buffer] = []
var _leaf_steps: list[int] = []
var _owned: list[Buffer] = []
var _released: list[Buffer] = []
var _count = 0
var _bindings = 0
var _flushing = false
var _fused_kernels: dict[str, Kernel] = {}
var _seen: dict[str, int] = {}
var _stats = [0, 0, 0]

#: Hand the fuser the Metal its kernels are built on: the prelude and the
#: `nf_` helpers every table expression calls. Until it has them every op
#: dispatches at once.
pub fn set_fused_base(source: str) -> void {
    _base = source
    if _ENABLED { gpu.set_touch_hook(_on_touch) }
}

#: Whether elementwise ops are being deferred and fused.
pub fn fusion_enabled() -> bool { return _ENABLED and _base != "" }

#: Ops recorded, fused kernels dispatched, and ops those kernels covered,
#: since the process started.
pub fn fusion_stats() -> list[int] { return [count for count in _stats] }

fn _node_of(buffer: Buffer) -> int {
    var at = _nodes.len() - 1
    while at >= 0 {
        if _nodes[at].out == buffer { return at }
        at -= 1
    }
    return -1
}

fn _referenced(buffer: Buffer) -> bool {
    for node in _nodes {
        if node.out == buffer { return true }
    }
    for leaf in _leaf_buffers {
        if leaf == buffer { return true }
    }
    for held in _owned {
        if held == buffer { return true }
    }
    return false
}

fn _on_touch(subject: any, kind: int) -> void {
    if _flushing or _nodes.len() == 0 { return }
    if kind == 0 or subject is null or _referenced(subject) { flush_pending() }
}

#: Whether freeing `buffer` can wait for the flush: it is a pending result
#: some later pending op reads in-register. The caller must then not free it;
#: the fuser does, after the flush, and skips writing it at all.
pub fn release_pending(buffer: Buffer) -> bool {
    if _flushing or _nodes.len() == 0 { return false }
    let at = _node_of(buffer)
    if at < 0 or _nodes[at].consumers == 0 or not _nodes[at].live { return false }
    _nodes[at].live = false
    _released.push(buffer)
    return true
}

fn _released_already(buffer: Buffer) -> bool {
    for gone in _released {
        if gone == buffer { return true }
    }
    return false
}

fn _used_params(expr: str, params: list[int]) -> list[int] {
    var most = 0
    for index in 0..params.len() {
        if expr.contains(f"p{index}") { most = index + 1 }
    }
    return [params[index] for index in 0..most]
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
    if not _ENABLED or _base == "" or _flushing or count <= 0 {
        kernel.dispatch_async(buffers, threads, scalars)
        for held in owned { held.free() }
        return
    }
    for input in inputs {
        if input is not null and (input.is_freed() or _released_already(input)) {
            throw RuntimeError("this Buffer has already been freed")
        }
    }
    if _nodes.len() > 0 {
        var must = count != _count or _nodes.len() >= _MOST_NODES
        for index in 0..inputs.len() {
            let input = inputs[index]
            if input is null { continue }
            let at = _node_of(input)
            if at >= 0 and steps[index] != 1 { must = true }
        }
        if must { flush_pending() }
    }
    var args: list[int] = []
    var fresh: list[int] = []
    var added = 1
    for index in 0..inputs.len() {
        let input = inputs[index]
        if input is null {
            args.push(_CONST)
            added += 1
            continue
        }
        let at = _node_of(input)
        if at >= 0 {
            args.push(at)
            continue
        }
        var leaf = -1
        for slot in 0.._leaf_buffers.len() {
            if _leaf_buffers[slot] == input and _leaf_steps[slot] == steps[index] { leaf = slot }
        }
        if leaf < 0 {
            for slot in 0..fresh.len() {
                let pending = fresh[slot]
                if inputs[pending] == input and steps[pending] == steps[index] {
                    leaf = _leaf_buffers.len() + slot
                }
            }
        }
        if leaf < 0 {
            leaf = _leaf_buffers.len() + fresh.len()
            fresh.push(index)
            added += if steps[index] > 1 { 2 } else { 1 }
        }
        args.push(-2 - leaf)
    }
    let used = _used_params(expr, params)
    added += used.len()
    if _nodes.len() > 0 and _bindings + added > _MOST_BINDINGS {
        flush_pending()
        elementwise(
            out, count, expr, names, inputs, steps, consts, params, mode, low, high,
            kernel, buffers, threads, scalars, owned
        )
        return
    }
    if _nodes.len() == 0 {
        _count = count
        _bindings = 2
    }
    for index in fresh {
        _leaf_buffers.push(inputs[index] ?? out)
        _leaf_steps.push(steps[index])
    }
    for arg in args {
        if arg >= 0 { _nodes[arg].consumers += 1 }
    }
    for held in owned { _owned.push(held) }
    _bindings += added
    let convert = f"{mode}u, as_type<float>({low}u), as_type<float>({high}u)"
    _nodes.push(
        _Node(out, expr, names, args, consts, used, convert, kernel, buffers, threads, scalars)
    )
    _stats[0] += 1
}

#: Encode everything pending. Every device access does this first, so a
#: caller only needs it to put queued work in front of the GPU sooner.
pub fn flush_pending() -> void {
    if _flushing or _nodes.len() == 0 { return }
    _flushing = true
    let nodes = _nodes
    let leaves = _leaf_buffers
    let steps = _leaf_steps
    let owned = _owned
    let released = _released
    let count = _count
    _nodes = []
    _leaf_buffers = []
    _leaf_steps = []
    _owned = []
    _released = []
    _count = 0
    _bindings = 0
    if nodes.len() == 1 {
        nodes[0].replay()
    } else {
        _dispatch_fused(nodes, leaves, steps, count)
    }
    for held in owned { held.free() }
    for held in released { held.free() }
    _flushing = false
}

fn _dispatch_fused(nodes: list[_Node], leaves: list[Buffer], steps: list[int], count: int) {
    var key = ""
    for step in steps { key += if step == 0 { "s" } elif step == 1 { "d" } else { "r" } }
    var bound: list[Buffer] = []
    for node in nodes {
        key += f"|{node.expr}#{node.convert}#{node.args}#{node.params.len()}"
        if node.live {
            key += "!"
            bound.push(node.out)
        }
    }
    var kernel = _fused_kernels.get(key, null)
    if kernel is null {
        let seen = _seen.get(key, 0) + 1
        _seen[key] = seen
        if seen < _COMPILE_AFTER {
            for node in nodes { node.replay() }
            return
        }
        try {
            kernel = Kernel.compile(_source(nodes, steps), "nfz_fused")
        } catch _error: Error {
            for node in nodes { node.replay() }
            return
        }
        _fused_kernels[key] = kernel
    }
    for leaf in leaves { bound.push(leaf) }
    var scalars = [count, 0]
    for step in steps {
        if step > 1 { scalars.push(step) }
    }
    for node in nodes {
        for index in 0..node.args.len() {
            if node.args[index] == _CONST { scalars.push(node.consts[index]) }
        }
        for bits in node.params { scalars.push(bits) }
    }
    kernel.dispatch_async(bound, (count + 3) // 4, scalars)
    _stats[1] += 1
    _stats[2] += nodes.len()
}

fn _source(nodes: list[_Node], steps: list[int]) -> str {
    var head: list[str] = []
    var slot = 0
    for index in 0..nodes.len() {
        if nodes[index].live {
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
        if nodes[index].live {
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
        text += f"            v{index} = nf_convert({node.expr}, {node.convert});\n"
        text += "        }\n"
    }
    return text
}

let _LAUNDER = """
inline float nf_launder(float v, uint zero) { return as_type<float>(as_type<uint>(v) ^ zero); }
inline float4 nf_launder(float4 v, uint zero) { return as_type<float4>(as_type<uint4>(v) ^ zero); }
"""
