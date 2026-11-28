#: Axis reductions and scans: the folds, the arg-folds, the cumulative passes,
#: and the two whole-array predicates that are reductions rather than ufuncs.
#:
#: The kernel shape is the point of this module. A reduction has two extents
#: that pull in opposite directions — how many answers it produces
#: (`segments`) and how many elements each answer folds (`n`) — and a grid
#: sized off the wrong one starves. Giving every output a thread is what this
#: repo has been bitten by: reducing `[1000000, 8]` down axis 0 leaves eight
#: threads holding eight million elements. So the general path permutes the
#: reduced axes to the fast side, hands each segment a *slice of a
#: threadgroup*, and picks that slice's width from `n`:
#:
#: | `n` | width | one group covers | why |
#: | --- | --- | --- | --- |
#: | 3 | 4 | 64 segments | a short axis must not cost 252 idle lanes |
#: | 1000 | 256 | 1 segment | the group strides the axis, as `group_total` does |
#: | 10^7, one segment | 256 | 1 chunk of 1 | a second pass joins the chunks |
#:
#: which is one kernel: width 256 is jaitensor's `group_total` pattern, width 1
#: is a thread per output, and both are right in their own regime. The
#: fallback for a single huge segment is the two-stage partial/finish pass,
#: capped at 1024 groups so the finish stays one dispatch.
#:
#: `axis` is `null` for everything, an int, or a list or tuple of them.
#: `keepdims` leaves the reduced axes as length one, and `dtype` names the
#: accumulator, which is also the result — numpy's rule, and the reason
#: `sum` of an integer array comes back `INT64`.
#:
#: The nan-aware family is a flag on the same kernels rather than a second set
#: of them. It is not a substitution of the identity: `nanmin`'s identity is
#: NaN and its combine drops a NaN operand, which is what makes an all-NaN
#: slice come back NaN the way numpy's does.
#:
#: Axis permutation is done here, on `shape` and `strides` directly, rather
#: than through `manipulate`: a reduction needs the two halves as separate
#: extent lists for the kernel to walk, which is not what a transpose returns,
#: and taking the dependency would buy nothing.
import std.math
import std.gpu.host as accel
from std.gpu import Buffer
from std.os import env_or
from .array import BOOL, FLOAT32, INT64, GROUP, NDArray, OP_DIV, OP_SUB
from .array import binary_arith, broadcast_shapes, diagonal_view, dtype_is_integer
from .array import element_count, f32_bits, fill, is_contiguous, kernel_of
from .array import layout_buffer, normalize_axes, normalize_axis, require_real
from .reduce.shader import SOURCE

#: Fold selector: running total. Also the finish of every counting fold.
const OP_SUM = 0
#: Fold selector: running product.
const OP_PROD = 1
#: Fold selector: smallest value.
const OP_MIN = 2
#: Fold selector: largest value.
const OP_MAX = 3
#: Fold selector: 1 when any element is non-zero.
const OP_ANY = 4
#: Fold selector: 1 when every element is non-zero.
const OP_ALL = 5
#: Fold selector: how many elements are non-zero.
const OP_NONZERO = 6
#: Fold selector: how many elements are not NaN, which is the divisor every
#: nan-aware average needs.
const OP_FINITE = 7
#: Fold selector: total of `(x - center[segment])^2`, the second pass of a
#: variance. Two passes and not `E[x^2] - E[x]^2`: the one-pass formula
#: cancels catastrophically once the mean is large next to the spread, and a
#: variance that reports a negative number is worse than one extra read.
const OP_CENTERED = 8

#: Groups a chunked fold or scan aims for. 1024 fills every Apple GPU this
#: runs on, and it is also the most partials the single finish dispatch wants
#: to walk — the two bounds want the same number, so there is one constant.
const _TARGET_GROUPS = 1024

#: `JAINUM_NARROW_FINISH=0` keeps a chunked fold's finish at a full group a
#: segment, for an A/B. The answers are the same to the bit. Read once.
let _NARROW_FINISH = env_or("JAINUM_NARROW_FINISH", "1") != "0"

#: `JAINUM_SHUFFLE_TREE=0` keeps the last five rounds of a fold's tree in
#: threadgroup memory instead of simd shuffles, for an A/B. Bit-identical.
#: Read once.
let _SHUFFLE_TREE = env_or("JAINUM_SHUFFLE_TREE", "1") != "0"

#: The longest dense row `nr_scan_rows` stages in threadgroup memory.
const _SCAN_ROW_MAX = 4096

#: The shortest run a thread of `nr_scan_rows` must own before staging a row
#: beats the chunk kernel.
const _SCAN_TILE_RUN = 6

#: `JAINUM_ROW_SCAN=0` keeps a dense last-axis scan on the strided chunk
#: kernel, for an A/B. The answers are the same to the bit. Read once.
let _ROW_SCAN = env_or("JAINUM_ROW_SCAN", "1") != "0"

#: Elements below which splitting a segment across groups costs more in
#: launches and partials than it wins in parallelism.
const _CHUNK_FLOOR = 2048

#: The same floor for a lane-per-segment fold, whose threads read shoulder to
#: shoulder: a short slice costs it nothing and the grid needs the groups.
const _SEGMENT_CHUNK_FLOOR = 64

fn _larger(a: int, b: int) -> int { return if a > b { a } else { b } }

fn _smaller(a: int, b: int) -> int { return if a < b { a } else { b } }

fn _magnitude(value: int) -> int { return if value < 0 { -value } else { value } }

#: The axes a call names, normalised: `null` is every axis, an int is one, and
#: a list or tuple is several. numpy's `axis=()` — reduce nothing — arrives
#: here as an empty list and folds each element with itself, which is a copy.
fn _axes_of(axis: any, ndim: int) -> list[int] {
    if axis is null { return [at for at in 0..ndim] }
    if axis is int { return [normalize_axis(axis, ndim)] }
    if axis is list { return normalize_axes([at for at in axis], ndim) }
    if axis is tuple { return normalize_axes([at for at in axis], ndim) }
    throw TypeError(f"an axis is an int, a list of ints or null, not {type_of(axis)}")
}

#: The shape a reduction over `axes` leaves behind.
fn _result_shape(shape: list[int], axes: list[int], keepdims: bool) -> list[int] {
    var reduced = [false for _axis in shape]
    for at in axes { reduced[at] = true }
    var out: list[int] = []
    for axis in 0..shape.len() {
        if not reduced[axis] {
            out.push(shape[axis])
        } elif keepdims {
            out.push(1)
        }
    }
    return out
}

#: Elements one output of a reduction over `axes` folds.
fn _reduced_count(shape: list[int], axes: list[int]) -> int {
    var total = 1
    for at in axes { total *= shape[at] }
    return total
}

#: The dtype a total or a product accumulates in.
#:
#: numpy widens an integer input to the platform integer and leaves a float
#: alone, and since `dtype` names the accumulator it also names the result.
fn _sum_dtype(source: int, dtype: int) -> int {
    if dtype >= 0 { return dtype }
    if dtype_is_integer(source) { return INT64 }
    return source
}

#: The dtype an average accumulates in: never an integer one, because the
#: answer is a ratio.
fn _float_dtype(source: int, dtype: int) -> int {
    if dtype >= 0 { return dtype }
    if dtype_is_integer(source) { return FLOAT32 }
    return source
}

#: `a` read through the accumulator dtype the caller named.
#:
#: Only when that rounds — accumulating float data in an integer dtype is the
#: one case where numpy truncates on the way in. Widening a `BOOL` to an
#: `INT64` changes no bits and is not worth a copy.
fn _as_accumulator(a: NDArray, dtype: int) -> NDArray {
    if dtype < 0 or dtype_is_integer(a.dtype) or not dtype_is_integer(dtype) { return a }
    return a.astype(dtype)
}

#: Reduced axes in falling stride order, so the one that moves fastest ends up
#: innermost and neighbouring threads read neighbouring slots.
#:
#: An insertion sort: there are as many axes as the array has dimensions.
fn _by_falling_stride(axes: list[int], strides: list[int]) -> list[int] {
    var out = [at for at in axes]
    for index in 1..out.len() {
        let axis = out[index]
        var at = index
        while at > 0 and _magnitude(strides[out[at - 1]]) < _magnitude(strides[axis]) {
            out[at] = out[at - 1]
            at -= 1
        }
        out[at] = axis
    }
    return out
}

#: How a fold is spread over the grid: the two extents, the access shortcuts
#: the layout allows, and the metadata block the kernel walks.
class _Plan {
    #: Outputs, one per element of the kept axes.
    pub let segments: int
    #: Elements each output folds.
    pub let n: int
    #: Bit 0 the kept axes are a dense run, bit 1 the reduced axes are, bit 2
    #: the reduced run also takes float4 loads.
    pub let flags: int
    #: Threads one segment gets. A power of two dividing `GROUP`.
    pub let width: int
    #: Elements one chunk of a segment covers.
    pub let per: int
    #: Chunks a segment is split into. More than one asks for a finish pass.
    pub let chunks: int
    #: Extents and strides of both halves, as `nr_walk` reads them.
    pub let meta: Buffer

    pub fn init(
        self,
        segments: int,
        n: int,
        flags: int,
        width: int,
        per: int,
        chunks: int,
        meta: Buffer
    ) {
        self.segments = segments
        self.n = n
        self.flags = flags
        self.width = width
        self.per = per
        self.chunks = chunks
        self.meta = meta
    }

    #: Threadgroups the first dispatch runs.
    pub fn groups(self) -> int {
        let each = GROUP // self.width
        return (self.segments + each - 1) // each * self.chunks
    }
}

#: Chunks worth splitting a segment into, given how many segments there
#: already are. Capped so `segments * chunks` never passes `_TARGET_GROUPS`
#: and the finish pass therefore stays one dispatch over a small buffer.
fn _chunks_for(groups: int, n: int, floor: int) -> int {
    if groups >= _TARGET_GROUPS { return 1 }
    let by_grid = _TARGET_GROUPS // _larger(1, groups)
    let by_work = n // floor
    return _larger(1, _smaller(by_grid, by_work))
}

#: Split `a`'s axes into the kept half and the reduced half and work out how
#: the grid should cover them.
#:
#: `sort_inner` is false for the arg-folds, whose answer is an index into the
#: reduced block: that index has to decompose in the caller's axis order, so
#: they give up the coalescing the stride sort would buy.
fn _plan(a: NDArray, axes: list[int], allow_quad: bool, sort_inner: bool) -> _Plan {
    let rank = a.ndim()
    var reduced = [false for _axis in 0..rank]
    for at in axes { reduced[at] = true }

    var outer_shape: list[int] = []
    var outer_strides: list[int] = []
    for axis in 0..rank {
        if reduced[axis] { continue }
        outer_shape.push(a.shape[axis])
        outer_strides.push(a.strides[axis])
    }
    let order = if sort_inner { _by_falling_stride(axes, a.strides) } else { axes }
    var inner_shape: list[int] = []
    var inner_strides: list[int] = []
    for axis in order {
        inner_shape.push(a.shape[axis])
        inner_strides.push(a.strides[axis])
    }

    var flags = 0
    var outer_step = 0
    var inner_step = 0
    if outer_shape.len() == 0 {
        flags = flags | 1
    } else {
        outer_step = outer_strides[outer_strides.len() - 1]
        if is_contiguous(outer_shape, outer_strides, outer_step) {
            flags = flags | 1
        } else {
            outer_step = 0
        }
    }
    if inner_shape.len() == 0 {
        flags = flags | 2
    } else {
        inner_step = inner_strides[inner_strides.len() - 1]
        if is_contiguous(inner_shape, inner_strides, inner_step) {
            flags = flags | 2
        } else {
            inner_step = 0
        }
    }

    let segments = element_count(outer_shape)
    let n = element_count(inner_shape)
    #: A float4 load needs the run to be unit-strided and every segment's first
    #: slot to be sixteen-byte aligned, which is a property of the offset and
    #: of the kept strides, both known here.
    var quad = allow_quad and flags & 2 != 0 and inner_step == 1 and n % 4 == 0
    if quad {
        var aligned = a.offset % 4 == 0
        for stride in outer_strides { if stride % 4 != 0 { aligned = false } }
        quad = aligned
    }
    if quad { flags = flags | 4 }

    #: Which way the group is cut decides whether the reads coalesce.
    #:
    #: `width` threads share one segment, so consecutive lanes step along the
    #: REDUCED axis. That is what a contiguous run wants. When the reduced axis
    #: is strided instead -- summing down the columns of a C-ordered matrix --
    #: those lanes land `inner_step` apart and each pulls its own cache line:
    #: [4096, 4096] along axis 0 read 88 GB/s where the same bytes along axis 1
    #: read 235, on a device that does better than 400. One lane per SEGMENT
    #: turns it round, since neighbouring segments are then neighbouring
    #: addresses, and the kernel already covers that shape -- it is `width` of
    #: one, the case written for an axis three elements wide. Worth 1.58x.
    #:
    #: Sixteen groups is too few to hide the latency, so the chunking is done
    #: against the GROUP count here rather than the segment count -- they stop
    #: being the same number once a group holds 256 segments. Every other shape
    #: keeps the plan it had, deliberately: passing the group count everywhere
    #: is the more honest rule, but it moves plans this has not measured, and
    #: the axis-1 row moved the wrong way when it was tried.
    let wide_enough = segments >= GROUP
    let by_segment = outer_step == 1 and not quad and inner_step != 1 and wide_enough
    let units = if quad { n // 4 } else { n }
    var width = 1
    if not by_segment {
        while width < units and width < GROUP { width *= 2 }
    }
    var chunks = if by_segment {
        _chunks_for((segments + GROUP - 1) // GROUP, n, _SEGMENT_CHUNK_FLOOR)
    } else {
        _chunks_for(segments, n, _CHUNK_FLOOR)
    }
    var per = n
    if chunks > 1 {
        if not by_segment { width = GROUP }
        per = (n + chunks - 1) // chunks
        #: A chunk boundary that is not a multiple of four would unalign every
        #: float4 load after the first chunk.
        if quad { per = (per + 3) // 4 * 4 }
        chunks = (n + per - 1) // per
    }

    var values = [
        float(outer_shape.len()),
        float(inner_shape.len()),
        float(outer_step),
        float(inner_step),
    ]
    for extent in outer_shape { values.push(float(extent)) }
    for stride in outer_strides { values.push(float(stride)) }
    for extent in inner_shape { values.push(float(extent)) }
    for stride in inner_strides { values.push(float(stride)) }
    let meta = Buffer(values.len())
    meta.upload(values)
    return _Plan(segments, n, flags, width, per, chunks, meta)
}

#: The four-float metadata a fold over an already-dense `[segments, n]` block
#: reads: no walk, both steps known.
fn _flat_meta(outer_step: int, inner_step: int) -> Buffer {
    let meta = Buffer(4)
    meta.upload([0.0, 0.0, float(outer_step), float(inner_step)])
    return meta
}

#: The op that joins partials, which is not always the op that made them: a
#: count and a squared deviation are both totalled, whatever produced them.
fn _finish_op(op: int) -> int {
    if op == OP_NONZERO or op == OP_FINITE or op == OP_CENTERED { return OP_SUM }
    return op
}

#: What a fold over nothing answers, so an empty axis needs no dispatch.
#:
#: Only the folds that have one are here. A minimum over nothing does not, and
#: `_reduce` refuses that call rather than reaching this — an identity of +inf
#: would answer where numpy raises, and the nan-aware pair would have to build
#: their NaN as `0.0 / 0.0`, which this VM raises on rather than returning.
fn _identity_of(op: int) -> float {
    if op == OP_PROD or op == OP_ALL { return 1.0 }
    return 0.0
}

#: Run `op` over `a`'s `axes` into `dst`, which holds one float per segment.
fn _fold_into(
    dst: Buffer,
    a: NDArray,
    axes: list[int],
    op: int,
    skip_nan: int,
    center: Buffer?
) -> void {
    let plan = _plan(a, axes, true, true)
    defer { plan.meta.free() }
    #: An unused centre still has to be bound, and the source is the one
    #: read-only allocation already resident for this dispatch.
    let gate = center ?? a.storage
    let fold = kernel_of(SOURCE, "nr_fold")
    let target = if plan.chunks == 1 { dst } else { Buffer(plan.segments * plan.chunks) }
    let tree = if _SHUFFLE_TREE { 8 } else { 0 }
    fold.dispatch_async(
        [target, a.storage, gate, plan.meta],
        plan.groups() * GROUP,
        [
            plan.segments,
            plan.n,
            op,
            skip_nan,
            plan.flags | tree,
            a.offset,
            plan.per,
            plan.chunks,
            plan.width,
        ],
        GROUP
    )
    if plan.chunks == 1 { return }
    let partials = target
    let flat = _flat_meta(plan.chunks, 1)
    defer { partials.free() }
    defer { flat.free() }
    #: The finish folds `chunks` partials a segment. A width of the next power
    #: of two at or above that runs the same tree as a width of GROUP: the
    #: lanes past `chunks` hold the identity, and folding the identity into a
    #: partial that already started from it changes no bit. So the narrow
    #: width is the same answer from a quarter of the groups or fewer. It
    #: stops at GROUP: `_chunks_for` allows up to `_TARGET_GROUPS` chunks, and
    #: past GROUP of them each lane already walks several, as before.
    var width = GROUP
    if _NARROW_FINISH {
        width = 1
        while width < plan.chunks and width < GROUP { width *= 2 }
    }
    let each = GROUP // width
    fold.dispatch_async(
        [dst, partials, partials, flat],
        (plan.segments + each - 1) // each * GROUP,
        [plan.segments, plan.chunks, _finish_op(op), skip_nan, 3 | tree, 0, plan.chunks, 1, width],
        GROUP
    )
}

#: The whole of a plain reduction: shape it, hand the empty case its identity,
#: and dispatch.
fn _reduce(
    a: NDArray,
    axis: any,
    keepdims: bool,
    dtype: int,
    result_dtype: int,
    op: int,
    skip_nan: int,
    what: str
) -> NDArray {
    require_real(a, what)
    let axes = _axes_of(axis, a.ndim())
    let out = NDArray(_result_shape(a.shape, axes, keepdims), result_dtype)
    if out.size() == 0 { return out }
    let n = _reduced_count(a.shape, axes)
    if n == 0 {
        if op == OP_MIN or op == OP_MAX {
            throw ValueError(f"{what} of a zero-size axis has no answer")
        }
        fill(out, _identity_of(op))
        return out
    }
    if _host_folds(a, axes, result_dtype, op, skip_nan, n) {
        let (source, owned) = if a.offset == 0 {
            (a.storage, false)
        } else {
            (a.storage.view(a.offset, n), true)
        }
        accel.reduce(source, out.storage, n, if op == OP_SUM { 0 } elif op == OP_MIN { 1 } else { 2 })
        if owned { source.free() }
        return out
    }
    let work = _as_accumulator(a, dtype)
    defer { if not work == a { work.free() } }
    _fold_into(out.storage, work, axes, op, skip_nan, null)
    return out
}

#: Elements at or below which a whole-array sum, min or max of float32
#: values the device is not still producing runs on the CPU (`accel.reduce`).
#: The fold is one dispatch, and its answer is nearly always read straight
#: back, which costs the queue's round trip; 65536 floats is a few
#: microseconds through vDSP.
const _HOST_FOLD = 65536

#: `JAINUM_HOST_FOLD=0` keeps every fold on the GPU. Read once.
var _HOST_FOLDS = env_or("JAINUM_HOST_FOLD", "1") != "0"

#: Turn the CPU route for small folds on or off in-process, returning whether
#: it was on, so a test can reach the GPU fold at any size.
pub fn set_host_folds(on: bool) -> bool {
    let was = _HOST_FOLDS
    _HOST_FOLDS = on
    return was
}

#: Whether a plain reduction runs on the CPU: all of a contiguous float32
#: array, a sum, min or max, small, and no GPU work pending on it, the same
#: program-order test `matmul` routes by.
fn _host_folds(a: NDArray, axes: list[int], dtype: int, op: int, skip_nan: int, n: int) -> bool {
    if not _HOST_FOLDS or n > _HOST_FOLD or skip_nan != 0 { return false }
    if op != OP_SUM and op != OP_MIN and op != OP_MAX { return false }
    if a.dtype != FLOAT32 or dtype != FLOAT32 or axes.len() != a.ndim() { return false }
    if not is_contiguous(a.shape, a.strides, 1) or not accel.available() { return false }
    return not accel.pending(a.storage)
}

#: Total along `axis`, or over everything when it is null.
#:
#: The accumulator is `dtype` if named, `INT64` for any integer or boolean
#: input, and the input's dtype otherwise — numpy's rule, which is why summing
#: a `BOOL` array counts rather than saturating at one.
pub fn sum(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    return _reduce(a, axis, keepdims, dtype, _sum_dtype(a.dtype, dtype), OP_SUM, 0, "sum")
}

#: Product along `axis`.
pub fn prod(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    return _reduce(a, axis, keepdims, dtype, _sum_dtype(a.dtype, dtype), OP_PROD, 0, "prod")
}

#: Smallest value along `axis`. NaN propagates, as numpy's does; `nanmin`
#: is the one that steps over it.
pub fn amin(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    return _reduce(a, axis, keepdims, dtype, if dtype >= 0 {
        dtype
    } else {
        a.dtype
    }, OP_MIN, 0, "min")
}

#: Largest value along `axis`.
pub fn amax(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    return _reduce(a, axis, keepdims, dtype, if dtype >= 0 {
        dtype
    } else {
        a.dtype
    }, OP_MAX, 0, "max")
}

#: `amin` under numpy's other name.
pub fn min(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    return amin(a, axis, keepdims, dtype)
}

#: `amax` under numpy's other name.
pub fn max(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    return amax(a, axis, keepdims, dtype)
}

#: Whether any element along `axis` is non-zero. NaN counts as true, as it
#: does in numpy.
pub fn any(a: NDArray, axis: any = null, keepdims: bool = false) -> NDArray {
    return _reduce(a, axis, keepdims, -1, BOOL, OP_ANY, 0, "any")
}

#: Whether every element along `axis` is non-zero.
pub fn all(a: NDArray, axis: any = null, keepdims: bool = false) -> NDArray {
    return _reduce(a, axis, keepdims, -1, BOOL, OP_ALL, 0, "all")
}

#: How many elements along `axis` are non-zero.
pub fn count_nonzero(a: NDArray, axis: any = null, keepdims: bool = false) -> NDArray {
    return _reduce(a, axis, keepdims, -1, INT64, OP_NONZERO, 0, "count_nonzero")
}

#: Largest minus smallest along `axis` — numpy's peak to peak.
pub fn ptp(a: NDArray, axis: any = null, keepdims: bool = false) -> NDArray {
    let high = amax(a, axis, keepdims)
    let low = amin(a, axis, keepdims)
    defer { high.free() }
    defer { low.free() }
    return binary_arith(high, low, OP_SUB)
}

#: Arithmetic mean along `axis`, always in a float dtype.
pub fn mean(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    let target = _float_dtype(a.dtype, dtype)
    let total = _reduce(a, axis, keepdims, dtype, target, OP_SUM, 0, "mean")
    defer { total.free() }
    let n = _reduced_count(a.shape, _axes_of(axis, a.ndim()))
    #: An empty mean is 0/0, which numpy also answers with NaN.
    return binary_arith(total, float(n), OP_DIV)
}

#: Total along `axis` with the NaNs read as zero. An all-NaN slice therefore
#: totals zero, which is what numpy answers too.
pub fn nansum(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    return _reduce(a, axis, keepdims, dtype, _sum_dtype(a.dtype, dtype), OP_SUM, 1, "nansum")
}

#: Smallest non-NaN value along `axis`, and NaN where a slice held nothing
#: else. That falls out of the identity rather than costing a counting pass:
#: the fold starts at NaN and the combine prefers a real operand.
pub fn nanmin(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    return _reduce(a, axis, keepdims, dtype, if dtype >= 0 {
        dtype
    } else {
        a.dtype
    }, OP_MIN, 1, "nanmin")
}

#: Largest non-NaN value along `axis`, NaN for an all-NaN slice.
pub fn nanmax(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    return _reduce(a, axis, keepdims, dtype, if dtype >= 0 {
        dtype
    } else {
        a.dtype
    }, OP_MAX, 1, "nanmax")
}

#: How many elements along `axis` are not NaN — the divisor the nan-aware
#: averages need, and useful on its own.
fn _nan_count(a: NDArray, axis: any, keepdims: bool) -> NDArray {
    return _reduce(a, axis, keepdims, -1, FLOAT32, OP_FINITE, 0, "nanmean")
}

#: Mean of the non-NaN elements along `axis`. An all-NaN slice divides zero by
#: zero and comes back NaN, as numpy's does.
pub fn nanmean(a: NDArray, axis: any = null, keepdims: bool = false, dtype: int = -1) -> NDArray {
    let total = nansum(a, axis, keepdims, _float_dtype(a.dtype, dtype))
    let tally = _nan_count(a, axis, keepdims)
    defer { total.free() }
    defer { tally.free() }
    return binary_arith(total, tally, OP_DIV)
}

#: The shared body of `variance` and `nanvar`.
#:
#: Two passes over the data: the mean, then the total squared deviation from
#: it. The one-pass `E[x^2] - E[x]^2` needs a single read but loses every
#: significant digit once the mean dwarfs the spread, and can answer with a
#: negative variance; the second read is the cheaper mistake.
fn _variance(
    a: NDArray,
    axis: any,
    keepdims: bool,
    dtype: int,
    ddof: int,
    skip_nan: int,
    what: str
) -> NDArray {
    require_real(a, what)
    let axes = _axes_of(axis, a.ndim())
    let target = _float_dtype(a.dtype, dtype)
    #: `keepdims` on the centre so its storage is exactly one float per
    #: segment, in segment order, which is what the kernel indexes it as.
    let centre = if skip_nan != 0 {
        nanmean(a, axis, true, dtype)
    } else {
        mean(a, axis, true, dtype)
    }
    defer { centre.free() }

    let out = NDArray(_result_shape(a.shape, axes, keepdims), target)
    if out.size() == 0 { return out }
    let n = _reduced_count(a.shape, axes)
    if n == 0 {
        fill(out, math.NAN)
        return out
    }
    let work = _as_accumulator(a, dtype)
    defer { if not work == a { work.free() } }
    _fold_into(out.storage, work, axes, OP_CENTERED, skip_nan, centre.storage)

    if skip_nan == 0 {
        let divisor = float(n - ddof)
        return binary_arith(out, divisor, OP_DIV)
    }
    let tally = _nan_count(a, axis, keepdims)
    defer { tally.free() }
    let divisor = binary_arith(tally, float(ddof), OP_SUB)
    defer { divisor.free() }
    return binary_arith(out, divisor, OP_DIV)
}

#: Variance along `axis`, dividing by `n - ddof`.
#:
#: Spelled `variance` and not `var`, which numpy uses: `var` is this
#: language's keyword for a mutable binding and cannot name a function.
#: `nanvar` keeps numpy's name because that one parses.
pub fn variance(
    a: NDArray,
    axis: any = null,
    keepdims: bool = false,
    dtype: int = -1,
    ddof: int = 0
) -> NDArray {
    return _variance(a, axis, keepdims, dtype, ddof, 0, "var")
}

#: Variance of the non-NaN elements, dividing by their count less `ddof`.
pub fn nanvar(
    a: NDArray,
    axis: any = null,
    keepdims: bool = false,
    dtype: int = -1,
    ddof: int = 0
) -> NDArray {
    return _variance(a, axis, keepdims, dtype, ddof, 1, "nanvar")
}

fn _root_in_place(a: NDArray) -> NDArray {
    let count = a.size()
    if count == 0 { return a }
    kernel_of(SOURCE, "nr_root").dispatch_async([a.storage], count, [count])
    return a
}

#: Standard deviation along `axis` — the root of `variance`, taken in place so
#: the square roots cost one pass over the outputs and no second allocation.
pub fn std(
    a: NDArray,
    axis: any = null,
    keepdims: bool = false,
    dtype: int = -1,
    ddof: int = 0
) -> NDArray {
    return _root_in_place(variance(a, axis, keepdims, dtype, ddof))
}

#: Standard deviation of the non-NaN elements.
pub fn nanstd(
    a: NDArray,
    axis: any = null,
    keepdims: bool = false,
    dtype: int = -1,
    ddof: int = 0
) -> NDArray {
    return _root_in_place(nanvar(a, axis, keepdims, dtype, ddof))
}

#: Index of the extreme element along `axis`, ties going to the lowest index.
#:
#: With several axes, or with none named, the index is into the C-order
#: flattening of the reduced block — which for a single axis is just the
#: position along it, and for `axis = null` is the flat index numpy returns.
fn _argfold(
    a: NDArray,
    axis: any,
    keepdims: bool,
    smallest: int,
    skip_nan: int,
    what: str
) -> NDArray {
    require_real(a, what)
    let axes = _axes_of(axis, a.ndim())
    let out = NDArray(_result_shape(a.shape, axes, keepdims), INT64)
    if out.size() == 0 { return out }
    let n = _reduced_count(a.shape, axes)
    if n == 0 { throw ValueError(f"{what} of a zero-size axis has no answer") }

    let plan = _plan(a, axes, false, false)
    defer { plan.meta.free() }
    let values = Buffer(plan.segments * plan.chunks)
    defer { values.free() }
    let scalars = [
        plan.segments,
        plan.n,
        smallest,
        skip_nan,
        plan.flags,
        a.offset,
        plan.per,
        plan.chunks,
        plan.width,
    ]
    if plan.chunks == 1 {
        kernel_of(SOURCE, "nr_arg").dispatch_async(
            [out.storage, values, a.storage, plan.meta],
            plan.groups() * GROUP,
            scalars,
            GROUP
        )
        return out
    }
    let spots = Buffer(plan.segments * plan.chunks)
    defer { spots.free() }
    kernel_of(SOURCE, "nr_arg").dispatch_async(
        [spots, values, a.storage, plan.meta],
        plan.groups() * GROUP,
        scalars,
        GROUP
    )
    kernel_of(SOURCE, "nr_arg_finish").dispatch_async(
        [out.storage, spots, values],
        plan.segments,
        [plan.segments, plan.chunks]
    )
    return out
}

#: Index of the smallest element along `axis`. A NaN anywhere in the slice
#: wins, and the answer is the first of them, which is numpy's rule.
pub fn argmin(a: NDArray, axis: any = null, keepdims: bool = false) -> NDArray {
    return _argfold(a, axis, keepdims, 1, 0, "argmin")
}

#: Index of the largest element along `axis`.
pub fn argmax(a: NDArray, axis: any = null, keepdims: bool = false) -> NDArray {
    return _argfold(a, axis, keepdims, 0, 0, "argmax")
}

#: Index of the smallest non-NaN element along `axis`.
#:
#: An all-NaN slice answers -1 rather than raising the way numpy does: knowing
#: the slice was empty means reading the result back, and a synchronise inside
#: a reduction is a price every well-formed call would pay for the one that
#: is not. Callers that owe numpy's `ValueError` test for -1.
pub fn nanargmin(a: NDArray, axis: any = null, keepdims: bool = false) -> NDArray {
    return _argfold(a, axis, keepdims, 1, 1, "nanargmin")
}

#: Index of the largest non-NaN element along `axis`, -1 for an all-NaN slice.
pub fn nanargmax(a: NDArray, axis: any = null, keepdims: bool = false) -> NDArray {
    return _argfold(a, axis, keepdims, 0, 1, "nanargmax")
}

#: Total of a diagonal — `sum` over the axis `diagonal_view` appends.
#:
#: The diagonal is a view whose stride is the sum of the two axes it replaces,
#: so this reads the original allocation and copies nothing.
pub fn trace(
    a: NDArray,
    offset: int = 0,
    axis1: int = 0,
    axis2: int = 1,
    dtype: int = -1
) -> NDArray {
    let line = diagonal_view(a, offset, axis1, axis2)
    return sum(line, -1, false, dtype)
}

#: A cumulative pass along one axis, written through a fresh contiguous copy
#: of the input's shape.
fn _scan(a: NDArray, axis: any, dtype: int, op: int, what: str) -> NDArray {
    require_real(a, what)
    #: `axis = null` scans the flattening, and numpy's answer is 1-d. The
    #: source has to be dense for that view to exist.
    var source = a
    #: The array holding the allocation, which is not `source` once the
    #: flattening replaces it with a view: a view's `free` leaves its parent
    #: alone, so freeing one here would release nothing and lose the copy.
    var backing = a
    var owned = false
    var at = 0
    if axis is null {
        backing = a.contiguous()
        owned = not backing == a
        source = backing.view([backing.size()], [backing.lanes()], backing.offset)
    } else {
        at = normalize_axis(if axis is int { axis } else { _axes_of(axis, a.ndim())[0] }, a.ndim())
    }
    defer { if owned { backing.free() } }

    let target = if dtype >= 0 { dtype } else { _sum_dtype(source.dtype, -1) }
    let want = if op == OP_SUM or op == OP_PROD { target } else { source.dtype }
    let out = NDArray(source.shape, want)
    let n = source.shape[at]
    let segments = if n == 0 { 0 } else { source.size() // n }
    if segments == 0 or n == 0 { return out }

    var rank = 0
    var extents: list[float] = []
    var src_strides: list[float] = []
    var dst_strides: list[float] = []
    for axis_at in 0..source.ndim() {
        if axis_at == at { continue }
        rank += 1
        extents.push(float(source.shape[axis_at]))
        src_strides.push(float(source.strides[axis_at]))
        dst_strides.push(float(out.strides[axis_at]))
    }
    var values = [float(rank), float(source.strides[at]), float(out.strides[at])]
    for value in extents { values.push(value) }
    for value in src_strides { values.push(value) }
    for value in dst_strides { values.push(value) }
    let meta = Buffer(values.len())
    defer { meta.free() }
    meta.upload(values)

    #: One group a segment here, so the group count is the segment count.
    var chunks = _chunks_for(segments, n, _CHUNK_FLOOR)
    var per = n
    if chunks > 1 {
        per = (n + chunks - 1) // chunks
        chunks = (n + per - 1) // per
    }
    let dense_rows = at == source.ndim() - 1 and source.is_contiguous()
    let each = (n + GROUP - 1) // GROUP
    let held = n % 4 == 0 and source.offset % 4 == 0 and (each == 4 or each == 8 or each == 16)
    #: The staged tile pays a pass through threadgroup memory both ways, and
    #: with runs of five slots or fewer that costs more than the chunk kernel's
    #: strided walk: 8000 rows of 257 to 1100 ran 1.2-2.3x slower on it. From
    #: runs of six it wins, 1.16x at 1500 and 2.8x at 4095.
    let staged = each >= _SCAN_TILE_RUN
    if _ROW_SCAN and chunks == 1 and n <= _SCAN_ROW_MAX and dense_rows and (held or staged) {
        let entry = if held { f"nr_scan_held{each}" } else { "nr_scan_rows" }
        kernel_of(SOURCE, entry).dispatch_async(
            [out.storage, source.storage],
            segments * GROUP,
            [n, op, source.offset],
            GROUP
        )
        return out
    }
    let partials = Buffer(segments * chunks)
    defer { partials.free() }
    kernel_of(SOURCE, "nr_scan_chunk").dispatch_async(
        [out.storage, source.storage, meta, partials],
        segments * chunks * GROUP,
        [segments, n, op, per, chunks, source.offset],
        GROUP
    )
    if chunks == 1 { return out }
    kernel_of(SOURCE, "nr_scan_bases").dispatch_async(
        [partials],
        segments * GROUP,
        [chunks, op],
        GROUP
    )
    kernel_of(SOURCE, "nr_scan_apply").dispatch_async(
        [out.storage, meta, partials],
        segments * n,
        [segments, n, op, per, chunks]
    )
    return out
}

#: Running total along `axis`, or along the flattening when it is null.
#:
#: Three dispatches and not a host loop: each group scans its own chunk, one
#: group a segment scans the chunk totals, and a third pass folds those bases
#: back in — the shape `array.jai`'s compaction scan uses, with the combine
#: left open so `cumprod`, `cummax` and `cummin` are the same code.
pub fn cumsum(a: NDArray, axis: any = null, dtype: int = -1) -> NDArray {
    return _scan(a, axis, dtype, OP_SUM, "cumsum")
}

#: Running product along `axis`.
pub fn cumprod(a: NDArray, axis: any = null, dtype: int = -1) -> NDArray {
    return _scan(a, axis, dtype, OP_PROD, "cumprod")
}

#: Running maximum along `axis`. numpy spells this `maximum.accumulate`.
pub fn cummax(a: NDArray, axis: any = null) -> NDArray {
    return _scan(a, axis, -1, OP_MAX, "cummax")
}

#: Running minimum along `axis`.
pub fn cummin(a: NDArray, axis: any = null) -> NDArray {
    return _scan(a, axis, -1, OP_MIN, "cummin")
}

#: The elementwise agreement `allclose` and `array_equal` reduce.
fn _agreement(
    a: NDArray,
    b: NDArray,
    exact: int,
    rtol: float,
    atol: float,
    equal_nan: bool
) -> NDArray {
    require_real(a, "allclose")
    require_real(b, "allclose")
    let out = NDArray(broadcast_shapes(a.shape, b.shape), BOOL)
    let count = out.size()
    if count == 0 { return out }
    let left = a.broadcast_to(out.shape)
    let right = b.broadcast_to(out.shape)
    let meta = layout_buffer([out, left, right])
    defer { meta.free() }
    kernel_of(SOURCE, "nr_close").dispatch_async([out.storage, left.storage, right.storage, meta], count, [count, exact, f32_bits(rtol), f32_bits(atol), if equal_nan {
        1
    } else {
        0
    }])
    return out
}

#: Whether every element folds to true. The one synchronise these predicates
#: owe: a `bool` is a host value and there is no way to have one without
#: reading the device.
fn _every(mask: NDArray) -> bool {
    let folded = all(mask)
    defer { folded.free() }
    return folded.item() != 0.0
}

#: Whether `a` and `b` agree everywhere to within `atol + rtol * |b|`.
#:
#: Asymmetric in `a` and `b`, as numpy's is. Infinities have to match sign for
#: sign — the tolerance test on two of them is `|inf - inf|`, which is NaN and
#: would call every pair of infinities far apart.
pub fn allclose(
    a: NDArray,
    b: NDArray,
    rtol: float = 1.0e-5,
    atol: float = 1.0e-8,
    equal_nan: bool = false
) -> bool {
    let mask = _agreement(a, b, 0, rtol, atol, equal_nan)
    defer { mask.free() }
    return _every(mask)
}

#: Whether `a` and `b` have the same shape and the same values.
#:
#: A shape mismatch is false rather than an error, which is what makes this
#: usable as a guard. `equal_nan` reads NaN as equal to NaN, which no
#: comparison does on its own.
pub fn array_equal(a: NDArray, b: NDArray, equal_nan: bool = false) -> bool {
    if a.shape != b.shape { return false }
    if a.size() == 0 { return true }
    let mask = _agreement(a, b, 1, 0.0, 0.0, equal_nan)
    defer { mask.free() }
    return _every(mask)
}
