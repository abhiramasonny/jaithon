#: Half-precision matrix products: float16 or bfloat16 operands, float32
#: accumulation and a float32 result. Storage stays float32: each operand is
#: rounded into a scratch copy by one cast pass, and Metal's tensor `matmul2d`
#: multiplies the copies. Only reached when a caller asks for a precision.
import std.gpu as gpu
from std.gpu import Buffer, Kernel

#: The precisions a product can be asked for.
#:
#: `FP16` keeps 11 bits of each operand and fails past 65504; `BF16` keeps 8
#: bits and the whole float32 range. Both accumulate in float32.
pub let FP32 = "fp32"
pub let FP16 = "fp16"
pub let BF16 = "bf16"

#: Raise `ValueError` unless `precision` names one of the three.
pub fn check_precision(precision: str) -> void {
    if precision != FP32 and precision != FP16 and precision != BF16 {
        throw ValueError(f"precision must be \"fp32\", \"fp16\" or \"bf16\", got \"{precision}\"")
    }
}

#: The Metal element type a precision stores its operand copies in.
pub fn element_of(precision: str) -> str {
    return if precision == BF16 { "bfloat" } else { "half" }
}

let PRELUDE = """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

let CAST = """
kernel void NAME(device const float* src [[buffer(0)]],
                 device _ET_* dst [[buffer(1)]],
                 constant uint& count [[buffer(2)]],
                 uint id [[thread_position_in_grid]]) {
    const uint base = id * 4u;
    for (uint i = base; i < min(base + 4u, count); ++i) dst[i] = _ET_(src[i]);
}
"""

let MATMUL = """
kernel void NAME(device _ET_* a [[buffer(0)]],
                 device _ET_* b [[buffer(1)]],
                 device float* output [[buffer(2)]],
                 constant uint& rows [[buffer(3)]],
                 constant uint& inner [[buffer(4)]],
                 constant uint& columns [[buffer(5)]],
                 constant uint& stride_a [[buffer(6)]],
                 constant uint& stride_b [[buffer(7)]],
                 constant uint& stride_out [[buffer(8)]],
                 constant uint& lda [[buffer(9)]],
                 constant uint& ldb [[buffer(10)]],
                 constant uint& ldc [[buffer(11)]],
                 uint wid [[threadgroup_position_in_grid]]) {
    constexpr bool TA = _TA_;
    constexpr bool TB = _TB_;
    constexpr int BM = _BM_;
    constexpr int BN = _BN_;
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), TA, TB, false);
    matmul2d<desc, execution_simdgroups<_SG_>> op;
    const uint groups_x = (columns + BN - 1u) / BN;
    const uint tiles = groups_x * ((rows + BM - 1u) / BM);
    const uint item = wid / tiles;
    const uint tile = wid - item * tiles;
    const int tm = int(tile / groups_x) * BM;
    const int tn = int(tile % groups_x) * BN;
    const int m = int(rows);
    const int k = int(inner);
    const int n = int(columns);
    tensor<device _ET_, dextents<int32_t, 2>, tensor_inline> A(
        a + item * stride_a,
        TA ? dextents<int32_t, 2>(m, k) : dextents<int32_t, 2>(k, m),
        array<int32_t, 2>{1, int(lda)});
    tensor<device _ET_, dextents<int32_t, 2>, tensor_inline> B(
        b + item * stride_b,
        TB ? dextents<int32_t, 2>(k, n) : dextents<int32_t, 2>(n, k),
        array<int32_t, 2>{1, int(ldb)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(
        output + item * stride_out, dextents<int32_t, 2>(n, m), array<int32_t, 2>{1, int(ldc)});
    auto tA = TA ? A.slice(tm, 0) : A.slice(0, tm);
    auto tB = TB ? B.slice(0, tn) : B.slice(tn, 0);
    auto tC = C.slice(tn, tm);
    op.run(tA, tB, tC);
}
"""

#: A tile shape the tensor kernel is built for: rows and columns of the
#: output a threadgroup owns, and the simdgroups that share it.
pub class Tile {
    pub let rows: int
    pub let columns: int
    pub let simdgroups: int

    pub fn init(self, rows: int, columns: int, simdgroups: int) {
        self.rows = rows
        self.columns = columns
        self.simdgroups = simdgroups
    }

    #: Threads in a threadgroup.
    pub fn group_size(self) -> int { return self.simdgroups * 32 }

    #: Output tiles one matrix of this shape is cut into.
    pub fn count(self, rows: int, columns: int) -> int {
        return (rows + self.rows - 1) // self.rows * ((columns + self.columns - 1) // self.columns)
    }
}

pub let WIDE_TILE = Tile(64, 128, 4)
pub let NARROW_TILE = Tile(64, 64, 4)

let WIDE_MIN_TILES = 256

#: The tile a product of this shape runs on: the wider one once it alone
#: makes enough threadgroups to fill the device.
pub fn tile_for(rows: int, columns: int, batch: int = 1) -> Tile {
    if columns > NARROW_TILE.columns and WIDE_TILE.count(rows, columns) * batch >= WIDE_MIN_TILES {
        return WIDE_TILE
    }
    return NARROW_TILE
}

fn flag(value: bool) -> str { return if value { "true" } else { "false" } }

fn entry_name(element: str, trans_a: bool, trans_b: bool, tile: Tile) -> str {
    let ta = if trans_a { "t" } else { "n" }
    let tb = if trans_b { "t" } else { "n" }
    return f"tensor_mm_{element}_{ta}{tb}_{tile.rows}x{tile.columns}"
}

#: The source one tensor kernel compiles from, alone, so that only the
#: variants a program uses pay the compiler.
pub fn matmul_source(element: str, trans_a: bool, trans_b: bool, tile: Tile) -> str {
    var text = MATMUL.replace("NAME", entry_name(element, trans_a, trans_b, tile))
    text = text.replace("_ET_", element).replace("_TA_", flag(trans_a))
    text = text.replace("_TB_", flag(trans_b))
    text = text.replace("_BM_", f"{tile.rows}").replace("_BN_", f"{tile.columns}")
    return PRELUDE + text.replace("_SG_", f"{tile.simdgroups}")
}

fn cast_source(element: str) -> str {
    return PRELUDE + CAST.replace("NAME", f"to_{element}").replace("_ET_", element)
}

var _kernels: dict[str, Kernel] = {}

fn matmul_kernel(element: str, trans_a: bool, trans_b: bool, tile: Tile) -> Kernel {
    let name = entry_name(element, trans_a, trans_b, tile)
    let existing = _kernels.get(name, null)
    if existing is not null { return existing }
    let kernel = Kernel.compile(matmul_source(element, trans_a, trans_b, tile), name)
    _kernels[name] = kernel
    return kernel
}

fn cast_kernel(element: str) -> Kernel {
    let name = f"to_{element}"
    let existing = _kernels.get(name, null)
    if existing is not null { return existing }
    let kernel = Kernel.compile(cast_source(element), name)
    _kernels[name] = kernel
    return kernel
}

var _supported: dict[str, bool] = {}

#: Whether this device compiles the tensor kernels for `precision`. Checked
#: once per precision by building the plainest variant; where Metal has no
#: tensor operations the answer is no and the product stays in float32.
pub fn supported(precision: str = FP16) -> bool {
    let element = element_of(precision)
    let known = _supported.get(element, null)
    if known is not null { return known }
    var works = false
    if gpu.is_available() {
        try {
            matmul_kernel(element, false, false, NARROW_TILE)
            cast_kernel(element)
            works = true
        } catch _error: Error {
            works = false
        }
    }
    _supported[element] = works
    return works
}

let MIN_WORK = 2097152
let MIN_TILES = 16

#: Whether a product asked for in `precision` runs in it.
#:
#: The precision is a permission, not an order. Float32 is as fast or faster,
#: and is kept, below about 128 cubed; with too few output tiles to occupy the
#: device (a deep product with a small output, which the float32 planner
#: splits along K); and with an output under 64 wide either way, which is
#: bound by reading the operands and pays for the cast without gaining on it.
pub fn takes(rows: int, inner: int, columns: int, batch: int, precision: str) -> bool {
    if precision == FP32 or inner <= 0 { return false }
    if rows < NARROW_TILE.rows or columns < NARROW_TILE.columns { return false }
    if rows * inner * columns * batch < MIN_WORK { return false }
    if NARROW_TILE.count(rows, columns) * batch < MIN_TILES { return false }
    return supported(precision)
}

var _forward = FP32
var _backward: str? = null
var _scaled_depth = 0

#: Set the precision products run in when their caller names none: `forward`
#: everywhere except inside a backward pass, where `backward` applies. A null
#: `backward` is float32, except inside a loss-scaled backward pass
#: (`LossScaler.backward`) or while a `LossScaler` is live, where it follows
#: `forward`.
#:
#: This is the one precision switch. The compiled and fused training steps
#: and the native convolution and attention graphs narrow to `forward` too;
#: those differentiate their own casts, so their gradients are in `forward`
#: whatever `backward` says; `Sequential` scales the loss of the compiled one.
pub fn set_default_precision(forward: str, backward: str? = null) -> void {
    check_precision(forward)
    if backward is not null { check_precision(backward) }
    _forward = forward
    _backward = backward
    gpu.set_mixed_precision(forward == FP16)
}

#: The precision a product with no precision of its own runs in.
pub fn default_precision(backward: bool = false) -> str {
    if not backward { return _forward }
    let chosen = _backward
    if chosen is not null { return chosen }
    return if _scaled_depth > 0 or _live_scalers > 0 { _forward } else { FP32 }
}

var _live_scalers = 0

#: Count a loss scaler in or out. While one is live a null backward precision
#: follows `forward` at forward time too, for ops that choose their gradient
#: path when they record.
pub fn note_scaler(live: bool) -> void {
    _live_scalers = max(0, _live_scalers + (if live { 1 } else { -1 }))
}

#: Mark the start and end of a backward pass whose loss was scaled.
pub fn enter_scaled_backward() -> void { _scaled_depth += 1 }

pub fn leave_scaled_backward() -> void { _scaled_depth = max(0, _scaled_depth - 1) }

#: The precision graph-built training steps narrow their products to.
pub fn graph_precision() -> str { return _forward }

#: The cast code `graph_cast` takes for `precision`: 0 float32, 1 float16,
#: 2 bfloat16.
pub fn graph_cast_code(precision: str) -> int {
    if precision == FP16 { return 1 }
    if precision == BF16 { return 2 }
    return 0
}

#: The name `planned_backend` reports for a product that runs here.
pub fn backend_name(precision: str) -> str {
    return if precision == BF16 { "tensorbf16:1" } else { "tensor16:1" }
}

# Reused across calls: the queue is serial, so a later cast runs after every product that read the copy.
var _scratch: list[Buffer?] = [null, null]
var _scratch_slots: list[int] = [0, 0]

fn scratch(index: int, values: int) -> Buffer {
    let slots = (values + 1) // 2
    let existing = _scratch[index]
    if existing is not null and _scratch_slots[index] >= slots { return existing }
    if existing is not null { existing.free() }
    let grown = Buffer(slots)
    _scratch[index] = grown
    _scratch_slots[index] = slots
    return grown
}

fn cast_into(source: Buffer, values: int, element: str, index: int) -> Buffer {
    let copy = scratch(index, values)
    cast_kernel(element).dispatch_async([source, copy], (values + 3) // 4, [values])
    return copy
}

#: Queue `batch` products of `rows x inner` by `inner x columns` in
#: `precision`, each matrix `stride_*` float elements after the last, into a
#: float32 `output`. The caller has checked `supported()`.
pub fn encode(
    a: Buffer,
    b: Buffer,
    output: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool,
    precision: str,
    batch: int = 1,
    stride_a: int = 0,
    stride_b: int = 0,
    stride_out: int = 0,
    tile: Tile? = null
) -> void {
    let element = element_of(precision)
    let a_values = (batch - 1) * stride_a + rows * inner
    let b_values = (batch - 1) * stride_b + inner * columns
    let left = cast_into(a, a_values, element, 0)
    let shared = a.handle_of() == b.handle_of() and a_values == b_values
    let right = if shared { left } else { cast_into(b, b_values, element, 1) }
    encode_narrowed(
        left,
        right,
        output,
        rows,
        inner,
        columns,
        trans_a,
        trans_b,
        element,
        batch: batch,
        stride_a: stride_a,
        stride_b: stride_b,
        stride_out: stride_out,
        tile: tile
    )
}

#: Queue the product of operands already narrowed to `element` ("half" or
#: "bfloat"; see `narrow`). `lda`, `ldb` and `ldc` are each matrix's row
#: stride in elements, 0 for packed rows; the batch strides count elements too.
pub fn encode_narrowed(
    a: Buffer,
    b: Buffer,
    output: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool,
    element: str,
    batch: int = 1,
    stride_a: int = 0,
    stride_b: int = 0,
    stride_out: int = 0,
    lda: int = 0,
    ldb: int = 0,
    ldc: int = 0,
    tile: Tile? = null
) -> void {
    let packed_a = if trans_a { rows } else { inner }
    let packed_b = if trans_b { inner } else { columns }
    let chosen = tile ?? tile_for(rows, columns, batch)
    let groups = chosen.count(rows, columns) * batch
    matmul_kernel(element, trans_a, trans_b, chosen).dispatch_async([a, b, output], groups * chosen.group_size(), [rows, inner, columns, stride_a, stride_b, stride_out, if lda > 0 {
        lda
    } else {
        packed_a
    }, if ldb > 0 {
        ldb
    } else {
        packed_b
    }, if ldc > 0 {
        ldc
    } else {
        columns
    }], group_size: chosen.group_size())
}

#: `values` floats of `source` rounded to `element`, written into `into` or
#: else into a new buffer the caller frees.
pub fn narrow(source: Buffer, values: int, element: str, into: Buffer? = null) -> Buffer {
    let copy = into ?? Buffer((values + 1) // 2)
    cast_kernel(element).dispatch_async([source, copy], (values + 3) // 4, [values])
    return copy
}
