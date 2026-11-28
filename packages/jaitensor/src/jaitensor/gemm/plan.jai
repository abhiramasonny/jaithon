#: Tile plans for `jaitensor.gemm`: the candidates, the static rule and the tuning constants.
import std.gpu as gpu
from std.device import HOST_ASSUMED_FLOPS, HOST_ASSUMED_BYTES_PER_SECOND, HOST_CALL_SECONDS
from std.device import HOST_CURVE_SECONDS, GPU_DISPATCH_SECONDS, GPU_ROUND_TRIP_SECONDS
from std.device import HOST_MAX_CHAIN_SECONDS, estimated_host_seconds, estimated_queued_seconds
from std.os import env_or
from .source import Config, CONFIGS

pub let _PAD = env_or("JAITENSOR_GEMM_PAD", "1") != "0"
pub let _STATIC_DIRECT = env_or("JAITENSOR_GEMM_STATIC_DIRECT", "1") != "0"
pub let _DEEP_SPLITS = env_or("JAITENSOR_GEMM_DEEP_SPLITS", "1") != "0"
pub let _THIN = env_or("JAITENSOR_GEMM_THIN", "1") != "0"

let SPLIT_CANDIDATES = [1, 2, 4, 8, 16]

#: Splits past sixteen, for a product whose output is so small that sixteen
#: slices of it still leave the device mostly idle.
#:
#: A tall-skinny product -- a gram `X^T X` over 100k samples of 50 features, or
#: `X^T y` -- has four or two output tiles and a hundred thousand steps of K.
#: Sixteen splits was the ceiling, and the tuner sat on it: 3.7 ms for X^T X
#: where 64 splits gives 1.5, and 3.5 ms for X^T y where 256 gives 1.1. The
#: best count differs between the two, so these are candidates and not a rule.
#: Offered only when sixteen splits of the configuration's tiles stay under
#: `TARGET_GROUPS`; anywhere else they would only multiply the partials.
let DEEP_SPLITS = [32, 64, 128, 256]

#: Fewest output tiles a configuration may produce before a smaller tile wins.
pub let MIN_TILES = 16

#: Threadgroups a split is allowed to grow the dispatch to.
pub let TARGET_GROUPS = 256

#: Products smaller than this take the static plan; measuring costs more than
#: the whole multiplication and the timings would be noise anyway.
pub let TUNE_MIN_WORK = 4194304

#: Multiply-adds above which the static plan is MPSGraph. Past about this size
#: the graph's thirty-odd microseconds of host encode are lost in the product,
#: and every tuned plan cache on record chose it from here up.
pub let MPS_STATIC_WORK = 268435456

#: Fewest steps of K a product needs before `deep_product` will call it deep.
let DEEP_MIN_INNER = 16384

#: Fewest steps of K each split of a static plan keeps; see `filling_splits`.
let STATIC_SPLIT_DEPTH = 256

#: The same floor for a staged static plan. Staged kernels run where no direct
#: tile divides the shape, and there the split is what fills the device: 300
#: cubed ran at 270 GFLOPS unsplit on `gemm64x32` and 625 split four ways,
#: 75 steps of K each.
pub let STAGED_SPLIT_DEPTH = 64

#: Multiply-adds per element the padded copies move, above which a large
#: product that MPS can only read through zero-padded copies still goes to the
#: graph statically. A copy of the big operand is a full pass over it, and on a
#: tall-skinny output that is most of what the product costs: 500000x130x10
#: (9 multiply-adds per copied element) ran 29.5 ms padded on the graph against
#: 24.9 on `gemm64x32`, where 100000x50x128 (123) ran 0.97 padded against 1.5.
pub let PAD_MPS_RATIO = 32

#: The rate and per-call cost that estimate assumes. Deliberately slower than
#: the device usually runs, so a heavy shape crosses the line within the first
#: few hundred calls of a warm-up rather than in the middle of a timed loop.
let TUNE_ASSUMED_FLOPS = 2.0e12
let TUNE_ASSUMED_CALL_SECONDS = 0.00002

#: And the rate it assumes operands move at, for a product that is bound by
#: memory rather than arithmetic: a 100000x50x1 product does a millionth of
#: the arithmetic of a 1024-cubed one and still reads 20 MB.
let TUNE_ASSUMED_BYTES_PER_SECOND = 2.0e11

#: The arithmetic rate assumed instead where the static plan is a staged
#: kernel, which is where the static plan is furthest behind a tuned one: the
#: staged kernels ran ragged shapes at 0.1-0.9 TFLOPS, where the graph ran
#: 100x4096x300 at 1.7 and 2000x20x2000 at 1.1. Charged at 2 TFLOPS, those
#: buckets needed over a thousand calls -- half a second of real work, more
#: than a short program does -- before they were tuned at all.
let TUNE_ASSUMED_STAGED_FLOPS = 5.0e11

#: How one shape is routed: a tile configuration and a K split, or MPSGraph.
pub class Plan {
    #: `"mpsgraph"` or the kernel entry point that runs the product.
    pub let backend: str
    #: Index into the built-in tile configurations, or -1 for MPSGraph.
    pub let config: int
    #: Number of independent K ranges the product is broken into.
    pub let splits: int

    pub fn init(self, backend: str, config: int, splits: int) {
        self.backend = backend
        self.config = config
        self.splits = splits
    }

    #: Stable text form, also what the on-disk cache stores.
    pub fn to_str(self) -> str { return f"{self.backend}:{self.splits}" }
}

pub let MPS_PLAN = Plan("mpsgraph", -1, 1)

#: `MPSMatrixMultiplication` was tried alongside this and taken out again.
#:
#: It is the same arithmetic on the same device and lands within a few percent
#: either way -- 6% ahead at 1024x3072x768, 7% behind at 512x8192x8192 -- so as
#: a fourth candidate it should have been free money on the shapes it wins.
#: It was not: adding it took the whole suite from 1.81x to 1.57x and vit-block
#: from 0.96x to 0.49x, on shapes where the tuner still chose the graph. One
#: more candidate is one more plan to time for every shape a model touches, and
#: the tuning costs more than the few percent is worth. A route has to earn
#: back what searching for it costs.

#: The same graph asked to run in half precision.
#:
#: Whether the conversion pays depends on the shape rather than on any rule
#: worth writing down: it costs a pass over A, over B, and twice over the
#: result, and it saves on the multiply. Both are timed and the winner kept.
let MPS16_PLAN = Plan("mpsgraph16", -2, 1)

#: Whether every matrix MPS would read has rows a multiple of sixteen bytes:
#: `a` and `b` as stored, and the result.
pub fn mps_aligned(rows: int, inner: int, columns: int, trans_a: bool, trans_b: bool) -> bool {
    let a_columns = if trans_a { rows } else { inner }
    let b_columns = if trans_b { inner } else { columns }
    return a_columns % 4 == 0 and b_columns % 4 == 0 and columns % 4 == 0
}

#: Whether the MPSGraph route can run this shape: natively when it is aligned,
#: and through a zero-padded copy otherwise (see `encode_mps`).
#:
#: Never for an empty inner axis: MPS refuses `k == 0` outright, and the
#: product is all zeros, which any kernel writes.
pub fn mps_possible(rows: int, inner: int, columns: int, trans_a: bool, trans_b: bool) -> bool {
    if inner <= 0 or not gpu.is_available() { return false }
    return _PAD or mps_aligned(rows, inner, columns, trans_a, trans_b)
}

#: Elements the padded MPS route copies for this shape: each operand that has
#: to be padded, and the padded result when it has to be cut back. Zero when
#: MPS reads the shape as stored. Mirrors `encode_mps`.
fn padded_elements(rows: int, inner: int, columns: int, trans_a: bool, trans_b: bool) -> int {
    if mps_aligned(rows, inner, columns, trans_a, trans_b) { return 0 }
    let padded_rows = if trans_a { round_up_4(rows) } else { rows }
    let padded_inner = if not trans_a or trans_b { round_up_4(inner) } else { inner }
    let padded_columns = round_up_4(columns)
    var copied = 0
    if padded_rows != rows or padded_inner != inner { copied += padded_rows * padded_inner }
    if padded_inner != inner or padded_columns != columns {
        copied += padded_inner * padded_columns
    }
    if padded_rows != rows or padded_columns != columns { copied += padded_rows * padded_columns }
    return copied
}

#: Whether the graph's own speed pays for the copies padding it would take.
fn padding_pays(rows: int, inner: int, columns: int, trans_a: bool, trans_b: bool) -> bool {
    return rows * inner * columns >=
        PAD_MPS_RATIO * padded_elements(rows, inner, columns, trans_a, trans_b)
}

pub fn tile_count(config: Config, rows: int, columns: int) -> int {
    let across = (columns + config.tile_columns - 1) // config.tile_columns
    let down = (rows + config.tile_rows - 1) // config.tile_rows
    return across * down
}

#: Steps of K one lane of a thin kernel is meant to take, and the most a
#: split of one may leave it before the static plan splits K.
pub let THIN_LANE_STEPS = 16
pub let THIN_SPLIT_DEPTH = 256

fn pow2_ceiling(extent: int) -> int {
    var power = 1
    while power < extent { power = power * 2 }
    return power
}

#: Multiply-adds below which any product no direct tile divides is a thin
#: kernel's, thin or not, and above which a thin product goes back to the
#: tile kernels statically.
#:
#: Small ragged products are latency, and the staged kernel has none to
#: spare: 33x64x64 ran 44 us staged against 6.5 on `thin_n`, 100 cubed 75
#: against 17. By 300 cubed the tile kernel's reuse wins (83 us split four
#: ways against 128). At the other end a thin output over a large operand
#: wants that reuse too: 500000x130x10 ran 4.2 ms on `gemm64x32` and 12.6 on
#: `thin_n`. The tuner still times the thin kernels on both.
pub let THIN_SMALL_WORK = 2097152
pub let THIN_MAX_WORK = 67108864

#: How many 32x32 output tiles a product may make and still be the thin
#: kernels' statically, by its narrower output side.
#:
#: What the thin kernels win is the parallelism the tile kernels cannot find
#: in a handful of tiles, and the padding a 32-wide tile computes past a
#: narrow side. What they give up is all reuse: each lane reads both operands
#: for each of its outputs. So the wider the narrow side, the fewer tiles it
#: takes before the tile kernels win back. One to four wide, padding is most
#: of a tile and the thin kernels win at any size: 100000x50x4 ran 235 us
#: against 522 staged. Up to 16 wide they win to about 128 tiles (4096x512x16,
#: 164 against 209) and lose past it (5000x200x16, 156 against 100;
#: 20000x128x16, 332 against 258). From 17 to 31 they win at 16 tiles
#: (24x2048x512, 89 against 205; 31x1000x256, 69 against 96) and lose at 32
#: (1024x1000x31, 278 against 136). Where the lanes read along K (see
#: `thin_layout`) they keep the tighter budget even up to 16 wide:
#: 1024x1000x16 with `b` transposed (32 tiles) ran 134 us against 106, and
#: 10 wide at 32 to 128 tiles was a tie. A product that is not thin at all
#: is theirs only small and under 64 tiles: 512x10x256 (128 tiles) ran 17 us
#: staged against 20 thin, 4096x4x100 45 against 55.
pub let THIN_ANY_WIDTH = 4
pub let THIN_NARROW_WIDTH = 16
pub let THIN_NARROW_TILES = 128
pub let THIN_EDGE_TILES = 16
pub let THIN_SMALL_TILES = 64

#: Lanes along the output a thin kernel keeps when the operand those lanes
#: read lies along K, and the depth from which it does. See `thin_layout`.
pub let THIN_K_LANES = 4
pub let THIN_K_INNER = 128

#: Whether a product has an output row or column under 32.
fn thin_output(rows: int, columns: int) -> bool { return rows < 32 or columns < 32 }

#: Whether the thin kernels may run a product at all, and be timed on it: one
#: with an output row or column under 32, or one small enough that latency
#: may be all it costs. Which of these they run statically is `thin_suits`.
fn thin_shape(rows: int, inner: int, columns: int) -> bool {
    return thin_output(rows, columns) or rows * inner * columns <= THIN_SMALL_WORK
}

#: Whether the static plan for `batch` products of this shape, in one
#: dispatch, is a thin kernel.
#:
#: A batch is judged as the product it adds up to -- its work and its tiles
#: are the batch's. One small ragged product is latency; a batch of them
#: gives the tile kernels the threadgroups one could not. jaicv cuts a long
#: product into blocks of 2M multiply-adds and sends them as one batch, and
#: attention multiplies every head at once: judged block by block,
#: 10000x33x100 ran on `thin_n` at 520 us against 218 staged, and a
#: 32-sequence, 8-head attention step at length 77 took 16.5 ms against 6.5.
fn thin_suits(
    rows: int,
    inner: int,
    columns: int,
    batch: int,
    trans_a: bool = false,
    trans_b: bool = false
) -> bool {
    if not thin_shape(rows, inner, columns) { return false }
    let work = rows * inner * columns * batch
    if work >= THIN_MAX_WORK { return false }
    let tiles = tile_count(CONFIGS[DIRECT_NARROW], rows, columns) * batch
    let narrow = min(rows, columns)
    if narrow >= 32 { return work <= THIN_SMALL_WORK and tiles < THIN_SMALL_TILES }
    if narrow <= THIN_ANY_WIDTH or work <= THIN_SMALL_WORK { return true }
    let config = CONFIGS[static_thin(rows, inner, columns, trans_a)]
    let along_k = inner >= THIN_K_INNER and thin_k_major(config, trans_a, trans_b)
    if narrow <= THIN_NARROW_WIDTH and not along_k { return tiles <= THIN_NARROW_TILES }
    return tiles <= THIN_EDGE_TILES
}

#: Whether the operand a thin kernel's lanes read side by side lies along K:
#: `b` transposed under `thin_n`, `a` untransposed under `thin_m`.
fn thin_k_major(config: Config, trans_a: bool, trans_b: bool) -> bool {
    return if config.axis == 0 { trans_b } else { not trans_a }
}

#: The thin kernel's lanes along the fast axis per simdgroup, its simdgroups
#: along the slow axis, and its threadgroup count, for one shape.
#:
#: As many lanes go along the fast axis as it has outputs, up to a whole
#: simdgroup; the rest of the simdgroup, and as many of the eight simdgroups
#: as it takes to give each lane about `THIN_LANE_STEPS` steps, split K; the
#: simdgroups left over take more of the slow axis. A one-row product of
#: 64 columns and 64 steps is two threadgroups of eight simdgroups, each lane
#: eight steps; a one-wide column of 256 rows over 64 is eight threadgroups.
#:
#: Except where the operand the fast lanes read lies along K (see
#: `thin_k_major`) and K is long: there a simdgroup of lanes side by side
#: reads 32 rows of it a stride of K apart, a cache line each per load, and
#: 2048x1000x10 with `b` transposed ran 335 us that way against 193 on the
#: staged kernel. Only `THIN_K_LANES` lanes go along the output there, so the
#: rest read along K together.
pub fn thin_layout(
    config: Config,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false
) -> list[int] {
    let fast = if config.axis == 0 { columns } else { rows }
    let slow = if config.axis == 0 { rows } else { columns }
    var fw = min(32, pow2_ceiling(max(1, fast)))
    if inner >= THIN_K_INNER and thin_k_major(config, trans_a, trans_b) {
        fw = min(fw, THIN_K_LANES)
    }
    let kl = 32 // fw
    let wanted = (inner + THIN_LANE_STEPS - 1) // THIN_LANE_STEPS
    var sg_k = 1
    while sg_k < 8 and sg_k * kl < wanted { sg_k = sg_k * 2 }
    let sg_slow = min(8 // sg_k, pow2_ceiling(max(1, slow)))
    let tiles = (fast + fw - 1) // fw * ((slow + sg_slow - 1) // sg_slow)
    return [fw, sg_slow, tiles]
}

#: The lanes along the output a simdgroup of the thin kernel `entry` takes
#: for this product (see `thin_layout`); 0 for any other kernel.
pub fn thin_lanes(
    entry: str,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false
) -> int {
    let index = config_index(entry)
    if index < 0 or not CONFIGS[index].thin() { return 0 }
    return thin_layout(CONFIGS[index], rows, inner, columns, trans_a, trans_b)[0]
}

#: Threadgroups one split of one matrix takes on `config`.
fn tiles_of(
    config: Config,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false
) -> int {
    if config.thin() { return thin_layout(config, rows, inner, columns, trans_a, trans_b)[2] }
    return tile_count(config, rows, columns)
}

#: Every split count the planner may consider, in increasing order.
pub fn split_counts() -> list[int] {
    if not _DEEP_SPLITS { return SPLIT_CANDIDATES }
    return SPLIT_CANDIDATES + DEEP_SPLITS
}

fn split_allowed(
    config: Config,
    rows: int,
    inner: int,
    columns: int,
    splits: int,
    trans_a: bool = false,
    trans_b: bool = false
) -> bool {
    if splits == 1 { return true }
    if inner // splits < 64 { return false }
    let tiles = tiles_of(config, rows, inner, columns, trans_a, trans_b)
    if splits > 16 and tiles * 16 >= TARGET_GROUPS { return false }
    return tiles * splits <= 8192
}

pub fn config_allowed(config: Config, rows: int, inner: int, columns: int) -> bool {
    if config.staged { return true }
    if config.thin() { return _THIN and thin_shape(rows, inner, columns) }
    return rows % config.tile_rows == 0 and columns % config.tile_columns == 0 and inner % 8 == 0
}

fn config_index(entry: str) -> int {
    for (index, config) in CONFIGS.enumerate() {
        if config.entry == entry { return index }
    }
    throw ValueError(f"no GEMM configuration named {entry}")
}

let DIRECT_NARROW = config_index("direct32x32")
let DIRECT_WIDE = config_index("direct32x64")
let THIN_COLUMNS = config_index("thin_n")
let THIN_ROWS = config_index("thin_m")

#: The thin kernel a static plan uses.
#:
#: Lanes along the columns wherever there are a simdgroup's worth of them, so
#: the result and an untransposed `b` are written and read in order. A
#: narrower output puts its spare lanes on K, which also reads an
#: untransposed `a` in order: 64x784x10 ran 10 us that way and 16.5 with
#: lanes down the rows, 128x4096x10 40 against 147. Down the rows instead
#: when `a` is transposed, so its rows are what lie side by side (64x256x1,
#: 6.2 against 6.8), or when the rows are so many and K so short that a
#: shuffle per output is the cost: 100000x50x1 ran 90 us down the rows and
#: 323 across.
fn static_thin(rows: int, inner: int, columns: int, trans_a: bool) -> int {
    if columns >= 32 or columns >= rows { return THIN_COLUMNS }
    if trans_a or rows >= 16 * inner { return THIN_ROWS }
    return THIN_COLUMNS
}

#: K splits a thin static plan takes: none until a lane would walk more than
#: `THIN_SPLIT_DEPTH` steps, and then as few as bring it under.
fn thin_splits(
    config: Config,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false
) -> int {
    let layout = thin_layout(config, rows, inner, columns, trans_a, trans_b)
    let lanes = 32 // layout[0] * (8 // layout[1])
    let depth = (inner + lanes - 1) // lanes
    var splits = 1
    while depth > splits * THIN_SPLIT_DEPTH and
        split_allowed(config, rows, inner, columns, splits * 2, trans_a, trans_b) {
        splits = splits * 2
    }
    return splits
}

#: The most splits of `config` that keep the dispatch within `TARGET_GROUPS`
#: and leave each split at least `STATIC_SPLIT_DEPTH` steps of K.
#:
#: The depth floor is for the static plan only (the tuner may go shallower
#: where it measures a gain): a split costs a second dispatch to sum the
#: partials, and on a short K that is most of the product -- 128 cubed ran
#: 16.3 us split in two against 12.6 us whole.
fn filling_splits(config: Config, rows: int, inner: int, columns: int) -> int {
    var depth = 0
    if _STATIC_DIRECT {
        depth = if config.staged { STAGED_SPLIT_DEPTH } else { STATIC_SPLIT_DEPTH }
    }
    var splits = 1
    for candidate in split_counts() {
        if not split_allowed(config, rows, inner, columns, candidate) { continue }
        if candidate > 1 and inner // candidate < depth { continue }
        if tiles_of(config, rows, inner, columns) * candidate <= TARGET_GROUPS {
            splits = candidate
        }
    }
    return splits
}

#: Whether a product is far deeper than it is wide: an `X^T X` or `X^T y` over
#: many samples. Where no direct kernel divides one, MPS splits K itself and
#: beat every staged plan -- 0.80 ms for a 100k x 50 gram against 1.45 for the
#: best split kernel, and 0.46 against 0.82 for `X^T y` -- once its encode is
#: small beside the work. Where a direct kernel does divide it, the graph is
#: no rule: at widths 96 and 160 it ran a 40000-deep gram four times slower
#: than `direct32x32:16`, and at 80, 112 and 192 it tied.
fn deep_product(rows: int, inner: int, columns: int) -> bool {
    return inner >= DEEP_MIN_INNER and inner >= 16 * rows and inner >= 16 * columns
}

#: Whether the output has too few tiles to fill the device without splitting
#: K, even in the narrowest direct tile. These are the products where a split
#: kernel and the graph trade places shape by shape, so neither may be assumed.
fn small_output(rows: int, columns: int) -> bool {
    return tile_count(CONFIGS[DIRECT_NARROW], rows, columns) < TARGET_GROUPS
}

#: The direct kernel the static plan would use for this shape, or -1.
fn static_direct(rows: int, inner: int, columns: int) -> int {
    let wide = CONFIGS[DIRECT_WIDE]
    if config_allowed(wide, rows, inner, columns) and
        tile_count(wide, rows, columns) >= TARGET_GROUPS {
        return DIRECT_WIDE
    }
    if config_allowed(CONFIGS[DIRECT_NARROW], rows, inner, columns) { return DIRECT_NARROW }
    return -1
}

#: The staged tile a static plan uses where no direct kernel fits.
#:
#: `gemm64x32` wherever it still makes `MIN_TILES` threadgroups, else
#: `gemm32x32`. The largest tile was the rule before, and on a narrow output it
#: computed mostly padding: 100000x50x1 ran at 6 GFLOPS on `gemm128x128` and
#: 20 on `gemm64x32`. Across the ragged shapes a tuner was run on --
#: 300x300x300, 1000x1000x96, 100x4096x300, 2000x20x2000, 500000x130x10 --
#: `gemm64x32`, split to fill the device, was the best staged plan or within
#: a few percent of it every time.
fn static_staged(rows: int, columns: int) -> int {
    let medium = config_index("gemm64x32")
    if tile_count(CONFIGS[medium], rows, columns) >= MIN_TILES { return medium }
    return config_index("gemm32x32")
}

#: The routing a shape gets without measuring anything.
#:
#: A direct kernel runs wherever its tile divides the shape: staged
#: `gemm32x32` cost 15.6 us of GPU time per 64-cubed product against about 5
#: for `direct32x32`, and among tuned plans the direct kernels won 59 times to
#: the staged one's once. The graph takes a large product whose output fills
#: the device -- where every tuned cache on record chose it -- if its padded
#: copies, when it needs them, are small beside the product; and a deep one
#: no direct kernel divides (see `deep_product`). An output too small to fill
#: the device keeps the direct kernel and splits K instead: there the best
#: plan for 256x5000x256 and 256x8192x128 was `direct32x32:16`, ahead of the
#: graph. Anything else ragged takes the staged tile `static_staged` picks.
#: Either way K is then split until the device has enough threadgroups to stay
#: busy; shrinking the tile instead costs arithmetic intensity, so splitting is
#: always tried first.
#:
#: Never the graph for a ragged product below `MPS_STATIC_WORK`, though the
#: graph won the tuning pass for most of them: a new MPSGraph shape costs about
#: 3.2 ms on its first call, against 0.4 for the kernel, and a program that
#: walks through row counts -- a generation, the folds of a cross-validation --
#: would pay that for every one of them. A bucket that is used enough is tuned
#: onto the graph anyway.
pub fn default_plan(
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false,
    batch: int = 1
) -> Plan {
    if _STATIC_DIRECT {
        let work = rows * inner * columns
        let direct = static_direct(rows, inner, columns)
        let small = small_output(rows, columns)
        if mps_possible(rows, inner, columns, trans_a, trans_b) and not (direct >= 0 and small) {
            let deep = work >= TUNE_MIN_WORK and deep_product(rows, inner, columns)
            if deep and direct < 0 { return MPS_PLAN }
            if work >= MPS_STATIC_WORK and padding_pays(rows, inner, columns, trans_a, trans_b) {
                return MPS_PLAN
            }
        }
        if direct < 0 and _THIN and thin_suits(rows, inner, columns, batch, trans_a, trans_b) {
            let thin = static_thin(rows, inner, columns, trans_a)
            let config = CONFIGS[thin]
            return Plan(
                config.entry,
                thin,
                thin_splits(config, rows, inner, columns, trans_a, trans_b)
            )
        }
        let chosen = if direct >= 0 { direct } else { static_staged(rows, columns) }
        let config = CONFIGS[chosen]
        return Plan(config.entry, chosen, filling_splits(config, rows, inner, columns))
    }
    var chosen = 4
    for (index, config) in CONFIGS.enumerate() {
        if config.staged and tile_count(config, rows, columns) >= MIN_TILES {
            chosen = index
            break
        }
    }
    let config = CONFIGS[chosen]
    return Plan(config.entry, chosen, filling_splits(config, rows, inner, columns))
}

#: Whether `plan` can run this exact shape.
pub fn plan_legal(
    plan: Plan,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool
) -> bool {
    if plan.config < 0 { return mps_possible(rows, inner, columns, trans_a, trans_b) }
    let config = CONFIGS[plan.config]
    if not config_allowed(config, rows, inner, columns) { return false }
    return split_allowed(config, rows, inner, columns, plan.splits, trans_a, trans_b)
}

#: The extent a plan is keyed on: the next power of two up to 64, then the
#: next quarter octave (64, 80, 96, 112, 128, 160, ...). Zero is its own
#: bucket: an empty inner axis shared the one-deep bucket, and a graph plan
#: tuned there failed on it, because MPS refuses `k == 0`.
#:
#: A plan is a property of a shape's rough proportions far more than of its
#: exact extent, and keying on the exact one is what made every new row count
#: of a generation, and every new `n_samples` of a cross-validation fold, a
#: fresh tuning pass. A quarter octave keeps shapes within 25% of each other
#: together. A bucket is tuned on whichever of its members earns the pass (see
#: `plan_for`), and that member's plan is then borrowed by every other one it
#: is legal for; every bucket above 64 is a multiple of 16, so it usually is.
#: Where it is not -- a direct kernel whose tile does not divide a ragged
#: member -- `plan_legal` sends that member to the static plan instead.
pub fn bucket_extent(extent: int) -> int {
    if extent <= 0 { return 0 }
    if extent == 1 { return 1 }
    if extent <= 64 {
        var power = 1
        while power < extent { power = power * 2 }
        return power
    }
    var octave = 64
    while octave * 2 <= extent { octave = octave * 2 }
    let step = octave // 4
    return (extent + step - 1) // step * step
}

#: Read back what `Plan.to_str` wrote, or null when the text names no plan.
#:
#: A bare name means one split, so `mpsgraph` reads as `mpsgraph:1`. It used
#: to need the count spelled out and returned null without it, which for
#: `JAITENSOR_GEMM_PLAN` meant the forced plan silently was not forced.
pub fn plan_from_text(text: str) -> Plan? {
    let parts = text.split(":")
    if parts.len() < 1 or parts.len() > 2 { return null }
    var splits = 1
    if parts.len() == 2 {
        try {
            splits = int(parts[1])
        } catch _error: Error {
            return null
        }
        if splits < 1 { return null }
    }
    if parts[0] == "mpsgraph" { return MPS_PLAN }
    if parts[0] == "mpsgraph16" { return MPS16_PLAN }
    for (index, config) in CONFIGS.enumerate() {
        if config.entry == parts[0] { return Plan(config.entry, index, splits) }
    }
    return null
}

pub fn round_up_4(extent: int) -> int { return (extent + 3) // 4 * 4 }

#: The plans a tuning pass times, likeliest winners first, so a pass cut short
#: by its budget has measured the ones that matter.
#:
#: The graph comes first, then the static plan, then the direct kernels. The
#: staged kernels are timed only in half precision, where they convert on the
#: way in, or when no direct kernel divides the shape: in float they ran at
#: 513-980 GFLOPS against 1.7-3.7 TFLOPS for direct and 5.8 for the graph,
#: and were half of every float pass.
pub fn candidates(
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false,
    amp: bool = false
) -> list[Plan] {
    var found: list[Plan] = []
    if mps_possible(rows, inner, columns, trans_a, trans_b) {
        found.push(MPS_PLAN)
        if amp { found.push(MPS16_PLAN) }
    }
    let fallback = default_plan(rows, inner, columns, trans_a, trans_b)
    #: Where the static plan is the graph on a large output, only the graph's
    #: two precisions compete. Every tuned cache on record chose the graph for
    #: these, and the exceptions did not hold up: `direct32x32:1` cached for
    #: 1024x768x768 ran 0.29 ms against the graph's 0.21, and a direct kernel
    #: tuned for 4096x3072x1024 ran at two thirds of the graph's rate -- queued
    #: as one long command buffer, where the graph commits its own, it was also
    #: killed by the GPU watchdog.
    #:
    #: That holds when the graph reads the operands through padded copies
    #: too: the static plan takes the graph there only when the copies are
    #: small beside the product, and a staged kernel timed against a large
    #: ragged product runs a second or more per sample.
    #:
    #: On a small output the graph is only the static guess, and kernels are
    #: timed against it. Pinning it was a permanent loss on the shapes it
    #: guesses wrong: a 40000-deep gram at width 96 ran four times slower on
    #: the graph than on `direct32x32:16`, with no pass ever allowed to see it.
    if fallback.config < 0 {
        let graph_only = rows * inner * columns >= MPS_STATIC_WORK and
            not small_output(rows, columns)
        if graph_only { return found }
    } else {
        found.push(fallback)
    }
    var direct_legal = false
    #: Each thin kernel at most twice: whole, and split the way its static
    #: plan would split it. One more plan is one more sample for every shape
    #: a model touches, and the thin kernels choose their own layout.
    for (index, config) in CONFIGS.enumerate() {
        if not config.thin() or not config_allowed(config, rows, inner, columns) { continue }
        let deep = thin_splits(config, rows, inner, columns, trans_a, trans_b)
        if not (index == fallback.config and fallback.splits == 1) {
            found.push(Plan(config.entry, index, 1))
        }
        if deep > 1 and not (index == fallback.config and fallback.splits == deep) {
            found.push(Plan(config.entry, index, deep))
        }
    }
    for (index, config) in CONFIGS.enumerate() {
        if config.staged or config.thin() or not config_allowed(config, rows, inner, columns) {
            continue
        }
        direct_legal = true
        for splits in split_counts() {
            if not split_allowed(config, rows, inner, columns, splits) { continue }
            if index == fallback.config and splits == fallback.splits { continue }
            found.push(Plan(config.entry, index, splits))
        }
    }
    if amp or not direct_legal {
        for (index, config) in CONFIGS.enumerate() {
            if not config.staged { continue }
            for splits in split_counts() {
                if not split_allowed(config, rows, inner, columns, splits) { continue }
                if index == fallback.config and splits == fallback.splits { continue }
                found.push(Plan(config.entry, index, splits))
            }
        }
    }
    return found
}

#: Estimated seconds one call of this shape takes; see `TUNE_PAYBACK_SECONDS`.
pub fn estimated_seconds(rows: int, inner: int, columns: int, staged: bool) -> float {
    let flops = 2.0 * float(rows) * float(inner) * float(columns)
    let bytes = 4.0 *
        (float(rows) * float(inner) + float(inner) * float(columns) + float(rows) * float(columns))
    let rate = if staged { TUNE_ASSUMED_STAGED_FLOPS } else { TUNE_ASSUMED_FLOPS }
    return TUNE_ASSUMED_CALL_SECONDS + max(flops / rate, bytes / TUNE_ASSUMED_BYTES_PER_SECOND)
}

#: The CPU route's cost model lives in `std.device`, beside the GPU and
#: neural engine queues it is weighed against; its names stay importable
#: from here.
export { HOST_ASSUMED_FLOPS, HOST_ASSUMED_BYTES_PER_SECOND, HOST_CALL_SECONDS, HOST_CURVE_SECONDS }
export { GPU_DISPATCH_SECONDS, GPU_ROUND_TRIP_SECONDS, HOST_MAX_CHAIN_SECONDS }
export { estimated_host_seconds, estimated_queued_seconds }

#: Split a batch no finer than the tuner split one matrix.
#:
#: Splits exist to fill an M2 Max when one matrix has too few tiles to do it,
#: and each one past the first buys that parallelism with a slice of a partial
#: buffer and a pass to sum it. A batch supplies the same parallelism already,
#: so carrying the tuned count into a batch multiplies the partials by the batch
#: for no more occupancy: attention at seq 1024 tuned to sixteen splits, and
#: twelve heads of that is a fifty-megabyte scratch buffer read twice.
#:
#: Dropping straight to one split is worse still -- 1.90 ms against 0.97 for the
#: same forward pass -- because the tuner picked sixteen having measured that
#: sixteen tiles do not fill the device. What the tuner established is a group
#: COUNT that works; the batch should reach the same count and stop. Sixteen
#: splits over twelve heads becomes two, for 384 groups and 6 MB of partials.
fn batched_splits(
    config: Config,
    rows: int,
    inner: int,
    columns: int,
    tuned: int,
    batch: int,
    trans_a: bool = false,
    trans_b: bool = false
) -> int {
    var chosen = 1
    while chosen < tuned and chosen * batch < tuned {
        if not split_allowed(config, rows, inner, columns, chosen * 2, trans_a, trans_b) { break }
        chosen = chosen * 2
    }
    return chosen
}

#: The plan `batch` products of this shape run on in one dispatch, given the
#: plan one of them would: a thin plan only where the whole batch suits it
#: (see `thin_suits`), and no more splits than the batch needs (see
#: `batched_splits`).
pub fn batched_plan(
    one: Plan,
    rows: int,
    inner: int,
    columns: int,
    batch: int,
    trans_a: bool = false,
    trans_b: bool = false,
    keep_thin: bool = false
) -> Plan {
    var tuned = one
    if not keep_thin and
        tuned.config >= 0 and
        CONFIGS[tuned.config].thin() and
        not thin_suits(rows, inner, columns, batch, trans_a, trans_b) {
        tuned = default_plan(rows, inner, columns, trans_a, trans_b, batch: batch)
    }
    if tuned.config < 0 or tuned.splits == 1 { return tuned }
    let splits = batched_splits(
        CONFIGS[tuned.config],
        rows,
        inner,
        columns,
        tuned.splits,
        batch,
        trans_a,
        trans_b
    )
    if splits == tuned.splits { return tuned }
    return Plan(tuned.backend, tuned.config, splits)
}

pub let _LAZY_TUNE = env_or("JAITENSOR_GEMM_LAZY_TUNE", "1") != "0"

#: How many times a bucket must be asked for before it may be tuned. A shape
#: that is used once or twice can never earn back what measuring it costs.
pub let TUNE_MIN_REQUESTS = 3

#: Estimated seconds of GEMM work one shape must have run, on its static plan,
#: before its bucket is tuned.
#:
#: Tuning every new shape on its first call stalled whole programs: a 128-token
#: generation tuned 385 row counts at half a second each, 204 s against 0.93 s
#: warm, and a first Ridge fit spent 8-19 s tuning a product it then ran in a
#: few milliseconds. This is the ski-rental rule -- keep paying the static
#: plan's price until what has been paid is comparable to what tuning costs,
#: then tune -- so a shape is never tuned before it has cost a meaningful
#: fraction of a tuning pass, and a program that is short never pays one at
#: all. The work is estimated from the shape, never timed: timing it would
#: need a wait on every call.
pub let TUNE_PAYBACK_SECONDS = 0.15

#: Tuning passes a bucket may lose to a queue that would not drain in time
#: (see `tune_bucket`) before it settles on its static plan for the process.
pub let TUNE_MAX_ATTEMPTS = 3

#: Wall-clock ceiling on one tuning pass, warm-up included. Candidates still
#: unmeasured when it runs out are not measured.
pub let TUNE_BUDGET_SECONDS = 0.3

#: A candidate whose best reading is this many times the best so far is not
#: measured again.
pub let TUNE_ABANDON = 2.0

#: A kernel plan replaces MPSGraph only when it is at least this much faster.
#: A plan is measured once and believed until the epoch moves, and in-tune
#: readings of the graph have run high against every sustained measurement:
#: `direct32x32:1` was cached for 1024x768x768 at 0.29 ms against 0.21 for the
#: graph. The margin keeps a near-tie on the side that is sustained. The
#: graph's two precisions are not held to it against each other: on the
#: 784-deep bench products half precision is a steady 6-14% ahead, and a
#: margin threw that away.
pub let TUNE_MPS_MARGIN = 1.1

#: A sample is timed over enough repeats to run for at least this long, so
#: dispatch overhead cannot decide the winner for a short kernel.
pub let TUNE_MIN_SECONDS = 0.004

#: How many rounds the candidates are timed in, turn about; each keeps its
#: fastest reading. Up to `TUNE_ROUNDS` run while the budget lasts -- a long
#: candidate list can be cut short inside one, and then the winner is chosen
#: among candidates holding unequal numbers of readings -- and more, up to
#: `TUNE_MAX_ROUNDS`, only while a whole round still fits, which for a large
#: shape down to two graph candidates is several more readings of a decision
#: that is otherwise inside the device's drift.
pub let TUNE_ROUNDS = 3
pub let TUNE_MAX_ROUNDS = 8

#: What a synchronised sample costs beyond its kernels, for budgeting rounds.
pub let TUNE_SYNC_SECONDS = 0.0003

#: Ceiling on those repeats, so tuning a slow candidate stays bounded.
pub let TUNE_MAX_REPEATS = 128

#: Dispatches fired before any candidate is timed, and the longest that may
#: take.
#:
#: The device reaches its working clock after a few dozen dispatches, and the
#: candidates are timed one after another -- so without this the first one is
#: read on a cold clock and the rest on a warm one. That is a bias and not
#: noise: `mpsgraph` is always first in the list, and one cold reading of it
#: wrote `mpsgraph16` into the plan cache for 4096x784x8192, where it runs at
#: 5400 GFLOPS against float32's 9200. A cached plan is never re-measured, so
#: that stood until the epoch moved.
pub let TUNE_WARMUP = 40
pub let TUNE_WARM_SECONDS = 0.05
pub let TUNE_WARM_STRIDE = 8
