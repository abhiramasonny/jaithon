#: Matrix multiplication: one general simdgroup kernel family, measured routing.
#:
#: A single templated Metal kernel covers every shape, both transposes, a fused
#: bias/activation epilogue and split-K. It is instantiated once per tile
#: configuration; `plan_for` decides which instantiation (or MPSGraph) runs a
#: given shape by timing the candidates on the device the program is actually
#: using, and caches the answer on disk.
#:
#: A shape runs the static plan until it has earned a tuning pass: plans are
#: kept per BUCKET of shapes (rows and inner dimension rounded up to a quarter
#: octave, columns exact), and a bucket is tuned only once one of its exact
#: shapes has been asked for `TUNE_MIN_REQUESTS` times and the work it did is
#: estimated to have cost `TUNE_PAYBACK_SECONDS`. `JAITENSOR_AUTOTUNE=0` keeps the static
#: heuristic instead, `JAITENSOR_AUTOTUNE_VERBOSE=1` prints every candidate it
#: timed, `JAITENSOR_GEMM_CACHE` overrides the cache path, and
#: `JAITENSOR_GEMM_PLAN` forces one plan for every shape (`name` or
#: `name:splits`; anything else is a `ValueError`).
#:
#: Switches, each read once and on by default, so every one of them is an A/B
#: in one binary:
#: - `JAITENSOR_GEMM_LAZY_TUNE=0` keys plans on the exact shape and tunes on
#:   the first call, as before buckets existed.
#: - `JAITENSOR_GEMM_PAD=0` keeps MPSGraph off any shape whose stored rows are
#:   not a multiple of four floats, instead of zero-padding a copy.
#: - `JAITENSOR_GEMM_STATIC_DIRECT=0` keeps the old static plan, which only
#:   ever chose a staged kernel.
#: - `JAITENSOR_GEMM_DEEP_SPLITS=0` stops splitting K past sixteen.
#: - `JAITENSOR_GEMM_THIN=0` keeps thin and short-K products (a row or a
#:   column under 32, or fewer than 8 steps of K) on the staged kernel
#:   instead of the thin ones, and keeps the thin ones out of tuning.
import std.gpu as gpu
from std.gpu import Buffer, Kernel
from std.io import Path
from std.os import env, env_or, home_dir
from std.time import Instant
from .gemm.source import Config, CONFIGS, build_source
import .gemm.half as half
from .gemm.plan import _PAD, _STATIC_DIRECT, _DEEP_SPLITS, _THIN, MIN_TILES, TARGET_GROUPS
from .gemm.plan import TUNE_MIN_WORK, MPS_STATIC_WORK, STAGED_SPLIT_DEPTH, PAD_MPS_RATIO, Plan
from .gemm.plan import MPS_PLAN, mps_aligned, mps_possible, tile_count, THIN_LANE_STEPS
from .gemm.plan import THIN_SPLIT_DEPTH, THIN_SMALL_WORK, THIN_MAX_WORK, THIN_ANY_WIDTH
from .gemm.plan import THIN_NARROW_WIDTH, THIN_NARROW_TILES, THIN_EDGE_TILES, THIN_SMALL_TILES
from .gemm.plan import THIN_K_LANES, THIN_K_INNER, thin_layout, thin_lanes, split_counts
from .gemm.plan import config_allowed, default_plan, plan_legal, bucket_extent, plan_from_text
from .gemm.plan import round_up_4, candidates, estimated_seconds, batched_plan
export { Plan, thin_lanes, default_plan, bucket_extent, plan_from_text, candidates, batched_plan }
export { Config }

let _LAZY_TUNE = env_or("JAITENSOR_GEMM_LAZY_TUNE", "1") != "0"

#: How many times a bucket must be asked for before it may be tuned. A shape
#: that is used once or twice can never earn back what measuring it costs.
let TUNE_MIN_REQUESTS = 3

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
let TUNE_PAYBACK_SECONDS = 0.15

#: Tuning passes a bucket may lose to a queue that would not drain in time
#: (see `tune_bucket`) before it settles on its static plan for the process.
let TUNE_MAX_ATTEMPTS = 3

#: Wall-clock ceiling on one tuning pass, warm-up included. Candidates still
#: unmeasured when it runs out are not measured.
let TUNE_BUDGET_SECONDS = 0.3

#: A candidate whose best reading is this many times the best so far is not
#: measured again.
let TUNE_ABANDON = 2.0

#: A kernel plan replaces MPSGraph only when it is at least this much faster.
#: A plan is measured once and believed until the epoch moves, and in-tune
#: readings of the graph have run high against every sustained measurement:
#: `direct32x32:1` was cached for 1024x768x768 at 0.29 ms against 0.21 for the
#: graph. The margin keeps a near-tie on the side that is sustained. The
#: graph's two precisions are not held to it against each other: on the
#: 784-deep bench products half precision is a steady 6-14% ahead, and a
#: margin threw that away.
let TUNE_MPS_MARGIN = 1.1

#: A sample is timed over enough repeats to run for at least this long, so
#: dispatch overhead cannot decide the winner for a short kernel.
let TUNE_MIN_SECONDS = 0.004

#: How many rounds the candidates are timed in, turn about; each keeps its
#: fastest reading. Up to `TUNE_ROUNDS` run while the budget lasts -- a long
#: candidate list can be cut short inside one, and then the winner is chosen
#: among candidates holding unequal numbers of readings -- and more, up to
#: `TUNE_MAX_ROUNDS`, only while a whole round still fits, which for a large
#: shape down to two graph candidates is several more readings of a decision
#: that is otherwise inside the device's drift.
let TUNE_ROUNDS = 3
let TUNE_MAX_ROUNDS = 8

#: What a synchronised sample costs beyond its kernels, for budgeting rounds.
let TUNE_SYNC_SECONDS = 0.0003

#: Ceiling on those repeats, so tuning a slow candidate stays bounded.
let TUNE_MAX_REPEATS = 128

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
let TUNE_WARMUP = 40
let TUNE_WARM_SECONDS = 0.05
let TUNE_WARM_STRIDE = 8

var _sources: dict[str, str] = {}

fn source_for(element: str) -> str {
    let existing = _sources.get(element, null)
    if existing is not null { return existing }
    let built = build_source(element)
    _sources[element] = built
    return built
}

var _kernels: dict[str, Kernel] = {}

fn kernel_for(element: str, entry: str) -> Kernel {
    let key = element + "/" + entry
    let existing = _kernels.get(key, null)
    if existing is not null { return existing }
    let kernel = Kernel.compile(source_for(element), entry)
    _kernels[key] = kernel
    return kernel
}

#: Whether the product being planned may run in float16 (its caller asked
#: for "fp16"): only then are the graph's half route and the staged half
#: kernels candidates.
var _amp = false

fn element_type() -> str {
    return if _amp { "half" } else { "float" }
}

var _forced_read = false
var _forced: Plan? = null

fn forced_plan() -> Plan? {
    if _forced_read { return _forced }
    let text = env("JAITENSOR_GEMM_PLAN")
    if text is not null and text.len() > 0 {
        let parsed = plan_from_text(text)
        #: It used to fall back to tuning without a word, so `mpsgraph` --
        #: which needed to be spelled `mpsgraph:1` -- measured nothing it
        #: claimed to and looked like a result. The value is not marked read
        #: until it parses, so every product raises, not only the first: a
        #: harness that catches per test would otherwise run all but one of
        #: them unforced.
        if parsed is null {
            throw ValueError(
                f"JAITENSOR_GEMM_PLAN={text} names no plan; expected a kernel name or mpsgraph, optionally followed by :splits"
            )
        }
        _forced = parsed
    }
    _forced_read = true
    return _forced
}

var _autotune = -1

fn autotune_enabled() -> bool {
    if _autotune < 0 { _autotune = if (env("JAITENSOR_AUTOTUNE") ?? "1") != "0" { 1 } else { 0 } }
    return _autotune == 1
}

var _verbose = -1

fn autotune_verbose() -> bool {
    if _verbose < 0 {
        _verbose = if (env("JAITENSOR_AUTOTUNE_VERBOSE") ?? "0") != "0" { 1 } else { 0 }
    }
    return _verbose == 1
}

var _cache: dict[str, Plan] = {}
var _cache_loaded = false
var _cache_dirty = false

fn cache_path() -> Path {
    let override = env("JAITENSOR_GEMM_CACHE")
    if override is not null { return Path(override) }
    return Path(home_dir()).join(".cache", "jaithon", "gemm-plans.tsv")
}

var _epochs: dict[str, str] = {}

#: What the cached plans were measured against, as a digest of the thing itself.
#:
#: A cached plan is a measurement of a set of candidates that no longer exists
#: once that set changes, and nothing would ever re-measure it: the entry is
#: found, believed, and used forever. Making this part of the key retires every
#: old entry the first time a changed build runs, which costs one tuning pass.
#:
#: This used to be a hand-bumped integer, and that is the failure it was meant
#: to prevent, one level up: edit a kernel, forget the bump, and every plan on
#: the machine is stale and never re-measured -- silently, since a stale plan
#: still computes the right answer, only slower. Derived from `source_for`, it
#: covers every kernel body and every tile parameter, because `instantiate`
#: substitutes those into the text. The three constants that steer the choice
#: without appearing in the source are appended by hand.
fn tune_epoch(element: str) -> str {
    let existing = _epochs.get(element, null)
    if existing is not null { return existing }
    #: The two are hashed separately and combined, rather than concatenated.
    #: Appending to the memoised source does not corrupt it -- a concatenation
    #: writes PAST the view it was handed, and every older view still ends
    #: where it did. What it does do is leave that older view no longer
    #: NUL-terminated, and `gpu_compile` used to hand `chars` to the Metal
    #: compiler as a C string: the next `Kernel.compile` read past the end of
    #: the source and failed on `,1,2,4,8,16|16|256|2`. Fixed in
    #: builtins_gpu.c, but hashing the two separately is both cheaper and
    #: leaves the memoised string alone, so it stays that way.
    #: `policy` names how plans are keyed and chosen. It moved when plans
    #: became per bucket and the tuner learned to alternate and abandon,
    #: and when the static plan learned the direct kernels -- 305 of the 417
    #: rows a machine had cached were staged static plans, which nothing
    #: would otherwise have re-derived. It moved again (4) when kernels were
    #: let back in against a static graph plan on small outputs and padded
    #: shapes, and when a starved pass stopped being written down. The
    #: switches are in it because each changes what a tuning pass can choose
    #: between.
    #: And again (5) when thin and short-K products moved off the staged
    #: kernel onto the thin ones, and (6) when a thin plan's lanes started
    #: reading along K for a K-major operand and big-output small products
    #: went back to the tile kernels.
    var extra = f"|{MIN_TILES}|{TARGET_GROUPS}|policy=lazy-buckets-6|{MPS_STATIC_WORK}|{TUNE_MPS_MARGIN}"
    extra = extra + f"|{PAD_MPS_RATIO}|{STAGED_SPLIT_DEPTH}|{THIN_LANE_STEPS}|{THIN_SPLIT_DEPTH}"
    extra = extra +
        f"|{THIN_SMALL_WORK}|{THIN_MAX_WORK}|{THIN_SMALL_TILES}|{THIN_K_LANES}|{THIN_K_INNER}"
    extra = extra + f"|{THIN_ANY_WIDTH}|{THIN_NARROW_WIDTH}|{THIN_NARROW_TILES}|{THIN_EDGE_TILES}"
    extra = extra + f"|{_LAZY_TUNE}|{_PAD}|{_STATIC_DIRECT}|{_DEEP_SPLITS}|{_THIN}"
    for candidate in split_counts() { extra = extra + f",{candidate}" }
    #: FNV-1a over the bytes (jaiHashBytes), so it is the same number in every
    #: process on every machine -- which it has to be, for a file on disk.
    let digest = f"{(hash(source_for(element)) ^ hash(extra)) & 0x7FFFFFFFFFFF}"
    _epochs[element] = digest
    return digest
}

fn shape_key(rows: int, inner: int, columns: int, trans_a: bool, trans_b: bool) -> str {
    let a_flag = if trans_a { 1 } else { 0 }
    let b_flag = if trans_b { 1 } else { 0 }
    let element = element_type()
    let prefix = f"{gpu.device_name()}\tv{tune_epoch(element)}\t{element}"
    if not _LAZY_TUNE { return f"{prefix}\t{rows}\t{inner}\t{columns}\t{a_flag}\t{b_flag}" }
    return f"{prefix}\t{bucket_extent(rows)}\t{bucket_extent(inner)}\t{columns}\t{a_flag}\t{b_flag}"
}

#: The plan-cache row this shape reads and writes: the bucket it falls in,
#: under this build's epoch, on this device.
pub fn cache_key(
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false
) -> str {
    return shape_key(rows, inner, columns, trans_a, trans_b)
}

var _memo_key = -1
var _memo: Route? = null

#: A training step asks for the same handful of shapes on every batch, so the
#: plan lookup is memoised on the shape itself: a full lookup builds a cache key
#: string, and doing that per dispatch cost more than encoding the kernel. One
#: entry in front catches a loop over one shape; `_routes` behind it, keyed on
#: this number and checked against the exact shape, catches a step that
#: alternates between a dozen.
#:
#: Wrapping arithmetic throughout. A mixed hash of three dimensions masked to 48
#: bits, multiplied again, is past 2^63 for any `rows` past a few hundred
#: thousand -- and `conv-wide`'s backward pass asks for exactly that shape, so
#: with `*` the whole benchmark died on an OverflowError raised from inside the
#: plan lookup. Nothing about a hash wants trapping arithmetic. `&` binds looser
#: than `+%`, so each line masks its whole mix.
fn memo_key(rows: int, inner: int, columns: int, trans_a: bool, trans_b: bool) -> int {
    const MASK = 0xFFFFFFFFFFFF
    var key = rows *% 6291469 +% inner & MASK
    key = key *% 6291469 +% columns & MASK
    key = key * 2 + (if trans_a { 1 } else { 0 })
    return key * 2 + (if trans_b { 1 } else { 0 })
}

fn load_cache() -> void {
    if _cache_loaded { return }
    _cache_loaded = true
    let path = cache_path()
    if not path.exists() { return }
    for line in path.read_text().split("\n") {
        if line.len() == 0 { continue }
        let parts = line.rsplit("\t", 1)
        if parts.len() != 2 { continue }
        let plan = plan_from_text(parts[1])
        if plan is not null { _cache[parts[0]] = plan }
    }
}

fn store_cache() -> void {
    if not _cache_dirty { return }
    _cache_dirty = false
    let path = cache_path()
    var merged: dict[str, Plan] = {}
    if path.exists() {
        try {
            for line in path.read_text().split("\n") {
                if line.len() == 0 { continue }
                let parts = line.rsplit("\t", 1)
                if parts.len() != 2 { continue }
                let stored = plan_from_text(parts[1])
                if stored is not null { merged[parts[0]] = stored }
            }
        } catch _error: Error {
            merged = {}
        }
    }
    for (key, plan) in _cache.items() { merged[key] = plan }
    var text = ""
    for (key, plan) in merged.items() { text = text + key + "\t" + plan.to_str() + "\n" }
    try {
        path.parent().mkdir(parents: true, exist_ok: true)
        path.write_text(text)
    } catch _error: Error {
        return
    }
}

var _scratch: Buffer? = null
var _scratch_count = 0

fn scratch_for(count: int) -> Buffer {
    let existing = _scratch
    if existing is not null and _scratch_count >= count { return existing }
    if existing is not null { existing.free() }
    let grown = Buffer(count)
    _scratch = grown
    _scratch_count = count
    return grown
}

#: `source`, a row-major `rows x columns` matrix, as a zero-filled
#: `padded_rows x padded_columns` one -- or `source` itself when that is
#: already its shape. The flag says a copy was made and is the caller's to free.
fn padded_operand(
    source: Buffer,
    rows: int,
    columns: int,
    padded_rows: int,
    padded_columns: int
) -> tuple[Buffer, bool] {
    if rows == padded_rows and columns == padded_columns { return (source, false) }
    let copy = Buffer(padded_rows * padded_columns)
    kernel_for(element_type(), "gemm_pad").dispatch_async(
        [source, copy],
        padded_rows * padded_columns,
        [rows, columns, padded_rows, padded_columns]
    )
    return (copy, true)
}

#: One product on MPSGraph, zero-padding whatever MPS cannot read as stored.
#:
#: MPS describes a matrix by its row bytes, so it takes only rows that are a
#: multiple of four floats; everything else used to fall to the tile kernels,
#: and a 100k x 50 gram ran 3.7 ms there against 0.9 at width 52. Here each
#: extent that some matrix uses as its row length is rounded up to four -- the
#: inner one too, when either operand stores it innermost -- the operands that
#: change shape are copied into zero-filled buffers, and the product of those
#: is cut back to `rows x columns`, with the epilogue applied on the way out.
#: Zeros along the inner axis add nothing, and the extra rows and columns of
#: the result are never read. The copies are released as soon as they are
#: encoded: the queue is serial, so whatever reuses them runs after this does.
#: `a` and `b` being one buffer read the same way -- `X^T X` -- pad once.
fn encode_mps(
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool,
    epilogue: int,
    half: bool
) -> void {
    let element = element_type()
    if mps_aligned(rows, inner, columns, trans_a, trans_b) {
        gpu.matmul_async(
            a,
            b,
            output,
            rows,
            inner,
            columns,
            trans_a: trans_a,
            trans_b: trans_b,
            half: half
        )
        if epilogue != 0 {
            kernel_for(element, "split_reduce").dispatch_async(
                [output, output, bias],
                rows * columns,
                [rows * columns, columns, 1, epilogue, 1]
            )
        }
        return
    }
    let padded_rows = if trans_a { round_up_4(rows) } else { rows }
    let padded_inner = if not trans_a or trans_b { round_up_4(inner) } else { inner }
    let padded_columns = round_up_4(columns)
    #: Stored shapes, before and after: `a` is `[inner, rows]` when it is read
    #: transposed and `[rows, inner]` otherwise; `b` is `[columns, inner]` or
    #: `[inner, columns]`.
    let a_rows = if trans_a { inner } else { rows }
    let a_columns = if trans_a { rows } else { inner }
    let a_padded_rows = if trans_a { padded_inner } else { padded_rows }
    let a_padded_columns = if trans_a { padded_rows } else { padded_inner }
    let b_rows = if trans_b { columns } else { inner }
    let b_columns = if trans_b { inner } else { columns }
    let b_padded_rows = if trans_b { padded_columns } else { padded_inner }
    let b_padded_columns = if trans_b { padded_inner } else { padded_columns }
    let (left, owns_left) = padded_operand(a, a_rows, a_columns, a_padded_rows, a_padded_columns)
    let shared = a.handle_of() == b.handle_of() and
        a_rows == b_rows and
        a_columns == b_columns and
        a_padded_rows == b_padded_rows and
        a_padded_columns == b_padded_columns
    let (right, owns_right) = if shared {
        (left, false)
    } else {
        padded_operand(b, b_rows, b_columns, b_padded_rows, b_padded_columns)
    }
    if padded_rows == rows and padded_columns == columns {
        gpu.matmul_async(
            left,
            right,
            output,
            padded_rows,
            padded_inner,
            padded_columns,
            trans_a: trans_a,
            trans_b: trans_b,
            half: half
        )
        if epilogue != 0 {
            kernel_for(element, "split_reduce").dispatch_async(
                [output, output, bias],
                rows * columns,
                [rows * columns, columns, 1, epilogue, 1]
            )
        }
    } else {
        let wide = Buffer(padded_rows * padded_columns)
        gpu.matmul_async(
            left,
            right,
            wide,
            padded_rows,
            padded_inner,
            padded_columns,
            trans_a: trans_a,
            trans_b: trans_b,
            half: half
        )
        kernel_for(element, "gemm_unpad").dispatch_async(
            [wide, output, bias],
            rows * columns,
            [rows, columns, padded_columns, epilogue]
        )
        wide.free()
    }
    if owns_left { left.free() }
    if owns_right { right.free() }
}

fn encode(
    plan: Plan,
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool,
    epilogue: int,
    batch: int = 1,
    stride_a: int = 0,
    stride_b: int = 0,
    stride_out: int = 0,
    partials: Buffer? = null
) -> void {
    if plan.config < 0 {
        for item in 0..batch {
            let a_part = if item == 0 { a } else { a.view(item * stride_a, stride_a) }
            let b_part = if item == 0 { b } else { b.view(item * stride_b, stride_b) }
            let out_part = if item == 0 {
                output
            } else {
                output.view(item * stride_out, stride_out)
            }
            encode_mps(
                a_part,
                b_part,
                out_part,
                bias,
                rows,
                inner,
                columns,
                trans_a,
                trans_b,
                epilogue,
                plan.config == -2
            )
            if item != 0 {
                a_part.free()
                b_part.free()
                out_part.free()
            }
        }
        return
    }
    let config = CONFIGS[plan.config]
    let element = element_type()
    let kernel = kernel_for(element, config.entry)
    let a_flag = if trans_a { 1 } else { 0 }
    let b_flag = if trans_b { 1 } else { 0 }
    let width = config.group_size()
    var tiles = 0
    var fw = 0
    var sg_slow = 0
    if config.thin() {
        let layout = thin_layout(config, rows, inner, columns, trans_a, trans_b)
        fw = layout[0]
        sg_slow = layout[1]
        tiles = layout[2]
    } else {
        tiles = tile_count(config, rows, columns)
    }
    let groups = tiles * plan.splits * batch
    if plan.splits == 1 {
        var uniforms = [
            rows,
            inner,
            columns,
            a_flag,
            b_flag,
            epilogue,
            1,
            stride_a,
            stride_b,
            stride_out,
        ]
        if config.thin() {
            uniforms.push(fw)
            uniforms.push(sg_slow)
        }
        kernel.dispatch_async([a, b, output, bias], groups * width, uniforms, group_size: width)
        return
    }
    let per_item = rows * columns * plan.splits
    let given = partials
    let staging = if given is not null and given.count >= per_item * batch {
        given
    } else {
        scratch_for(per_item * batch)
    }
    var uniforms = [
        rows,
        inner,
        columns,
        a_flag,
        b_flag,
        epilogue,
        plan.splits,
        stride_a,
        stride_b,
        per_item,
    ]
    if config.thin() {
        uniforms.push(fw)
        uniforms.push(sg_slow)
    }
    kernel.dispatch_async([a, b, staging, bias], groups * width, uniforms, group_size: width)
    let reduce = kernel_for(element, "split_reduce")
    reduce.dispatch_async(
        [staging, output, bias],
        rows * columns * batch,
        [rows * columns, columns, plan.splits, epilogue, batch]
    )
}

fn run_repeats(
    plan: Plan,
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool,
    repeats: int
) -> float {
    gpu.synchronize()
    let started = Instant.now()
    for _repeat in 0..repeats {
        encode(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, 0)
    }
    gpu.synchronize()
    return started.elapsed().to_seconds()
}

#: Bring the clock up before anything is timed, and report what one call of
#: `plan` costs once it is up. Bounded both ways: enough dispatches for a small
#: shape, and a wall-clock cap so a large one does not spend longer warming
#: than measuring.
fn warm_clock(
    plan: Plan,
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool
) -> float {
    let opening = Instant.now()
    for round in 0..TUNE_WARMUP {
        encode(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, 0)
        if round % TUNE_WARM_STRIDE == TUNE_WARM_STRIDE - 1 {
            gpu.synchronize()
            if opening.elapsed().to_seconds() >= TUNE_WARM_SECONDS { break }
        }
    }
    gpu.synchronize()
    let once = run_repeats(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, 1)
    if once >= TUNE_MIN_SECONDS / 4.0 { return once }
    let eight = run_repeats(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, 8)
    return eight / 8.0
}

var _last_candidates = 0
var _last_measured = 0

#: How many candidates the most recent tuning pass in this process had, and
#: how many of them it timed. For tests and profilers: a pass that timed fewer
#: than two of several chose nothing.
pub fn last_tune_counts() -> tuple[int, int] { return (_last_candidates, _last_measured) }

#: Time the candidates for one shape and return the fastest.
#:
#: Every candidate is timed in each of `TUNE_ROUNDS` rounds, the order turned
#: about each round, and keeps its fastest reading. One pass in a fixed order
#: hands the device's drift to whichever candidate went first: a plan is
#: measured once and believed until the epoch moves, and a run-off in a fixed
#: order picked the slower route for 4096x784x8192 even though the pass that
#: led to it had them the right way round. Each sample is a synchronised run of
#: the same repeat count for every candidate, sized from the static plan.
#:
#: Bounded by `TUNE_BUDGET_SECONDS` of wall clock, warm-up included: a pass
#: over every candidate cost 45.7 s for one 4096-cubed product. A candidate
#: more than `TUNE_ABANDON` times the best so far is dropped after its round,
#: and a kernel plan displaces the graph only by `TUNE_MPS_MARGIN`.
fn autotune(
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool
) -> Plan {
    let verbose = autotune_verbose()
    #: The caller's queue drains before the clock starts. A bucket can earn
    #: its pass in the middle of an asynchronous loop, and the pass's first
    #: wait is then for everything that loop queued: with more than the
    #: budget in flight, no candidate was ever timed, and the static plan was
    #: written down as the tuned one -- for every later process too.
    gpu.synchronize()
    let opening = Instant.now()
    let fallback = default_plan(rows, inner, columns, trans_a, trans_b)
    let plans = candidates(rows, inner, columns, trans_a, trans_b, amp: _amp)
    _last_candidates = plans.len()
    _last_measured = 0
    if plans.len() <= 1 {
        if verbose {
            print(f"tune {rows}x{inner}x{columns} ta={trans_a} tb={trans_b} has one candidate")
        }
        return if plans.len() == 1 { plans[0] } else { fallback }
    }
    let each = warm_clock(fallback, a, b, output, bias, rows, inner, columns, trans_a, trans_b)
    var repeats = TUNE_MAX_REPEATS
    if each > 0.0 { repeats = max(1, min(TUNE_MAX_REPEATS, int(TUNE_MIN_SECONDS / each) + 1)) }
    var best_seen: list[float] = [-1.0 for _plan in plans]
    var alive: list[bool] = [true for _plan in plans]
    var out_of_time = false
    for round in 0..TUNE_MAX_ROUNDS {
        #: Rounds past the first `TUNE_ROUNDS` are taken only while a whole
        #: one still fits in the budget, so every survivor keeps the same
        #: number of readings.
        if round >= TUNE_ROUNDS {
            var round_cost = 0.0
            for index in 0..plans.len() {
                if alive[index] {
                    round_cost += best_seen[index] * float(repeats) + TUNE_SYNC_SECONDS
                }
            }
            if opening.elapsed().to_seconds() + round_cost > TUNE_BUDGET_SECONDS { break }
        }
        for step in 0..plans.len() {
            let index = if round % 2 == 0 { step } else { plans.len() - 1 - step }
            if not alive[index] { continue }
            if opening.elapsed().to_seconds() >= TUNE_BUDGET_SECONDS {
                out_of_time = true
                break
            }
            let plan = plans[index]
            var seconds = 0.0
            try {
                #: A first encode compiles; it is not what is being timed.
                if round == 0 {
                    encode(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, 0)
                }
                seconds = run_repeats(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, repeats) /
                    float(repeats)
            } catch _error: Error {
                alive[index] = false
                continue
            }
            if verbose {
                let gflops = float(2 * rows * inner * columns) / seconds / 1.0e9
                print(
                    f"tune {rows}x{inner}x{columns} ta={trans_a} tb={trans_b} r{round} {plan.to_str()} {gflops:.0f} GFLOPS"
                )
            }
            if best_seen[index] < 0.0 or seconds < best_seen[index] { best_seen[index] = seconds }
        }
        var fastest = -1.0
        for index in 0..plans.len() {
            if alive[index] and
                best_seen[index] >= 0.0 and
                (fastest < 0.0 or best_seen[index] < fastest) {
                fastest = best_seen[index]
            }
        }
        for index in 0..plans.len() {
            if best_seen[index] < 0.0 or best_seen[index] > fastest * TUNE_ABANDON {
                alive[index] = false
            }
        }
        if out_of_time { break }
    }
    var best = fallback
    var best_time = -1.0
    var graph = fallback
    var graph_time = -1.0
    for index in 0..plans.len() {
        let seconds = best_seen[index]
        if seconds < 0.0 { continue }
        _last_measured += 1
        if best_time < 0.0 or seconds < best_time {
            best = plans[index]
            best_time = seconds
        }
        if plans[index].config < 0 and (graph_time < 0.0 or seconds < graph_time) {
            graph = plans[index]
            graph_time = seconds
        }
    }
    if best.config >= 0 and graph_time > 0.0 and best_time * TUNE_MPS_MARGIN > graph_time {
        best = graph
    }
    if verbose {
        let spent = opening.elapsed().to_seconds() * 1000.0
        print(
            f"tune {rows}x{inner}x{columns} ta={trans_a} tb={trans_b} chose {best.to_str()} after {spent:.0f} ms, {repeats} repeats a sample"
        )
    }
    return best
}

#: The plan state a bucket of shapes shares.
class Bucket {
    #: Its row in the plan cache.
    pub let key: str
    #: The tuned plan, or null while the bucket runs on static plans.
    pub var plan: Plan?
    #: Tuned, read back from the cache, or tried and failed: never tune again.
    pub var settled: bool
    #: Passes that timed too few candidates to choose; see `tune_bucket`.
    pub var attempts: int
    #: Bumped whenever `plan` changes, so routes know to look again.
    pub var version: int

    pub fn init(self, key: str, plan: Plan?) {
        self.key = key
        self.plan = plan
        self.settled = plan is not null
        self.attempts = 0
        self.version = 0
    }
}

#: One exact shape: which bucket it belongs to and what it runs.
class Route {
    pub let rows: int
    pub let inner: int
    pub let columns: int
    pub let trans_a: bool
    pub let trans_b: bool
    pub let amp: bool
    pub let bucket: Bucket
    #: Never tuned: too small to be worth it, or tuning is off.
    pub let fixed: bool
    #: Estimated seconds one call costs; see `TUNE_PAYBACK_SECONDS`.
    pub let estimate: float
    #: Calls of this exact shape while its bucket had no plan.
    pub var requests: int
    #: Estimated seconds of work those calls did.
    pub var credit: float
    pub var plan: Plan
    pub var version: int

    pub fn init(
        self,
        rows: int,
        inner: int,
        columns: int,
        trans_a: bool,
        trans_b: bool,
        amp: bool,
        bucket: Bucket,
        fixed: bool,
        estimate: float,
        plan: Plan
    ) {
        self.rows = rows
        self.inner = inner
        self.columns = columns
        self.trans_a = trans_a
        self.trans_b = trans_b
        self.amp = amp
        self.bucket = bucket
        self.fixed = fixed
        self.estimate = estimate
        self.requests = 0
        self.credit = 0.0
        self.plan = plan
        self.version = -1
    }

    pub fn matches(
        self,
        rows: int,
        inner: int,
        columns: int,
        trans_a: bool,
        trans_b: bool,
        amp: bool
    ) -> bool {
        return self.rows == rows and
            self.inner == inner and
            self.columns == columns and
            self.trans_a == trans_a and
            self.trans_b == trans_b and
            self.amp == amp
    }
}

var _routes: dict[int, Route] = {}
var _buckets: dict[str, Bucket] = {}

#: Forget every plan and request count this process holds, and read the plan
#: cache again -- from wherever `JAITENSOR_GEMM_CACHE` points now -- on the
#: next product. `JAITENSOR_GEMM_PLAN` is read again too.
#:
#: The cache is read once and every shape's route memoised, so pointing the
#: variable somewhere else mid-process changed nothing: the planner went on
#: believing the first file it read. A test of when tuning happens therefore
#: passed or failed on what the machine's own cache happened to hold. Call
#: this after changing the variable.
pub fn reload_plans() -> void {
    _forced_read = false
    _forced = null
    _last_candidates = 0
    _last_measured = 0
    _cache = {}
    _cache_loaded = false
    _cache_dirty = false
    _buckets = {}
    _routes = {}
    _memo_key = -1
    _memo = null
}

#: The plan this exact shape runs: the bucket's tuned plan where it is legal
#: for this member of the bucket, and the static plan otherwise.
fn resolve(route: Route) -> Plan {
    route.version = route.bucket.version
    let tuned = route.bucket.plan
    if tuned is not null and
        (route.amp or tuned.config != -2) and
        plan_legal(tuned, route.rows, route.inner, route.columns, route.trans_a, route.trans_b) {
        return tuned
    }
    return default_plan(route.rows, route.inner, route.columns, route.trans_a, route.trans_b)
}

fn route_for(rows: int, inner: int, columns: int, trans_a: bool, trans_b: bool) -> Route {
    let amp = _amp
    let key_bits = memo_key(rows, inner, columns, trans_a, trans_b) * 2 + (if amp { 1 } else { 0 })
    let remembered = _memo
    if remembered is not null and
        _memo_key == key_bits and
        remembered.matches(rows, inner, columns, trans_a, trans_b, amp) {
        return remembered
    }
    let found = _routes.get(key_bits, null)
    if found is not null and found.matches(rows, inner, columns, trans_a, trans_b, amp) {
        _memo_key = key_bits
        _memo = found
        return found
    }
    load_cache()
    let key = shape_key(rows, inner, columns, trans_a, trans_b)
    var bucket = _buckets.get(key, null)
    if bucket is null {
        let made = Bucket(key, _cache.get(key, null))
        _buckets[key] = made
        bucket = made
    }
    let fixed = not autotune_enabled() or rows * inner * columns < TUNE_MIN_WORK
    let fallback = default_plan(rows, inner, columns, trans_a, trans_b)
    let staged = fallback.config >= 0 and CONFIGS[fallback.config].staged
    let route = Route(
        rows,
        inner,
        columns,
        trans_a,
        trans_b,
        amp,
        bucket,
        fixed,
        estimated_seconds(rows, inner, columns, staged),
        MPS_PLAN
    )
    route.plan = resolve(route)
    #: Routes are cheap to rebuild and a program can ask for any number of
    #: shapes; buckets, which carry the counts, are kept.
    if _routes.len() >= 4096 { _routes = {} }
    _routes[key_bits] = route
    _memo_key = key_bits
    _memo = route
    return route
}

#: Tune `bucket` on this shape, on numbers of this module's own making.
#:
#: The answer is written down against the bucket and believed from then on,
#: so it has to be a property of the shape and not of whatever the caller was
#: multiplying. It was not, once: a first matmul over a freshly allocated
#: buffer multiplies whatever was in that memory, and float32 bits taken at
#: random are full of denormals, infinities and NaNs. The half-precision route
#: casts all of that to zero and the float32 route does not, so on rubbish the
#: half route read faster than it can ever run, and the benchmark cached it
#: for two shapes where float32 is nearly twice as quick.
#:
#: `output` is left as the caller's: it is only written.
fn tune_bucket(
    bucket: Bucket,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool
) -> void {
    bucket.settled = true
    let sample_a = Buffer(rows * inner)
    let sample_b = Buffer(inner * columns)
    sample_a.fill_uniform(-1.0, 1.0, 0x5EED)
    sample_b.fill_uniform(-1.0, 1.0, 0x5EED + 1)
    var plan = MPS_PLAN
    try {
        plan = autotune(sample_a, sample_b, output, bias, rows, inner, columns, trans_a, trans_b)
    } catch error: Error {
        sample_a.free()
        sample_b.free()
        throw error
    }
    sample_a.free()
    sample_b.free()
    #: A pass that timed fewer than two of several candidates chose nothing,
    #: and believing it would write the static plan down as measured, never
    #: to be looked at again. The bucket keeps its static plan and has to earn
    #: another pass; after `TUNE_MAX_ATTEMPTS` it stops trying for this
    #: process, still without writing anything.
    if _last_candidates > 1 and _last_measured < 2 {
        bucket.attempts += 1
        for route in _routes.values() {
            if route.bucket is bucket {
                route.requests = 0
                route.credit = 0.0
            }
        }
        bucket.settled = bucket.attempts >= TUNE_MAX_ATTEMPTS
        if autotune_verbose() {
            print(
                f"tune {rows}x{inner}x{columns} timed {_last_measured} of {_last_candidates}; not kept"
            )
        }
        return
    }
    bucket.plan = plan
    bucket.version += 1
    _cache[bucket.key] = plan
    _cache_dirty = true
    store_cache()
}

#: Route `rows x inner x columns`, tuning its bucket once it has earned it.
#:
#: `output` is used as the timing workload when a tuning pass runs, so it
#: holds undefined data when this returns; the caller runs the plan next.
pub fn plan_for(
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool
) -> Plan {
    let forced = forced_plan()
    if forced is not null {
        if forced.config < 0 and mps_possible(rows, inner, columns, trans_a, trans_b) {
            return forced
        }
        if forced.config >= 0 and config_allowed(CONFIGS[forced.config], rows, inner, columns) {
            return forced
        }
        #: Keyed on nothing: a forced run measures the plan it names, and a
        #: shape that cannot run it gets the static plan, never a tuned one.
        return default_plan(rows, inner, columns, trans_a, trans_b)
    }
    let route = route_for(rows, inner, columns, trans_a, trans_b)
    let bucket = route.bucket
    if not route.fixed and not bucket.settled {
        #: Earned by one exact shape, not by the bucket as a whole: a
        #: generation walks a bucket's row counts one after another, each for
        #: a few dozen calls, and pooled, sixteen of them earned passes whose
        #: plan -- often a graph, compiled again for every new row count --
        #: was never paid back: 6.1 s for a 768-wide, 12-layer generation of
        #: 128 tokens against 4.4 s on static plans. A shape that recurs earns
        #: it alone, and its plan is still borrowed by the rest of the bucket.
        route.requests += 1
        route.credit += route.estimate
        let earned = route.requests >= TUNE_MIN_REQUESTS and route.credit >= TUNE_PAYBACK_SECONDS
        if earned or not _LAZY_TUNE {
            tune_bucket(bucket, output, bias, rows, inner, columns, trans_a, trans_b)
        }
    }
    if route.version != bucket.version { route.plan = resolve(route) }
    return route.plan
}

#: The route a shape already has, without measuring anything.
#:
#: Reports the forced plan, else the bucket's tuned plan where it is legal for
#: the shape, else the static heuristic, so profilers can explain a dispatch
#: without changing it.
pub fn planned_backend(
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false,
    precision: str = half.FP32
) -> str {
    if half.takes(rows, inner, columns, 1, precision) { return half.backend_name(precision) }
    let forced = forced_plan()
    if forced is not null {
        let runs = if forced.config < 0 {
            mps_possible(rows, inner, columns, trans_a, trans_b)
        } else {
            config_allowed(CONFIGS[forced.config], rows, inner, columns)
        }
        if runs { return forced.to_str() }
        return default_plan(rows, inner, columns, trans_a, trans_b).to_str()
    }
    load_cache()
    let cached = _cache.get(shape_key(rows, inner, columns, trans_a, trans_b), null)
    if cached is not null and plan_legal(cached, rows, inner, columns, trans_a, trans_b) {
        return cached.to_str()
    }
    return default_plan(rows, inner, columns, trans_a, trans_b).to_str()
}

#: Multiply `a` by `b` into `output`, fusing `bias` and an activation.
#:
#: `epilogue` is 0 for none, 1 for bias, 2 for bias and ReLU, 3 for bias and
#: sigmoid, 4 for bias and tanh.
#:
#: `precision` "fp16" or "bf16" allows the product to round its operands to
#: that type and accumulate in float32 (see `gemm.half`); shapes too small to
#: gain stay in float32.
pub fn dispatch(
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false,
    epilogue: int = 0,
    precision: str = half.FP32
) -> void {
    if rows <= 0 or columns <= 0 { return }
    _amp = precision == half.FP16
    if half.takes(rows, inner, columns, 1, precision) {
        half.encode(a, b, output, rows, inner, columns, trans_a, trans_b, precision)
        if epilogue != 0 {
            kernel_for("float", "split_reduce").dispatch_async(
                [output, output, bias],
                rows * columns,
                [rows * columns, columns, 1, epilogue, 1]
            )
        }
        return
    }
    let plan = plan_for(a, b, output, bias, rows, inner, columns, trans_a, trans_b)
    encode(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, epilogue)
}

#: Run one product on `plan`, whatever the planner would have chosen.
#:
#: For tests and probes that need one particular route -- the padded MPS
#: route on a ragged width, a deep split -- without going through the
#: process-wide `JAITENSOR_GEMM_PLAN`. Raises `ValueError` when the plan
#: cannot run the shape. `partials`, when large enough, holds a split plan's
#: partial sums in place of the shared scratch, for a caller that must own
#: every buffer the product binds.
pub fn dispatch_plan(
    plan: Plan,
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool = false,
    trans_b: bool = false,
    epilogue: int = 0,
    partials: Buffer? = null
) -> void {
    if rows <= 0 or columns <= 0 { return }
    if not plan_legal(plan, rows, inner, columns, trans_a, trans_b) {
        throw ValueError(f"plan {plan.to_str()} cannot run {rows}x{inner}x{columns}")
    }
    _amp = half.default_precision() == half.FP16
    encode(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, epilogue, partials: partials)
}

#: Multiply `batch` pairs of equally shaped matrices in one dispatch.
#:
#: Every matrix in the batch has the same shape and the same transposes, so the
#: tile a threadgroup owns and which matrix it belongs to come out of one
#: threadgroup index and the operands out of one buffer each, `stride_a`,
#: `stride_b` and `stride_out` elements apart. What this saves is the dispatch,
#: and at attention's shapes that is most of the cost: twelve heads times four
#: products times a split reduction was eighty-five dispatches for six
#: gigaflops of work, which the device finishes in under a millisecond.
#:
#: The output must be contiguous — `stride_out` is only honoured by the single
#: dispatch, while the split reduction assumes matrices `rows * columns` apart.
#: `epilogue` is not supported here: a bias would have to say whether it is
#: shared across the batch or one per matrix, and no caller needs either yet.
pub fn dispatch_batched(
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    batch: int,
    stride_a: int,
    stride_b: int,
    trans_a: bool = false,
    trans_b: bool = false,
    precision: str = half.FP32
) -> void {
    if rows <= 0 or columns <= 0 or batch <= 0 { return }
    _amp = precision == half.FP16
    if batch == 1 {
        dispatch(a, b, output, bias, rows, inner, columns, trans_a, trans_b, precision: precision)
        return
    }
    if half.takes(rows, inner, columns, batch, precision) {
        half.encode(
            a,
            b,
            output,
            rows,
            inner,
            columns,
            trans_a,
            trans_b,
            precision,
            batch: batch,
            stride_a: stride_a,
            stride_b: stride_b,
            stride_out: rows * columns
        )
        return
    }
    let one = plan_for(a, b, output, bias, rows, inner, columns, trans_a, trans_b)
    #: A forced thin plan stays thin, so a probe can still time it batched.
    let keep = forced_plan() is not null
    let plan = batched_plan(one, rows, inner, columns, batch, trans_a, trans_b, keep_thin: keep)
    encode(
        plan,
        a,
        b,
        output,
        bias,
        rows,
        inner,
        columns,
        trans_a,
        trans_b,
        0,
        batch: batch,
        stride_a: stride_a,
        stride_b: stride_b,
        stride_out: rows * columns
    )
}

#: Compile every tile configuration so a first timed step pays no compiler cost.
pub fn warmup() -> void {
    let element = element_type()
    for config in CONFIGS { kernel_for(element, config.entry) }
    kernel_for(element, "split_reduce")
}
