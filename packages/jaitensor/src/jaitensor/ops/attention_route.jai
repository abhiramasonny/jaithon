#: Which route a recorded multi-head attention trains on, measured per shape.
#:
#: A half-precision training pass has up to three routes: the float32 MMA
#: kernels (`fp32`, always legal, and always permitted since half precision is
#: only a permission), half GEMMs around a float32 softmax (`gemm`) and the
#: fused flash kernels (`flash`). Which is fastest depends on the shape, and
#: no fixed bound held: a 4096-row bound on the GEMM route kept 1024 rows over
#: 16 heads on flash, which measured 15% slower, and at head width 128 float32
#: beat both half routes. So each shape runs the
#: static rule (`gemm_attention_ok`, then `half_attention_ok`) until it has
#: earned a timing pass, and from then on the route that pass chose.
#:
#: A shape earns its pass the way a GEMM bucket does (see `gemm.jai`): after
#: `TUNE_MIN_REQUESTS` calls and an estimated amount of attention work that
#: pays back the pass. The pass times a forward and backward of every legal
#: route on filled inputs of the shape, in alternating order, within
#: `TUNE_BUDGET_SECONDS`, and a route replaces the static one only when it is
#: `TUNE_MARGIN` faster. The answer is cached per device, kernel digest,
#: precision pair and exact shape in `~/.cache/jaithon/attention-routes.tsv`.
#:
#: `JAITENSOR_ATTN_CACHE` overrides the cache path, `JAITENSOR_ATTN_ROUTE`
#: forces one route (`fp32`, `gemm` or `flash`; a shape that cannot take it
#: gets the static route), `JAITENSOR_ATTN_LAZY_TUNE=0` tunes a shape on its
#: first call, and `JAITENSOR_AUTOTUNE=0` keeps the static rule.
#: `JAITENSOR_AUTOTUNE_VERBOSE=1` prints every pass. `reload_attention_routes`
#: rereads all of them.
import std.gpu as gpu
from std.io import Path
from std.os import env, home_dir
from std.time import Instant
from ..tensor import Tensor
from .attention_half import route_sources_digest

pub let WIDE = 0
pub let GEMM = 1
pub let FLASH = 2

let NAMES = ["fp32", "gemm", "flash"]

let TUNE_MIN_REQUESTS = 3
let TUNE_PAYBACK_SECONDS = 0.1
let TUNE_BUDGET_SECONDS = 0.3
let TUNE_MIN_SECONDS = 0.004
let TUNE_MAX_REPEATS = 64
let TUNE_ROUNDS = 3
let TUNE_WARM_SECONDS = 0.02
let TUNE_ABANDON = 2.0
let TUNE_MARGIN = 1.05
let TUNE_MAX_ATTEMPTS = 3

let CALL_FLOOR_SECONDS = 0.00008
let FLOPS_PER_SCORE_LANE = 14.0
let ASSUMED_FLOPS = 4.0e12

#: The name a route is cached and forced under.
pub fn route_name(route: int) -> str { return NAMES[route] }

fn route_named(name: str) -> int {
    for (index, known) in NAMES.enumerate() { if known == name { return index } }
    return -1
}

#: One exact training shape and what it runs.
pub class AttentionShape {
    pub let seq: int
    pub let kv_seq: int
    pub let heads: int
    pub let hd: int
    pub let causal: bool
    pub let precision: int
    pub let backward: int
    pub let legal: list[int]
    pub let static_route: int
    pub let key: str
    pub let estimate: float
    pub var route: int
    pub var settled: bool
    pub var requests: int
    pub var credit: float
    pub var attempts: int

    pub fn init(
        self,
        seq: int,
        kv_seq: int,
        heads: int,
        hd: int,
        causal: bool,
        precision: int,
        backward: int,
        legal: list[int],
        static_route: int,
        key: str
    ) {
        self.seq = seq
        self.kv_seq = kv_seq
        self.heads = heads
        self.hd = hd
        self.causal = causal
        self.precision = precision
        self.backward = backward
        self.legal = legal
        self.static_route = static_route
        self.key = key
        let work = FLOPS_PER_SCORE_LANE * float(heads) * float(seq) * float(kv_seq) * float(hd)
        self.estimate = max(CALL_FLOOR_SECONDS, work / ASSUMED_FLOPS)
        self.route = static_route
        self.settled = legal.len() <= 1
        self.requests = 0
        self.credit = 0.0
        self.attempts = 0
    }

    pub fn matches(
        self,
        seq: int,
        kv_seq: int,
        heads: int,
        hd: int,
        causal: bool,
        precision: int,
        backward: int
    ) -> bool {
        return self.seq == seq and
            self.kv_seq == kv_seq and
            self.heads == heads and
            self.hd == hd and
            self.causal == causal and
            self.precision == precision and
            self.backward == backward
    }

    #: Whether this shape's calls have paid for a timing pass.
    pub fn earned(self) -> bool {
        return self.requests >= TUNE_MIN_REQUESTS and self.credit >= TUNE_PAYBACK_SECONDS
    }
}

var _shapes: dict[int, AttentionShape] = {}
var _memo_key = -1
var _memo: AttentionShape? = null
var _cache: dict[str, str] = {}
var _cache_loaded = false
var _settings_read = false
var _forced = -1
var _autotune = true
var _lazy = true
var _verbose = false
var _epoch = ""

fn read_settings() -> void {
    if _settings_read { return }
    let text = env("JAITENSOR_ATTN_ROUTE")
    if text is not null and text.len() > 0 {
        let named = route_named(text)
        if named < 0 {
            throw ValueError(f"JAITENSOR_ATTN_ROUTE={text} names no route; expected fp32, gemm or flash")
        }
        _forced = named
    }
    _autotune = (env("JAITENSOR_AUTOTUNE") ?? "1") != "0"
    _lazy = (env("JAITENSOR_ATTN_LAZY_TUNE") ?? "1") != "0"
    _verbose = (env("JAITENSOR_AUTOTUNE_VERBOSE") ?? "0") != "0"
    _settings_read = true
}

#: Forget every route and request count this process holds, and read the
#: environment and the route cache again on the next recorded attention.
pub fn reload_attention_routes() -> void {
    _shapes = {}
    _memo_key = -1
    _memo = null
    _cache = {}
    _cache_loaded = false
    _settings_read = false
    _forced = -1
}

fn cache_path() -> Path {
    let override = env("JAITENSOR_ATTN_CACHE")
    if override is not null { return Path(override) }
    return Path(home_dir()).join(".cache", "jaithon", "attention-routes.tsv")
}

fn epoch() -> str {
    if _epoch.len() > 0 { return _epoch }
    let policy = f"policy=1|{TUNE_MARGIN}|{TUNE_ROUNDS}|{TUNE_MIN_SECONDS}"
    _epoch = f"{(route_sources_digest() ^ hash(policy)) & 0x7FFFFFFFFFFF}"
    return _epoch
}

fn read_rows(path: Path) -> dict[str, str] {
    var rows: dict[str, str] = {}
    if not path.exists() { return rows }
    for line in path.read_text().split("\n") {
        if line.len() == 0 { continue }
        let parts = line.rsplit("\t", 1)
        if parts.len() == 2 and route_named(parts[1]) >= 0 { rows[parts[0]] = parts[1] }
    }
    return rows
}

fn load_cache() -> void {
    if _cache_loaded { return }
    _cache_loaded = true
    try {
        _cache = read_rows(cache_path())
    } catch _error: Error {
        _cache = {}
    }
}

fn store(key: str, route: int) -> void {
    _cache[key] = route_name(route)
    let path = cache_path()
    var merged: dict[str, str] = {}
    try {
        merged = read_rows(path)
    } catch _error: Error {
        merged = {}
    }
    for (row, name) in _cache.items() { merged[row] = name }
    var text = ""
    for (row, name) in merged.items() { text = text + row + "\t" + name + "\n" }
    try {
        path.parent().mkdir(parents: true, exist_ok: true)
        path.write_text(text)
    } catch _error: Error {
        return
    }
}

fn memo_key(
    seq: int,
    kv_seq: int,
    heads: int,
    hd: int,
    causal: bool,
    precision: int,
    backward: int
) -> int {
    const MASK = 0xFFFFFFFFFFFF
    var key = seq *% 6291469 +% kv_seq & MASK
    key = key *% 6291469 +% heads & MASK
    key = key *% 6291469 +% hd & MASK
    key = key * 2 + (if causal { 1 } else { 0 })
    return key * 16 + precision * 4 + backward
}

#: The shape already known for these numbers, without building anything.
pub fn known_shape(
    seq: int,
    kv_seq: int,
    heads: int,
    hd: int,
    causal: bool,
    precision: int,
    backward: int
) -> AttentionShape? {
    let bits = memo_key(seq, kv_seq, heads, hd, causal, precision, backward)
    let remembered = _memo
    if remembered is not null and
        _memo_key == bits and
        remembered.matches(seq, kv_seq, heads, hd, causal, precision, backward) {
        return remembered
    }
    let found = _shapes.get(bits, null)
    if found is not null and found.matches(seq, kv_seq, heads, hd, causal, precision, backward) {
        _memo_key = bits
        _memo = found
        return found
    }
    return null
}

#: Register a shape with the routes it may take and the one the static rule
#: gives it, picking up a cached choice when there is one.
pub fn new_shape(
    seq: int,
    kv_seq: int,
    heads: int,
    hd: int,
    causal: bool,
    precision: int,
    backward: int,
    legal: list[int],
    static_route: int
) -> AttentionShape {
    read_settings()
    load_cache()
    let flag = if causal { 1 } else { 0 }
    let key = f"{gpu.device_name()}\tv{epoch()}\t{precision}\t{backward}\t{seq}\t{kv_seq}\t{heads}\t{hd}\t{flag}"
    let shape = AttentionShape(seq, kv_seq, heads, hd, causal, precision, backward, legal, static_route, key)
    let cached = _cache.get(key, null)
    if cached is not null {
        let route = route_named(cached)
        if legal.contains(route) { shape.route = route }
        shape.settled = true
    }
    if not _autotune { shape.settled = true }
    if _forced >= 0 {
        shape.route = if legal.contains(_forced) { _forced } else { static_route }
        shape.settled = true
    }
    if _shapes.len() >= 4096 { _shapes = {} }
    let bits = memo_key(seq, kv_seq, heads, hd, causal, precision, backward)
    _shapes[bits] = shape
    _memo_key = bits
    _memo = shape
    return shape
}

#: The route `shape` runs on this call, timing its routes first when it has
#: earned that. `step(route, q, k, v)` runs one forward and backward of the
#: shape on `route` and releases everything it made.
pub fn route_for(shape: AttentionShape, step: fn(int, Tensor, Tensor, Tensor) -> void) -> int {
    if shape.settled { return shape.route }
    shape.requests += 1
    shape.credit += shape.estimate
    if shape.earned() or not _lazy { tune(shape, step) }
    return shape.route
}

fn filled(shape: list[int], seed: int) -> Tensor {
    let tensor = Tensor(shape)
    tensor.buffer().fill_uniform(-1.0, 1.0, seed)
    tensor.requires_grad = true
    return tensor
}

fn timed(step: fn(int, Tensor, Tensor, Tensor) -> void, route: int, q: Tensor, k: Tensor, v: Tensor, repeats: int) -> float {
    gpu.synchronize()
    let started = Instant.now()
    for _repeat in 0..repeats { step(route, q, k, v) }
    gpu.synchronize()
    return started.elapsed().to_seconds() / float(repeats)
}

fn tune(shape: AttentionShape, step: fn(int, Tensor, Tensor, Tensor) -> void) -> void {
    shape.settled = true
    gpu.synchronize()
    let opening = Instant.now()
    let dim = shape.heads * shape.hd
    let q = filled([shape.seq, dim], 0x5EED)
    let k = filled([shape.kv_seq, dim], 0x5EED + 1)
    let v = filled([shape.kv_seq, dim], 0x5EED + 2)
    let routes = shape.legal
    var best_seen: list[float] = [-1.0 for _route in routes]
    var alive: list[bool] = [true for _route in routes]
    var repeats = 1
    try {
        for (index, route) in routes.enumerate() {
            try {
                step(route, q, k, v)
            } catch _error: Error {
                alive[index] = false
            }
        }
        let warm = Instant.now()
        var first = 0
        for (index, route) in routes.enumerate() { if route == shape.static_route { first = index } }
        while alive[first] and warm.elapsed().to_seconds() < TUNE_WARM_SECONDS {
            step(routes[first], q, k, v)
            gpu.synchronize()
        }
        let each = if alive[first] { timed(step, routes[first], q, k, v, 1) } else { 0.001 }
        if each > 0.0 { repeats = max(1, min(TUNE_MAX_REPEATS, int(TUNE_MIN_SECONDS / each) + 1)) }
        var out_of_time = false
        for round in 0..TUNE_ROUNDS {
            for position in 0..routes.len() {
                let index = if round % 2 == 0 { position } else { routes.len() - 1 - position }
                if not alive[index] { continue }
                if opening.elapsed().to_seconds() >= TUNE_BUDGET_SECONDS {
                    out_of_time = true
                    break
                }
                var seconds = 0.0
                try {
                    seconds = timed(step, routes[index], q, k, v, repeats)
                } catch _error: Error {
                    alive[index] = false
                    continue
                }
                if _verbose {
                    print(f"attn tune {shape.seq}x{shape.kv_seq} h{shape.heads} hd{shape.hd} c={shape.causal} r{round} {route_name(routes[index])} {seconds * 1000.0:.4f} ms")
                }
                if best_seen[index] < 0.0 or seconds < best_seen[index] { best_seen[index] = seconds }
            }
            var fastest = -1.0
            for index in 0..routes.len() {
                if alive[index] and best_seen[index] >= 0.0 and (fastest < 0.0 or best_seen[index] < fastest) {
                    fastest = best_seen[index]
                }
            }
            for index in 0..routes.len() {
                if best_seen[index] < 0.0 or best_seen[index] > fastest * TUNE_ABANDON { alive[index] = false }
            }
            if out_of_time { break }
        }
    } catch error: Error {
        for tensor in [q, k, v] { tensor.free() }
        throw error
    }
    for tensor in [q, k, v] { tensor.free() }
    var measured = 0
    var best = shape.static_route
    var best_time = -1.0
    var static_time = -1.0
    for (index, route) in routes.enumerate() {
        let seconds = best_seen[index]
        if seconds < 0.0 { continue }
        measured += 1
        if route == shape.static_route { static_time = seconds }
        if best_time < 0.0 or seconds < best_time {
            best = route
            best_time = seconds
        }
    }
    if measured < 2 {
        shape.attempts += 1
        shape.requests = 0
        shape.credit = 0.0
        shape.settled = shape.attempts >= TUNE_MAX_ATTEMPTS
        return
    }
    if static_time > 0.0 and best_time * TUNE_MARGIN > static_time { best = shape.static_route }
    shape.route = best
    if _verbose {
        let spent = opening.elapsed().to_seconds() * 1000.0
        print(f"attn tune {shape.seq}x{shape.kv_seq} h{shape.heads} hd{shape.hd} c={shape.causal} chose {route_name(best)} after {spent:.0f} ms, {repeats} repeats a sample")
    }
    store(shape.key, best)
}
