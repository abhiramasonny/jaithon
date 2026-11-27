#: Counter-based random sampling: whole arrays in one dispatch, and the same
#: numbers whatever the machine does with the grid.
#:
#: Every generator here is Philox 4x32-10 — the Random123 one, verified
#: against its published vectors — keyed on `(seed, stream, call)` with the
#: element's own index as the counter. Sample `i` is therefore a pure
#: function of `i`: it does not move when the threadgroup width changes, when
#: the same count is asked for as `[1000]` instead of `[4, 250]`, or when
#: another array was drawn from the generator first. Nothing is carried from
#: one thread to the next, so there is no sequence to keep in order and no
#: state to write back.
#:
#: Why this and not the two generators already in the tree. `std.random`'s
#: `Random` is a host object: every draw is an interpreted xoshiro step and a
#: boxed float, and a million of them is seconds — which is the exact failure
#: this module exists to prevent, and the reason nothing below ever loops on
#: the host over samples. `std.gpu`'s `Buffer.fill_uniform` has the right
#: shape — one dispatch, one thread per value — but gives thread `id` the
#: state `seed + (id + 1) * K` and runs one xorshift64 over it. Two problems.
#: Neighbouring states differ by a constant, and a single three-shift round
#: does not decorrelate that. And xorshift64 is a GF(2)-linear map with no
#: output scramble, so every bit of the stream is a linear function of the
#: seed's bits — which is what MatrixRank and LinearComp in TestU01 are built
#: to catch, and why xoshiro puts a multiply on the way out. It is fine for
#: scratch data and not fine for anything whose moments are looked at. Philox
#: is the cheapest thing that is: ten rounds of two 32x32->64 multiplies, no
#: state, and it passes BigCrush.
#:
#: ```
#: let g = default_rng(7)
#: let x = g.standard_normal([1024, 1024])
#: let y = g.gamma(2.5, 1.0, [1000])
#: let picked = g.choice(1000, 10, replace: false)
#: ```
#:
#: The closed-form distributions run four samples per thread, because one
#: Philox call produces four 32-bit words and Box-Muller turns four words into
#: four normals. The ones with a rejection loop — gamma, and the two discrete
#: ones — run one sample per thread and spend counters privately: the
#: element's coordinates are folded into a key of its own first, so a thread
#: that retries twenty times cannot walk into its neighbour's numbers.
#:
#: A distribution's parameters are host scalars, not arrays. numpy broadcasts
#: them; doing that here would put a second strided read in the inner loop of
#: every sampler to serve a case that is rare. Two draws selected between by
#: a mask compose the same thing.
#:
#: Not here: reordering an array along an axis by sort keys, which is
#: `sorting.jai`'s `argsort` — `permutation`, `shuffle` and `permuted` all
#: call it rather than carrying a second sort network.
import std.random as host_random
from .array import FLOAT32, GROUP, INT32, MAX_EXACT_INT, NDArray
from .array import copy_into, element_count, f32_bits, gather_flat, kernel_of
from .array import require_real
from .reduce import cumsum
from .sorting import argsort
from .random.shader import SOURCE

#: Rounds of the Philox permutation. Ten is the published default and the
#: point at which the generator passes BigCrush; seven is the cheapest that
#: does, and the three-round margin costs six multiplies out of a dispatch
#: that is memory-bound anyway. The shader's loop bound is this number
#: written a second time, because a shader cannot read a Jaithon constant.
pub const PHILOX_ROUNDS = 10

#: Largest population `choice` and `permutation` will order. Beyond this the
#: bitonic network's dispatch count, not the sampling, is the bill — and the
#: INT32 index it hands back stops being exact at `MAX_EXACT_INT` regardless.
pub let MAX_POPULATION = MAX_EXACT_INT

#: Population below which the weighted search stages its CDF in threadgroup
#: memory. 1024 floats is 4 KB of the 32 KB a group may hold, and the tile has
#: to be a compile-time extent, so this number is in the shader too.
pub const TILED_CDF = 1024

#: Selectors for the two sampling kernels. Each has a twin in the shader
#: below for the same reason `PHILOX_ROUNDS` does, and the two lists have to
#: be changed together.
const _UNIFORM = 0
const _NORMAL = 1
const _LOGNORMAL = 2
const _EXPONENTIAL = 3
const _RAYLEIGH = 4
const _WEIBULL = 5
const _PARETO = 6
const _LOGISTIC = 7
const _LAPLACE = 8
const _INTEGERS = 9

const _GAMMA = 0
const _BETA = 1
const _CHISQUARE = 2
const _STUDENT_T = 3
const _POISSON = 4
const _BINOMIAL = 5

#: A counter-based generator: `numpy.random.Generator`, with the counter
#: exposed as a stream rather than hidden in a state vector.
#:
#: Three numbers key every draw. `seed` is the 64-bit Philox key. `stream` is
#: a 32-bit label that selects an independent sequence — two generators with
#: the same seed and different streams share nothing, which is how a worker
#: gets its own randomness without a hand-off. `call` is a counter this object
#: bumps once per draw, so consecutive calls do not repeat; it is the only
#: mutable state, and it is deliberately not part of what "reproducible"
#: means below.
#:
#: What is reproducible: given a seed and a stream, the n-th draw's element i
#: is a fixed number. It does not depend on the shape the draw was asked for,
#: the threadgroup width the device chose, how many elements the previous
#: draws had, or how many other generators exist. `spawn` gives a fresh stream
#: and `Generator(seed, stream)` names one directly.
pub class Generator {
    #: The 64-bit Philox key.
    pub let seed: int
    #: The 32-bit stream label. Independent sequences, not a re-seeding.
    pub let stream: int
    var calls: int

    pub fn init(self, seed: int = 0, stream: int = 0) {
        if stream < 0 or stream > 0xFFFFFFFF {
            throw ValueError(f"a stream is a 32-bit label, got {stream}")
        }
        self.seed = seed
        self.stream = stream
        self.calls = 0
    }

    #: A generator on the same seed and a different stream.
    #:
    #: Independent, and reproducible from the pair alone: `spawn(3)` is the
    #: same sequence whether it was asked for first or thousandth.
    pub fn spawn(self, stream: int) -> Generator { return Generator(self.seed, stream) }

    #: Draws made so far. The call counter that separates them wraps at 2^32,
    #: which is four billion dispatches from this object.
    pub fn draws(self) -> int { return self.calls }

    #: Uniform in `[0, 1)`.
    pub fn random(self, size: any = null) -> NDArray {
        return self._closed(size, _UNIFORM, f32_bits(0.0), f32_bits(1.0), FLOAT32)
    }

    #: Uniform in `[low, high)`.
    pub fn uniform(self, low: float = 0.0, high: float = 1.0, size: any = null) -> NDArray {
        return self._closed(size, _UNIFORM, f32_bits(low), f32_bits(high), FLOAT32)
    }

    #: Standard normal, mean 0 and variance 1.
    pub fn standard_normal(self, size: any = null) -> NDArray {
        return self._closed(size, _NORMAL, f32_bits(0.0), f32_bits(1.0), FLOAT32)
    }

    #: Normal with mean `loc` and standard deviation `scale`.
    pub fn normal(self, loc: float = 0.0, scale: float = 1.0, size: any = null) -> NDArray {
        if scale < 0.0 { throw ValueError(f"a scale cannot be negative, got {scale}") }
        return self._closed(size, _NORMAL, f32_bits(loc), f32_bits(scale), FLOAT32)
    }

    #: Whole numbers in `[low, high)`, or in `[0, low)` when `high` is null.
    #:
    #: The bound is checked against `MAX_EXACT_INT` rather than against 2^31:
    #: storage is float32, so an integer past that point is not a number this
    #: array can hold, and a bound that lets one through is a bound that lies.
    pub fn integers(
        self,
        low: int,
        high: int? = null,
        size: any = null,
        endpoint: bool = false
    ) -> NDArray {
        var first = low
        var last = high ?? low
        if high is null { first = 0 }
        if endpoint { last += 1 }
        if last <= first { throw ValueError(f"integers needs low < high, got [{first}, {last})") }
        if first < -MAX_EXACT_INT or last > MAX_EXACT_INT {
            throw ValueError(f"[{first}, {last}) leaves what float32 stores exactly")
        }
        return self._closed(size, _INTEGERS, first & 0xFFFFFFFF, last - first, INT32)
    }

    #: `integers`, under the name the legacy `RandomState` uses.
    pub fn randint(self, low: int, high: int? = null, size: any = null) -> NDArray {
        return self.integers(low, high, size)
    }

    #: Exponential with mean `scale`.
    pub fn exponential(self, scale: float = 1.0, size: any = null) -> NDArray {
        _require_positive(scale, "scale")
        return self._closed(size, _EXPONENTIAL, f32_bits(scale), 0, FLOAT32)
    }

    #: Rayleigh with mode `scale`; the length of a 2-d standard normal scaled
    #: by it.
    pub fn rayleigh(self, scale: float = 1.0, size: any = null) -> NDArray {
        _require_positive(scale, "scale")
        return self._closed(size, _RAYLEIGH, f32_bits(scale), 0, FLOAT32)
    }

    #: Weibull with shape `a` and unit scale.
    pub fn weibull(self, a: float, size: any = null) -> NDArray {
        _require_positive(a, "a")
        return self._closed(size, _WEIBULL, f32_bits(a), 0, FLOAT32)
    }

    #: Pareto II (Lomax) with shape `a`, which is numpy's `pareto`: the
    #: classical Pareto shifted to start at zero rather than at one.
    pub fn pareto(self, a: float, size: any = null) -> NDArray {
        _require_positive(a, "a")
        return self._closed(size, _PARETO, f32_bits(a), 0, FLOAT32)
    }

    #: Logistic with location `loc` and scale `scale`.
    pub fn logistic(self, loc: float = 0.0, scale: float = 1.0, size: any = null) -> NDArray {
        _require_positive(scale, "scale")
        return self._closed(size, _LOGISTIC, f32_bits(loc), f32_bits(scale), FLOAT32)
    }

    #: Laplace with location `loc` and scale `scale`.
    pub fn laplace(self, loc: float = 0.0, scale: float = 1.0, size: any = null) -> NDArray {
        _require_positive(scale, "scale")
        return self._closed(size, _LAPLACE, f32_bits(loc), f32_bits(scale), FLOAT32)
    }

    #: Log-normal: `exp(normal(mean, sigma))`, so `mean` and `sigma` describe
    #: the logarithm and not the sample.
    pub fn lognormal(self, mean: float = 0.0, sigma: float = 1.0, size: any = null) -> NDArray {
        _require_positive(sigma, "sigma")
        return self._closed(size, _LOGNORMAL, f32_bits(mean), f32_bits(sigma), FLOAT32)
    }

    #: Gamma with shape `shape` and scale `scale`, mean `shape * scale`.
    pub fn gamma(self, shape: float, scale: float = 1.0, size: any = null) -> NDArray {
        _require_positive(shape, "shape")
        _require_positive(scale, "scale")
        return self._reject(size, _GAMMA, f32_bits(shape), f32_bits(scale))
    }

    #: Beta on `[0, 1]`, as the ratio of two gammas.
    pub fn beta(self, a: float, b: float, size: any = null) -> NDArray {
        _require_positive(a, "a")
        _require_positive(b, "b")
        return self._reject(size, _BETA, f32_bits(a), f32_bits(b))
    }

    #: Chi-square with `df` degrees of freedom, mean `df`.
    pub fn chisquare(self, df: float, size: any = null) -> NDArray {
        _require_positive(df, "df")
        return self._reject(size, _CHISQUARE, f32_bits(df), 0)
    }

    #: Student's t with `df` degrees of freedom.
    pub fn standard_t(self, df: float, size: any = null) -> NDArray {
        _require_positive(df, "df")
        return self._reject(size, _STUDENT_T, f32_bits(df), 0)
    }

    #: Poisson counts with mean `lam`.
    pub fn poisson(self, lam: float = 1.0, size: any = null) -> NDArray {
        if lam < 0.0 { throw ValueError(f"a rate cannot be negative, got {lam}") }
        return self._reject(size, _POISSON, f32_bits(lam), 0, INT32)
    }

    #: Binomial counts: successes in `n` trials of probability `p`.
    pub fn binomial(self, n: int, p: float, size: any = null) -> NDArray {
        _require_countable(n)
        if p < 0.0 or p > 1.0 { throw ValueError(f"a probability lies in [0, 1], got {p}") }
        return self._reject(size, _BINOMIAL, f32_bits(float(n)), f32_bits(p), INT32)
    }

    #: Counts over `pvals` categories from `n` trials, one row per draw.
    #:
    #: The last axis of the result is the categories, so `size` names the rows
    #: and the shape is `size + [k]`. `pvals` is a list or a 1-d array and need
    #: not sum to one; the kernel divides by its own total, which is what
    #: keeps the weights on the device.
    pub fn multinomial(self, n: int, pvals: any, size: any = null) -> NDArray {
        _require_countable(n)
        let (weights, owned) = _weight_array(pvals, "pvals")
        defer { if owned { weights.free() } }
        let classes = weights.size()
        if classes == 0 { throw ValueError("multinomial needs at least one category") }
        var shape = _shape_of(size)
        let rows = element_count(shape)
        shape.push(classes)
        let out = NDArray(shape, INT32)
        if rows == 0 { return out }
        let call = self._advance()
        kernel_of(SOURCE, "nrand_multinomial").dispatch_async(
            [out.storage, weights.storage],
            rows,
            [rows, classes, n, self._key(0), self._key(32), self.stream, call]
        )
        return out
    }

    #: Draws from `0..n` when `a` is an int, or from the 1-d array `a`.
    #:
    #: `replace: false` orders the whole population once and takes the front
    #: of it, which is `argsort` on a key array — the same trick with the keys
    #: weighted by `-log(u)/w` when `p` is given, which is the
    #: Efraimidis-Spirakis reservoir. Both are one sort, not `size` passes.
    pub fn choice(self, a: any, size: any = null, replace: bool = true, p: any = null) -> NDArray {
        let population = _population_of(a)
        if population <= 0 { throw ValueError("choice needs a non-empty population") }
        if population > MAX_POPULATION {
            throw ValueError(f"{population} is past what an exact index can name")
        }
        let shape = _shape_of(size)
        let wanted = element_count(shape)
        if not replace and wanted > population {
            throw ValueError(f"{wanted} draws without replacement from {population}")
        }
        let indices = self._indices(population, shape, wanted, replace, p)
        if a is int { return indices }
        defer { indices.free() }
        return gather_flat(a, indices)
    }

    #: A shuffled copy: `0..n` when `a` is an int, or `a` reordered along its
    #: first axis.
    pub fn permutation(self, a: any) -> NDArray {
        if a is int { return self._order(a) }
        if not a is NDArray {
            throw TypeError(f"permutation takes an int or an array, not {type_of(a)}")
        }
        require_real(a, "permutation")
        if a.ndim() == 0 { throw ValueError("a 0-d array has no axis to permute") }
        let order = self._order(a.shape[0])
        defer { order.free() }
        return _take_rows(a, order)
    }

    #: Reorder `a` along its first axis in place.
    pub fn shuffle(self, a: NDArray) -> void {
        let shuffled = self.permutation(a)
        defer { shuffled.free() }
        copy_into(a, shuffled)
    }

    #: A copy with every 1-d slice along `axis` shuffled independently.
    #:
    #: Distinct from `shuffle`, which moves whole rows and keeps each row's
    #: contents together. One `argsort` over a key array of the same shape
    #: does every slice at once.
    pub fn permuted(self, a: NDArray, axis: int = -1) -> NDArray {
        require_real(a, "permuted")
        if a.ndim() == 0 { throw ValueError("a 0-d array has no axis to permute") }
        let at = if axis < 0 { axis + a.ndim() } else { axis }
        if at < 0 or at >= a.ndim() {
            throw ValueError(f"axis {axis} is out of bounds for {a.ndim()} dimensions")
        }
        let out = NDArray(a.shape, a.dtype)
        let width = a.shape[at]
        if a.size() == 0 or width <= 1 {
            copy_into(out, a)
            return out
        }
        let moved = _axis_last(a, at)
        let (work, owned) = _dense(moved)
        defer { if owned { work.free() } }
        let keys = self.random(moved.shape)
        defer { keys.free() }
        let order = argsort(keys, -1)
        defer { order.free() }

        #: When the axis is already last the destination is dense in the same
        #: order the kernel writes, so the permutation lands in `out` directly
        #: and the whole call is one gather. Any other axis pays a strided
        #: copy back through the moved view.
        let direct = at == a.ndim() - 1
        let mixed = if direct { out } else { NDArray(moved.shape, a.dtype) }
        defer { if not direct { mixed.free() } }
        let count = work.size()
        kernel_of(SOURCE, "nrand_take_last").dispatch_async(
            [mixed.storage, work.storage, order.storage],
            count,
            [count, width]
        )
        if not direct { copy_into(_axis_last(out, at), mixed) }
        return out
    }

    #: `random`, under the name the legacy `RandomState` uses.
    pub fn rand(self, shape: list[int] = []) -> NDArray { return self.random(shape) }

    #: `standard_normal`, under the name the legacy `RandomState` uses.
    pub fn randn(self, shape: list[int] = []) -> NDArray { return self.standard_normal(shape) }

    fn _key(self, shift: int) -> int { return self.seed >> shift & 0xFFFFFFFF }

    #: The ordinal of this draw, and the bump that keeps the next one apart.
    fn _advance(self) -> int {
        let at = self.calls & 0xFFFFFFFF
        self.calls += 1
        return at
    }

    fn _closed(self, size: any, dist: int, p0: int, p1: int, dtype: int) -> NDArray {
        let out = NDArray(_shape_of(size), dtype)
        let count = out.size()
        if count == 0 { return out }
        let quads = (count + 3) // 4
        let call = self._advance()
        kernel_of(SOURCE, "nrand_closed").dispatch_async(
            [out.storage],
            quads,
            [count, quads, dist, self._key(0), self._key(32), self.stream, call, p0, p1]
        )
        return out
    }

    fn _reject(self, size: any, dist: int, p0: int, p1: int, dtype: int = FLOAT32) -> NDArray {
        let out = NDArray(_shape_of(size), dtype)
        let count = out.size()
        if count == 0 { return out }
        let call = self._advance()
        kernel_of(SOURCE, "nrand_reject").dispatch_async(
            [out.storage],
            count,
            [count, dist, self._key(0), self._key(32), self.stream, call, p0, p1]
        )
        return out
    }

    #: The four ways to pick indices, split by replacement and weighting.
    fn _indices(
        self,
        population: int,
        shape: list[int],
        wanted: int,
        replace: bool,
        p: any
    ) -> NDArray {
        if p is null {
            if replace { return self.integers(0, population, shape) }
            return self._front(self.random([population]), shape, wanted)
        }
        let (weights, owned) = _weight_array(p, "p")
        defer { if owned { weights.free() } }
        if weights.size() != population {
            throw ValueError(f"{weights.size()} weights for a population of {population}")
        }
        if replace { return self._weighted(weights, population, shape) }
        return self._front(self._reservoir(weights), shape, wanted)
    }

    #: Indices drawn from a weighted population, by bisecting a scanned CDF.
    #:
    #: The scan is float32, so a population whose weights span more than seven
    #: decades loses the small ones into the running total. That is the same
    #: bound every accumulation in this package carries and not a choice made
    #: here.
    fn _weighted(self, weights: NDArray, population: int, shape: list[int]) -> NDArray {
        let cdf = cumsum(weights, 0)
        defer { cdf.free() }
        let out = NDArray(shape, INT32)
        let count = out.size()
        if count == 0 { return out }
        let call = self._advance()
        if population <= TILED_CDF {
            let padded = (count + GROUP - 1) // GROUP * GROUP
            kernel_of(SOURCE, "nrand_search_tiled").dispatch_async(
                [out.storage, cdf.storage],
                padded,
                [count, population, self._key(0), self._key(32), self.stream, call],
                GROUP
            )
            return out
        }
        kernel_of(SOURCE, "nrand_search").dispatch_async(
            [out.storage, cdf.storage],
            count,
            [count, population, self._key(0), self._key(32), self.stream, call]
        )
        return out
    }

    #: One Efraimidis-Spirakis key per member of the population.
    fn _reservoir(self, weights: NDArray) -> NDArray {
        let count = weights.size()
        let keys = NDArray([count], FLOAT32)
        if count == 0 { return keys }
        let call = self._advance()
        kernel_of(SOURCE, "nrand_reservoir").dispatch_async(
            [keys.storage, weights.storage],
            count,
            [count, self._key(0), self._key(32), self.stream, call]
        )
        return keys
    }

    #: The `wanted` smallest keys' positions, shaped like the request. Takes
    #: ownership of `keys`.
    #:
    #: One sort of the whole population and a prefix of it, not `wanted`
    #: passes: a partial sort would win only when `wanted` is a small fraction
    #: of the population, and the network is already the cheapest full
    #: ordering this package has.
    fn _front(self, keys: NDArray, shape: list[int], wanted: int) -> NDArray {
        defer { keys.free() }
        let order = argsort(keys, 0)
        defer { order.free() }
        let out = NDArray(shape, INT32)
        if wanted == 0 { return out }
        copy_into(out.view([wanted], [1], 0), order.view([wanted], [1], 0))
        return out
    }

    #: A random permutation of `0..n`, as the order that sorts random keys.
    fn _order(self, n: int) -> NDArray {
        if n < 0 { throw ValueError(f"a population cannot be negative, got {n}") }
        if n > MAX_POPULATION { throw ValueError(f"{n} is past what an exact index can name") }
        let keys = self.random([n])
        defer { keys.free() }
        return argsort(keys, 0)
    }
}

#: A generator on `seed`, or on host entropy when none is given.
#:
#: The entropy path is the one place this module touches `std.random`: one
#: 64-bit draw from the host generator, which is exactly the workload a host
#: generator is good at.
pub fn default_rng(seed: int? = null, stream: int = 0) -> Generator {
    return Generator(seed ?? host_random.next_int(), stream)
}

var _default = default_rng()

#: The generator the module-level functions draw from.
pub fn default_generator() -> Generator { return _default }

#: Re-seed the module-level generator, as `numpy.random.seed` does.
#:
#: This replaces it rather than rewinding one: a counter-based generator has
#: no state to rewind, and a fresh object is what makes the next call the
#: first call again.
pub fn seed(value: int) -> void { _default = Generator(value) }

#: Uniform in `[0, 1)` from the module-level generator.
pub fn random(size: any = null) -> NDArray { return _default.random(size) }

#: Uniform in `[low, high)` from the module-level generator.
pub fn uniform(low: float = 0.0, high: float = 1.0, size: any = null) -> NDArray {
    return _default.uniform(low, high, size)
}

#: Standard normal from the module-level generator.
pub fn standard_normal(size: any = null) -> NDArray { return _default.standard_normal(size) }

#: Normal from the module-level generator.
pub fn normal(loc: float = 0.0, scale: float = 1.0, size: any = null) -> NDArray {
    return _default.normal(loc, scale, size)
}

#: Whole numbers in `[low, high)` from the module-level generator.
pub fn integers(low: int, high: int? = null, size: any = null, endpoint: bool = false) -> NDArray {
    return _default.integers(low, high, size, endpoint)
}

#: `integers`, under the legacy name.
pub fn randint(low: int, high: int? = null, size: any = null) -> NDArray {
    return _default.integers(low, high, size)
}

#: Exponential from the module-level generator.
pub fn exponential(scale: float = 1.0, size: any = null) -> NDArray {
    return _default.exponential(scale, size)
}

#: Rayleigh from the module-level generator.
pub fn rayleigh(scale: float = 1.0, size: any = null) -> NDArray {
    return _default.rayleigh(scale, size)
}

#: Weibull from the module-level generator.
pub fn weibull(a: float, size: any = null) -> NDArray { return _default.weibull(a, size) }

#: Pareto II from the module-level generator.
pub fn pareto(a: float, size: any = null) -> NDArray { return _default.pareto(a, size) }

#: Logistic from the module-level generator.
pub fn logistic(loc: float = 0.0, scale: float = 1.0, size: any = null) -> NDArray {
    return _default.logistic(loc, scale, size)
}

#: Laplace from the module-level generator.
pub fn laplace(loc: float = 0.0, scale: float = 1.0, size: any = null) -> NDArray {
    return _default.laplace(loc, scale, size)
}

#: Log-normal from the module-level generator.
pub fn lognormal(mean: float = 0.0, sigma: float = 1.0, size: any = null) -> NDArray {
    return _default.lognormal(mean, sigma, size)
}

#: Gamma from the module-level generator.
pub fn gamma(shape: float, scale: float = 1.0, size: any = null) -> NDArray {
    return _default.gamma(shape, scale, size)
}

#: Beta from the module-level generator.
pub fn beta(a: float, b: float, size: any = null) -> NDArray { return _default.beta(a, b, size) }

#: Chi-square from the module-level generator.
pub fn chisquare(df: float, size: any = null) -> NDArray { return _default.chisquare(df, size) }

#: Student's t from the module-level generator.
pub fn standard_t(df: float, size: any = null) -> NDArray { return _default.standard_t(df, size) }

#: Poisson from the module-level generator.
pub fn poisson(lam: float = 1.0, size: any = null) -> NDArray { return _default.poisson(lam, size) }

#: Binomial from the module-level generator.
pub fn binomial(n: int, p: float, size: any = null) -> NDArray {
    return _default.binomial(n, p, size)
}

#: Multinomial from the module-level generator.
pub fn multinomial(n: int, pvals: any, size: any = null) -> NDArray {
    return _default.multinomial(n, pvals, size)
}

#: Choice from the module-level generator.
pub fn choice(a: any, size: any = null, replace: bool = true, p: any = null) -> NDArray {
    return _default.choice(a, size, replace, p)
}

#: Permutation from the module-level generator.
pub fn permutation(a: any) -> NDArray { return _default.permutation(a) }

#: In-place shuffle by the module-level generator.
pub fn shuffle(a: NDArray) -> void { _default.shuffle(a) }

#: Per-slice shuffle by the module-level generator.
pub fn permuted(a: NDArray, axis: int = -1) -> NDArray { return _default.permuted(a, axis) }

#: `random`, under the legacy name.
pub fn rand(shape: list[int] = []) -> NDArray { return _default.random(shape) }

#: `standard_normal`, under the legacy name.
pub fn randn(shape: list[int] = []) -> NDArray { return _default.standard_normal(shape) }

#: The shape a `size` argument asks for.
#:
#: A null size gives a 0-d array rather than a float. Every other array-valued
#: call in this package stays on the device until something asks for a value,
#: and a scalar draw that synchronised would be the one exception.
fn _shape_of(size: any) -> list[int] {
    if size is null { return [] }
    if size is int {
        if size < 0 { throw ValueError(f"a size cannot be negative, got {size}") }
        return [size]
    }
    if size is list { return [extent for extent in size] }
    if size is tuple { return [extent for extent in size] }
    throw TypeError(f"a size is an int, a list of ints or null, not {type_of(size)}")
}

#: A trial count both the kernel's uint scalar and a float32 result can hold.
fn _require_countable(n: int) -> void {
    if n < 0 { throw ValueError(f"a trial count cannot be negative, got {n}") }
    if n > MAX_EXACT_INT { throw ValueError(f"{n} trials leaves what float32 counts exactly") }
}

fn _require_positive(value: float, name: str) -> void {
    if not value > 0.0 { throw ValueError(f"{name} must be positive, got {value}") }
}

#: Weights as a dense 1-d float array, from a list or an existing array.
#:
#: A list is validated as it is converted; an array is trusted, because
#: checking it would mean a download and the caller that built it on the
#: device is exactly the caller who cannot afford one.
fn _weight_array(weights: any, name: str) -> (NDArray, bool) {
    if weights is NDArray {
        if weights.ndim() != 1 { throw ValueError(f"{name} is a 1-d array") }
        require_real(weights, name)
        #: A scanned CDF and a division by a weight both need real float
        #: slots; an integer dtype would round the scan on its way back in.
        if weights.dtype != FLOAT32 or not weights.is_contiguous() or weights.offset != 0 {
            return (weights.astype(FLOAT32), true)
        }
        return (weights, false)
    }
    if not weights is list { throw TypeError(f"{name} is a list of floats or a 1-d array") }
    var values: list[float] = []
    var total = 0.0
    for item in weights {
        let value = float(item)
        if value < 0.0 { throw ValueError(f"{name} cannot hold the negative weight {value}") }
        total += value
        values.push(value)
    }
    if not total > 0.0 { throw ValueError(f"{name} must hold some positive weight") }
    let out = NDArray([values.len()], FLOAT32)
    out.upload(values)
    return (out, true)
}

fn _population_of(a: any) -> int {
    if a is int { return a }
    if not a is NDArray { throw TypeError(f"choice takes an int or an array, not {type_of(a)}") }
    require_real(a, "choice")
    if a.ndim() != 1 { throw ValueError(f"choice draws from a 1-d array, not {a.ndim()} axes") }
    return a.shape[0]
}

#: `a` as a dense array starting at slot zero, and whether that cost an
#: allocation the caller now owns. `array.jai` keeps its own copy of this
#: private, and the flag is the only honest way to say which of the two
#: happened.
fn _dense(a: NDArray) -> (NDArray, bool) {
    if a.offset == 0 and a.is_contiguous() { return (a, false) }
    return (a.copy(), true)
}

#: A view of `a` with `at` moved to the end, so a per-slice kernel always
#: walks a contiguous fast axis. The same move `sorting.jai` makes.
fn _axis_last(a: NDArray, at: int) -> NDArray {
    if at == a.ndim() - 1 { return a }
    var shape: list[int] = []
    var strides: list[int] = []
    for axis in 0..a.ndim() {
        if axis == at { continue }
        shape.push(a.shape[axis])
        strides.push(a.strides[axis])
    }
    shape.push(a.shape[at])
    strides.push(a.strides[at])
    return a.view(shape, strides, a.offset)
}

#: `a` with its first axis reordered by `index`.
#:
#: The wide path needs the row length to divide by four, which is what makes a
#: row boundary a quad boundary on both sides; anything else goes scalar.
fn _take_rows(a: NDArray, index: NDArray) -> NDArray {
    let out = NDArray(a.shape, a.dtype)
    let rows = a.shape[0]
    if rows == 0 or a.size() == 0 { return out }
    let (source, owned) = _dense(a)
    defer { if owned { source.free() } }
    let width = a.size() // rows
    if width % 4 == 0 {
        let quads = width // 4
        kernel_of(SOURCE, "nrand_rows4").dispatch_async(
            [out.storage, source.storage, index.storage],
            rows * quads,
            [rows * quads, quads]
        )
        return out
    }
    kernel_of(SOURCE, "nrand_rows").dispatch_async(
        [out.storage, source.storage, index.storage],
        rows * width,
        [rows * width, width]
    )
    return out
}
