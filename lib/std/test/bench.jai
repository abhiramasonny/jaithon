import std.algo.stat as stat
import std.math as math
from std.fmt import fixed
from std.time import Instant
from std.test.result import _duration_of

#: How many samples `benchmark` and `compare` take when not told otherwise.
pub const DEFAULT_ITERATIONS: int = 1000

#: The timings of one benchmarked body.
#:
#: Mean and median disagree when the distribution is skewed, which timing
#: data almost always is; a mean well above the median means the run was
#: interrupted, and the median is the honest number.
pub class BenchmarkResult {
    #: The name the benchmark was given.
    pub let name: str

    #: How many samples were taken.
    pub let iterations: int

    #: Every sample, in seconds, in the order measured.
    pub let samples: list[float]

    #: Build a result from the seconds each sample took.
    pub fn init(self, name: str, samples: list[float]) {
        if samples.len() == 0 { throw ValueError(f"benchmark {repr(name)} took no samples") }
        self.name = name
        self.samples = samples
        self.iterations = samples.len()
    }

    #: The arithmetic mean of the samples, in seconds.
    pub fn mean(self) -> float { return math.mean(self.samples) }

    #: The median sample, in seconds.
    pub fn median(self) -> float { return stat.median(self.samples) }

    #: The fastest sample, in seconds — the closest thing to the true cost.
    pub fn fastest(self) -> float {
        let (lowest, _highest) = stat.min_max(self.samples)
        return lowest
    }

    #: The slowest sample, in seconds.
    pub fn slowest(self) -> float {
        let (_lowest, highest) = stat.min_max(self.samples)
        return highest
    }

    #: The sample standard deviation, in seconds; 0.0 for a single sample.
    pub fn deviation(self) -> float {
        if self.samples.len() < 2 { return 0.0 }
        return stat.stdev(self.samples)
    }

    #: How many times the body would run in a second, at the median.
    pub fn per_second(self) -> float {
        let middle = self.median()
        if middle <= 0.0 { return 0.0 }
        return 1.0 / middle
    }

    #: Return the one-line report: mean, median, range and spread.
    pub fn to_str(self) -> str {
        let parts = [
            f"mean {_duration_of(self.mean())}",
            f"median {_duration_of(self.median())}",
            f"min {_duration_of(self.fastest())}",
            f"max {_duration_of(self.slowest())}",
            f"sd {_duration_of(self.deviation())}",
        ]
        return f"{self.name}: " + ", ".join(parts) + f" ({self.iterations} runs)"
    }

    #: Print `to_str`.
    pub fn print(self) -> void { print(self.to_str()) }

    fn __str__(self) -> str { return self.to_str() }
}

#: Two benchmarks measured against each other.
pub class Comparison {
    #: The first implementation's timings.
    pub let first: BenchmarkResult

    #: The second implementation's timings.
    pub let second: BenchmarkResult

    #: Pair two results measured over the same interleaved rounds.
    pub fn init(self, first: BenchmarkResult, second: BenchmarkResult) {
        self.first = first
        self.second = second
    }

    #: How many times faster the winner is, at the median. Never below 1.0.
    pub fn speedup(self) -> float {
        let quicker = self.first.median()
        let slower = self.second.median()
        if quicker <= 0.0 or slower <= 0.0 { return 1.0 }
        if quicker < slower { return slower / quicker }
        return quicker / slower
    }

    #: The name of the faster implementation, at the median.
    pub fn winner(self) -> str {
        if self.first.median() <= self.second.median() { return self.first.name }
        return self.second.name
    }

    #: Return both lines of timings and the verdict.
    pub fn to_str(self) -> str {
        return self.first.to_str() +
            "\n" +
            self.second.to_str() +
            "\n" +
            f"{self.winner()} is {fixed(self.speedup(), 2)}x faster at the median"
    }

    #: Print `to_str`.
    pub fn print(self) -> void { print(self.to_str()) }

    fn __str__(self) -> str { return self.to_str() }
}

# --- Benchmarking --------------------------------------------------------------

#: Time `body` over `iterations` samples and report the distribution.
#:
#: A warmup phase runs unmeasured first, since first-call costs — init, cold
#: caches, branch prediction — would otherwise land on sample one. Defaults
#: to a tenth of `iterations`, capped at 100.
#:
#: `batch` runs the body `batch` times per sample and divides, so bodies
#: faster than the clock's resolution can still be measured.
#:
#: ```
#: let result = benchmark("addition", fn() { let _sum = 1 + 1 }, 50)
#: result.iterations         # 50
#: result.median() >= 0.0    # true
#: ```
pub fn benchmark(
    name: str,
    body: fn() -> any,
    iterations: int = DEFAULT_ITERATIONS,
    warmup: int? = null,
    batch: int = 1
) -> BenchmarkResult {
    _check_run(iterations, batch)
    _warm(body, warmup ?? _default_warmup(iterations))
    let samples: list[float] = []
    for _round in 0..iterations { samples.push(_time_batch(body, batch)) }
    return BenchmarkResult(name, samples)
}

#: Time two implementations against each other and report which is faster.
#:
#: Measured in alternating rounds rather than back-to-back, so machine drift
#: (a core clocking down, a collector pause) is split between them instead of
#: all charged to whichever ran during it.
#:
#: ```
#: let verdict = compare("a", fn() { let _x = 1 }, "b", fn() { let _y = 2 }, 20)
#: verdict.speedup() >= 1.0    # true
#: ```
pub fn compare(
    first_name: str,
    first: fn() -> any,
    second_name: str,
    second: fn() -> any,
    iterations: int = DEFAULT_ITERATIONS,
    warmup: int? = null,
    batch: int = 1
) -> Comparison {
    _check_run(iterations, batch)
    let rounds = warmup ?? _default_warmup(iterations)
    _warm(first, rounds)
    _warm(second, rounds)
    let first_samples: list[float] = []
    let second_samples: list[float] = []
    for _round in 0..iterations {
        first_samples.push(_time_batch(first, batch))
        second_samples.push(_time_batch(second, batch))
    }
    return Comparison(
        BenchmarkResult(first_name, first_samples),
        BenchmarkResult(second_name, second_samples)
    )
}

fn _check_run(iterations: int, batch: int) -> void {
    if iterations <= 0 { throw ValueError(f"iterations must be positive, got {iterations}") }
    if batch <= 0 { throw ValueError(f"batch must be positive, got {batch}") }
}

fn _default_warmup(iterations: int) -> int {
    let tenth = iterations // 10
    if tenth < 1 { return 1 }
    if tenth > 100 { return 100 }
    return tenth
}

fn _warm(body: fn() -> any, rounds: int) -> void {
    if rounds < 0 { throw ValueError(f"warmup must be non-negative, got {rounds}") }
    for _round in 0..rounds { body() }
}

fn _time_batch(body: fn() -> any, batch: int) -> float {
    let start = Instant.now()
    for _run in 0..batch { body() }
    return start.elapsed().to_seconds() / batch
}
