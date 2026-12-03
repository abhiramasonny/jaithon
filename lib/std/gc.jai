#: Collector controls for the current isolate: pause budgets for incremental
#: marking, pause statistics, and regions that must not allocate.

#: Raised when code inside a no-allocation region allocates on the managed heap.
#:
#: The allocation itself completes; the error is raised at the next loop back
#: edge of interpreted code or when the region ends, whichever comes first.
#: Raising it closes every open region, so later `no_alloc_end` calls do nothing.
pub class NoAllocError extends Error {
    #: Raise with `message`.
    pub fn init(self, message: str) { Error.init(self, message) }
}

__prim__.gc_bind_errors(NoAllocError)

#: Pause statistics for the current isolate's collector, in microseconds.
#:
#: A pause is one stop of the program by the collector: a whole collection
#: when no budget is set, or one slice of an incremental collection.
pub class GCStats {
    #: Collections finished, incremental or not.
    pub let collections: int
    #: Incremental collections started.
    pub let incremental: int
    #: Pauses recorded.
    pub let pauses: int
    #: Incremental collections that outgrew their heap limit and finished in one pause.
    pub let overruns: int
    #: The longest pause.
    pub let max_pause_us: float
    #: The longest pause in this thread's CPU time, leaving out time the OS ran something else.
    pub let max_pause_cpu_us: float
    #: The 99th percentile pause, to the microsecond.
    pub let p99_pause_us: float
    #: All pauses added together.
    pub let total_pause_us: float
    #: The pause budget in force, 0 when the collector stops the world.
    pub let budget_us: int

    #: Read the statistics from the runtime's dictionary.
    pub fn init(self, d: dict[str, any]) {
        self.collections = d["collections"]
        self.incremental = d["incremental"]
        self.pauses = d["pauses"]
        self.overruns = d["overruns"]
        self.max_pause_us = d["max_pause_us"]
        self.max_pause_cpu_us = d["max_pause_cpu_us"]
        self.p99_pause_us = d["p99_pause_us"]
        self.total_pause_us = d["total_pause_us"]
        self.budget_us = d["budget_us"]
    }
}

#: Collect now and return the bytes freed.
pub fn collect() -> int { return __prim__.gc_collect() }

#: Mark incrementally with no single pause longer than `us` microseconds.
#:
#: The collector then does its marking in slices on allocation and while
#: `std.time.sleep_until_ns` waits, so that a loop at a fixed rate gives the
#: collector its idle time. Sweeping is lazy either way. `0` restores the
#: stop-the-world collector, finishing any collection in progress.
pub fn pause_budget(us: int) -> void { __prim__.gc_pause_budget(us) }

#: Return the pause statistics of the current isolate.
pub fn stats() -> GCStats { return GCStats(__prim__.gc_rt_stats()) }

#: Forget the pauses recorded so far, keeping the collection counts.
#:
#: Call it after start-up so that `stats` describes only the steady state.
pub fn reset_stats() -> void { __prim__.gc_reset_stats() }

#: Start a region in which allocating on the managed heap raises `NoAllocError`.
#:
#: Regions nest. Pair every call with `no_alloc_end`, in a `finally` when the
#: region can raise. Run the code once beforehand so that first-call caches
#: and compiled code already exist.
pub fn no_alloc_begin() -> void { __prim__.gc_no_alloc_begin() }

#: End the innermost region, raising `NoAllocError` if it allocated.
pub fn no_alloc_end() -> void { __prim__.gc_no_alloc_end() }

#: Call `body` inside a no-allocation region and return its result.
pub fn no_alloc(body: fn() -> any) -> any { return __prim__.gc_no_alloc(body) }
