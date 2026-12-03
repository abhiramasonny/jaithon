#: Kernels written in Jaithon: typed arrays in CPU or GPU shared memory, `@kernel` functions
#: compiled to Metal and to the typed tier, and asynchronous `launch` with automatic waits.
from std.linalg import vec2, vec3, vec4, quat, mat22, mat33, mat44, transform

#: Run on the CPU through the typed tier.
pub const CPU: int = 0
#: Run on the GPU; arrays live in memory the CPU and GPU share.
pub const GPU: int = 1

#: What an array holds: storage kind, slots per element, the slots each field uses, and the class.
pub class Elem {
    pub let name: str
    pub let stg: int
    pub let stride: int
    pub let offs: list[int]
    pub let cls: any
    pub let unsigned: bool

    pub fn init(
        self,
        name: str,
        stg: int,
        stride: int,
        offs: list[int],
        cls: any = null,
        unsigned: bool = false
    ) {
        self.name = name
        self.stg = stg
        self.stride = stride
        self.offs = offs
        self.cls = cls
        self.unsigned = unsigned
    }
}

#: Element kinds for scalar arrays.
pub let F32: Elem = Elem("float32", 4, 1, [0])
pub let I32: Elem = Elem("i32", 5, 1, [0])
pub let U32: Elem = Elem("u32", 5, 1, [0], null, true)
pub let F64: Elem = Elem("float", 2, 1, [0])
pub let I64: Elem = Elem("int", 1, 1, [0])

fn _elem_of(e: any) -> Elem {
    if e is Elem { return e }
    if e == vec2 { return Elem("vec2", 4, 2, [0, 1], vec2) }
    if e == vec3 { return Elem("vec3", 4, 4, [0, 1, 2], vec3) }
    if e == vec4 { return Elem("vec4", 4, 4, [0, 1, 2, 3], vec4) }
    if e == quat { return Elem("quat", 4, 4, [0, 1, 2, 3], quat) }
    if e == mat22 { return Elem("mat22", 4, 4, [0, 1, 2, 3], mat22) }
    if e == mat33 { return Elem("mat33", 4, 12, [0, 1, 2, 4, 5, 6, 8, 9, 10], mat33) }
    if e == mat44 {
        return Elem("mat44", 4, 16, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], mat44)
    }
    if e == transform { return Elem("transform", 4, 8, [0, 1, 2, 3, 4, 5, 6], transform) }
    throw TypeError("array element must be F32, I32, U32, F64, I64 or a std.linalg type")
}

#: A fixed-size typed array for kernels. On `GPU` its storage is a Metal buffer the CPU reads
#: and writes in place; any CPU access first waits for launches still using the array.
#:
#: ```
#: let pos = array(vec3, 1024, device: GPU)
#: pos[0] = vec3(1.0, 2.0, 3.0)
#: ```
pub class array[T] {
    pub let elem: Elem
    pub let device: int
    let _n: int
    let _data: list[any]
    var _pending: any
    var _failed: any

    #: `n` zeroed elements of kind `elem` (`F32`, `I32`, `U32`, `F64`, `I64` or a linalg class).
    pub fn init(self, elem: any, n: int, device: int = CPU) {
        if n < 0 { throw ValueError(f"array length cannot be negative, got {n}") }
        self.elem = _elem_of(elem)
        self.device = device
        self._n = n
        self._pending = null
        self._failed = null
        let slots = n * self.elem.stride
        if device == GPU {
            if self.elem.stg != 4 and self.elem.stg != 5 {
                throw ValueError("GPU arrays hold 32-bit elements")
            }
            self._data = __prim__.gpu_array_new(self.elem.stg, slots)
        } else {
            self._data = __prim__.list_typed(self.elem.stg, slots)
        }
    }

    #: An array of kind `elem` holding `values`.
    pub static fn of(elem: any, values: list[any], device: int = CPU) -> array[any] {
        let a: array[any] = array(elem, values.len(), device: device)
        for (k, v) in values.enumerate() { a[k] = v }
        return a
    }

    pub fn len(self) -> int { return self._n }

    pub fn __len__(self) -> int { return self._n }

    #: Wait for any launch still using this array.
    pub fn sync(self) -> void {
        if self._pending is not null { _drain(self._pending) }
        if self._failed is not null {
            let f = self._failed
            self._failed = null
            f._raise()
        }
    }

    fn _at(self, i: int) -> int {
        var k = i
        if k < 0 { k += self._n }
        if k < 0 or k >= self._n {
            throw IndexError(f"array index {i} out of range for length {self._n}")
        }
        return k * self.elem.stride
    }

    pub fn __getitem__(self, i: int) -> T {
        if self._pending is not null or self._failed is not null { self.sync() }
        let at = self._at(i)
        let e = self.elem
        if e.cls is null {
            let v = self._data[at]
            if e.unsigned and v < 0 { return v + 4294967296 }
            return v
        }
        var comps: list[float] = []
        for o in e.offs { comps.push(self._data[at + o]) }
        let cls = e.cls
        return cls.from_list(comps)
    }

    pub fn __setitem__(self, i: int, v: T) -> void {
        if self._pending is not null or self._failed is not null { self.sync() }
        let at = self._at(i)
        let e = self.elem
        if e.cls is null {
            self._data[at] = v
            return
        }
        let comps: list[float] = v.to_list()
        for (k, o) in e.offs.enumerate() { self._data[at + o] = comps[k] }
    }

    #: The elements as a list.
    pub fn to_list(self) -> list[T] {
        var out: list[T] = []
        for k in 0..self._n { out.push(self[k]) }
        return out
    }

    #: The storage list itself (synced): elements laid out with the GPU's stride and padding.
    pub fn raw(self) -> list[any] {
        self.sync()
        return self._data
    }

    pub fn _storage(self) -> list[any] { return self._data }

    pub fn _mark(self, l: any) -> void { self._pending = l }

    pub fn _clear(self, l: any) -> void {
        if self._pending is l { self._pending = null }
    }

    pub fn _fail(self, l: any) -> void {
        if self._failed is null { self._failed = l }
    }

    pub fn _forget(self, l: any) -> void {
        if self._failed is l { self._failed = null }
    }
}

#: A launched kernel. `wait()` blocks until it finishes and raises the first error a thread hit.
pub class Launch {
    let _handle: int
    let _arrays: list[array[any]]
    let _name: str
    var _done: bool
    var _code: int
    var _a: int
    var _b: int

    pub fn init(self, name: str, handle: int, arrays: list[array[any]]) {
        self._name = name
        self._handle = handle
        self._arrays = arrays
        self._done = handle < 0
        self._code = 0
        self._a = 0
        self._b = 0
    }

    #: Collect the finished kernel's error words without raising; arrays it failed on remember it.
    pub fn _collect(self) -> void {
        if self._done { return }
        self._done = true
        let words = __prim__.gpu_launch_wait(self._handle)
        self._code = words[0]
        self._a = words[1]
        self._b = words[2]
        for a in self._arrays {
            a._clear(self)
            if self._code != 0 { a._fail(self) }
        }
    }

    #: Raise the error the kernel stopped with, if any.
    pub fn _raise(self) -> void {
        if self._code == 1 {
            var i = self._a
            if i >= 2147483648 { i -= 4294967296 }
            throw IndexError(f"list index {i} out of range for length {self._b}")
        }
        if self._code == 2 { throw DivisionByZeroError("integer division by zero") }
        if self._code != 0 {
            throw RuntimeError(f"kernel {self._name} failed with code {self._code}")
        }
    }

    #: Block until the kernel finishes; raises `IndexError` or `DivisionByZeroError` from it.
    pub fn wait(self) -> void {
        self._collect()
        for a in self._arrays { a._forget(self) }
        self._raise()
    }

    #: True once the kernel has finished, without waiting.
    pub fn done(self) -> bool {
        if self._done { return true }
        return __prim__.gpu_launch_done(self._handle)
    }
}

var _inflight: list[Launch] = []

#: Collect every launch queued up to and including `last`; the queue runs them in order.
fn _drain(last: any) -> void {
    var k = 0
    while k < _inflight.len() {
        let l = _inflight[k]
        l._collect()
        k += 1
        if l is last { break }
    }
    _inflight = _inflight[k:]
    let lt: Launch = last
    lt._collect()
}

fn _reap() -> void {
    var keep: list[Launch] = []
    for l in _inflight {
        if l.done() { l._collect() } else { keep.push(l) }
    }
    while keep.len() >= 256 {
        keep[0]._collect()
        keep = keep[1:]
    }
    _inflight = keep
}

#: Track GPU work a native queued under launch slot `handle` that writes `arrays`: reading any of
#: them waits for it, and `wait()` on the result blocks until it finishes.
pub fn adopt(name: str, handle: int, arrays: list[array[any]]) -> Launch {
    let l = Launch(name, handle, arrays)
    if handle < 0 { return l }
    if _inflight.len() >= 64 { _reap() }
    for a in arrays { a._mark(l) }
    _inflight.push(l)
    return l
}

#: Marks a function as a kernel. Kernels take arrays, scalars and linalg values, read their
#: thread index with `tid()`, and run with `launch`.
pub fn kernel(f: any) -> any { return f }

#: The thread's index along x.
pub fn tid() -> int { return _TID[0] }

#: The thread's `(x, y)` index.
pub fn tid2() -> tuple[int, int] { return (_TID[0], _TID[1]) }

#: The thread's `(x, y, z)` index.
pub fn tid3() -> tuple[int, int, int] { return (_TID[0], _TID[1], _TID[2]) }

var _TID: list[int] = [0, 0, 0]

#: Add `v` to `a[i]` atomically and return the old value.
pub fn atomic_add[T](a: array[T], i: int, v: T) -> T {
    let old = a[i]
    a[i] = old + v
    return old
}

#: Store `min(a[i], v)` atomically and return the old value.
pub fn atomic_min[T](a: array[T], i: int, v: T) -> T {
    let old = a[i]
    if v < old { a[i] = v }
    return old
}

#: Store `max(a[i], v)` atomically and return the old value.
pub fn atomic_max[T](a: array[T], i: int, v: T) -> T {
    let old = a[i]
    if v > old { a[i] = v }
    return old
}

#: Store `v` into `a[i]` if it holds `expected`, atomically; return the old value.
pub fn atomic_cas[T](a: array[T], i: int, expected: T, v: T) -> T {
    let old = a[i]
    if old == expected { a[i] = v }
    return old
}

var _compiled: dict[str, dict[str, any]] = {}
var _by_fn: dict[any, dict[str, any]] = {}

fn _info(k: any) -> dict[str, any] {
    let hit = _by_fn.get(k, null)
    if hit is not null { return hit }
    let (path, name) = __prim__.function_source(k)
    let key = f"{path}:{name}"
    if key not in _compiled {
        let tier = __prim__.import_module("jaithon.tier.kernel")
        let info = tier.compile_kernel(path, name)
        info["name"] = name
        info["pipeline"] = -1
        _compiled[key] = info
    }
    _by_fn[k] = _compiled[key]
    return _compiled[key]
}

fn _dims(dim: any) -> list[int] {
    if dim is int { return [dim, 1, 1] }
    var out: list[int] = []
    for d in dim { out.push(d) }
    while out.len() < 3 { out.push(1) }
    if out.len() > 3 { throw ValueError("launch: dim has at most three axes") }
    for d in out {
        if d < 0 { throw ValueError(f"launch: negative dimension {d}") }
        if d >= 2147483648 { throw ValueError(f"launch: dimension {d} does not fit 32 bits") }
    }
    return out
}

#: Run kernel `k` over `dim` threads (an int, `(x, y)` or `(x, y, z)`) with `inputs` bound to its
#: parameters in order. Returns a `Launch`; CPU launches finish before returning.
#:
#: ```
#: launch(saxpy, dim: n, inputs: [x, y, 2.0], device: GPU).wait()
#: ```
pub fn launch(k: any, dim: any, inputs: list[any], device: int = GPU) -> Launch {
    let info = _info(k)
    let params: list[list[any]] = info["params"]
    let name: str = info["name"]
    if inputs.len() != params.len() {
        throw TypeError(f"launch: {name} takes {params.len()} inputs, got {inputs.len()}")
    }
    let dims = _dims(dim)
    var arrays: list[array[any]] = []
    var lists: list[any] = []
    var words: list[any] = []
    var flat: list[any] = []
    for (k_in, p) in params.enumerate() {
        let x = inputs[k_in]
        let kind: str = p[0]
        if kind == "array" {
            if not x is array {
                throw TypeError(f"launch: input {k_in} of {name} must be an array")
            }
            let a: array[any] = x
            if a.elem.stg != p[2] or a.elem.stride != p[3] {
                throw TypeError(
                    f"launch: input {k_in} of {name} is an array of {a.elem.name}, the kernel wants {p[1]}"
                )
            }
            arrays.push(a)
            let data = a._storage()
            lists.push(data)
            words.push(data.len())
            flat.push(data)
        } elif kind == "agg" {
            let comps: list[float] = x.to_list()
            for c in comps {
                words.push(c)
                flat.push(c)
            }
        } else {
            words.push(x)
            if p[1] == "f32" or p[1] == "f64" { flat.push(float(x)) } else { flat.push(x) }
        }
    }
    for d in dims { words.push(d) }
    if device == CPU {
        for a in arrays { a.sync() }
        let was = __prim__.fp_flush_denormals(true)
        let cpu = info["cpu"]
        try {
            for d in dims { flat.push(d) }
            cpu(...flat)
        } finally {
            __prim__.fp_flush_denormals(was)
        }
        return Launch(name, -1, [])
    }
    for a in arrays {
        if a.device != GPU {
            throw TypeError(
                f"launch: an input of {name} is a CPU array; create it with device: GPU"
            )
        }
    }
    var pipeline: int = info["pipeline"]
    if pipeline < 0 {
        pipeline = __prim__.gpu_compile_safe(info["msl"], info["entry"])
        info["pipeline"] = pipeline
    }
    if _inflight.len() >= 64 { _reap() }
    let params_bytes = __prim__.pack_params(info["fmt"], words)
    let group = if dims[2] > 1 { [8, 8, 4] } elif dims[1] > 1 { [16, 16] } else { [256] }
    let handle = __prim__.gpu_launch(pipeline, lists, params_bytes, dims, group)
    let l = Launch(name, handle, arrays)
    for a in arrays { a._mark(l) }
    _inflight.push(l)
    return l
}

#: The MSL source `launch` compiles for kernel `k`, for inspection.
pub fn kernel_source(k: any) -> str {
    let info = _info(k)
    return info["msl"]
}
