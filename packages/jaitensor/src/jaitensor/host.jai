#: The CPU route: a small model runs whole on the CPU through Accelerate
#: (`std.gpu.host`) instead of through the GPU queue.
#:
#: Below a few million multiply-adds a product costs the CPU a few
#: microseconds and the GPU 170-210 us dispatched and waited for, so a model
#: whose result is wanted on the host -- a batch-one prediction, an epoch's
#: metrics -- spends nearly all its time waiting on the queue. The route is
#: all or nothing per chain: a chain that started on the CPU and handed one
#: op to the GPU would wait on it before the next CPU op could read its
#: result, which costs more than either side alone. So `Sequential` asks
#: once per `predict`, `evaluate` or `fit`, from the shapes, and keeps the
#: whole chain wherever the answer puts it. Weights and activations stay in
#: the same shared buffers either way, so nothing is copied when a model
#: moves between the two.
#:
#: `JAITENSOR_HOST=0` keeps every model on the GPU, `JAITENSOR_HOST=2` sends
#: every model the route can run to the CPU, and the default asks the device
#: scheduler (`std.device.chain_device`). `set_host_route` overrides it
#: in-process.
import std.gpu.host as accel
from std.device import chain_device
from std.os import env_or

var _mode = -1

fn mode() -> int {
    if _mode < 0 {
        let text = env_or("JAITENSOR_HOST", "1")
        _mode = 1
        if text == "0" or not accel.available() {
            _mode = 0
        } elif text == "2" {
            _mode = 2
        }
    }
    return _mode
}

#: Set the CPU route's policy: 0 off, 1 chosen by cost, 2 wherever it can
#: run. Returns the policy it replaced, so a caller can put it back.
pub fn set_host_route(policy: int) -> int {
    let was = mode()
    _mode = if accel.available() { policy } else { 0 }
    return was
}

#: The CPU route's current policy; see `set_host_route`.
pub fn host_route_policy() -> int { return mode() }

#: Whether a chain of `products` (each `[inner, columns, curved]`, see
#: `Layer.host_product`) over `rows` rows,
#: run `passes` times (three a training step: forward, the input gradient,
#: the weight gradient), is cheaper on the CPU than queued on the GPU with
#: `round_trips` waits at the end.
#:
#: `extra_kernels` counts the elementwise work the GPU would queue beside the
#: products -- an activation's backward, a loss, an optimizer update, a
#: lookup -- each one an encode that the CPU route does inline. `capped`
#: holds the CPU to `HOST_MAX_CHAIN_SECONDS`; a model that already lives on
#: the CPU drops it, since its GPU kernels have never been compiled.
#: `host_extra_seconds` is what the CPU alone pays a step (an optimiser's
#: update) and `gpu_step_seconds`, when positive, a cheaper GPU way to run
#: the step (a replayed one; see `std.device.chain_device`).
pub fn host_chain_wins(
    products: list[list[int]],
    rows: int,
    passes: int,
    round_trips: float,
    extra_kernels: int = 0,
    capped: bool = true,
    host_floats: int = 0,
    host_extra_seconds: float = 0.0,
    gpu_step_seconds: float = -1.0
) -> bool {
    let policy = mode()
    if policy == 0 or rows <= 0 { return false }
    if policy == 2 { return true }
    let found = chain_device(
        products,
        rows,
        passes,
        round_trips,
        extra_kernels,
        capped,
        host_floats,
        host_extra_seconds,
        gpu_step_seconds
    )
    return found == "cpu"
}
