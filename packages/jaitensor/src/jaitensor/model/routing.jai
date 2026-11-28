#: Per-input-shape routing of `Sequential.predict` across the GPU, the neural engine and the CPU.
import std.device as sched
from std.device import Timings
import std.gpu as gpu
from std.time import Instant
from ..ane import DEVICES, InferenceRouter, WARM_CALLS
from ..infer import inference_program
from ..layers import Layer
from ..tensor import Tensor

#: How many input shapes a model keeps an exported program for; the least
#: recently used goes first.
pub let MAX_ROUTERS = 8
#: The weight bytes all of a model's held programs may share, each holding a
#: full- and a half-precision copy: fewer shapes are kept for a model too
#: large for `MAX_ROUTERS` of them.
pub let ROUTER_BYTES = 1024 * 1024 * 1024

#: The exported programs a model holds, keyed by input shape, and the
#: timings and call counts that decide whether exporting pays.
pub class PredictRoutes {
    var routers: dict[str, InferenceRouter]
    var unroutable: dict[str, str]
    var router_order: list[str]
    var route_calls: dict[str, int]
    var routed_stamp: int
    var calls_since_change: int
    var calls_per_version: float
    var structures: dict[str, str]
    var probes: dict[str, float]
    var known_timings: dict[str, Timings]
    var looked_up: dict[str, bool]

    #: No programs, and no history of calls.
    pub fn init(self) {
        self.routers = {}
        self.unroutable = {}
        self.router_order = []
        self.route_calls = {}
        self.routed_stamp = 0
        self.calls_since_change = 0
        self.calls_per_version = -1.0
        self.structures = {}
        self.probes = {}
        self.known_timings = {}
        self.looked_up = {}
    }

    #: Drop every exported program, because the weights it froze have moved
    #: to parameter stamp `stamp`.
    pub fn drop(self, stamp: int) -> void {
        if self.calls_since_change > 0 {
            let run = float(self.calls_since_change)
            self.calls_per_version = if self.calls_per_version < 0.0 {
                run
            } else {
                0.5 * self.calls_per_version + 0.5 * run
            }
        }
        self.calls_since_change = 0
        self.looked_up = {}
        for (_key, router) in self.routers.items() { router.free() }
        self.routers = {}
        self.router_order = []
        self.unroutable = {}
        self.route_calls = {}
        self.routed_stamp = stamp
    }

    #: How many input shapes hold an exported program.
    pub fn count(self) -> int { return self.routers.len() }

    #: The device the router for inputs shaped `shape` settled on, or "".
    pub fn route(self, shape: list[int]) -> str {
        let router = self.routers.get(f"{shape}", null)
        if router is null { return "" }
        return router.route()
    }

    #: The architecture, parameter shapes, input shape and precision for
    #: inputs shaped like `features`, without the weights: what routing
    #: timings are kept under, so new weights keep them.
    fn structure(
        self,
        key: str,
        features: Tensor,
        layers: list[Layer],
        input_shape: list[int],
        mixed_precision: bool
    ) -> str {
        let held = self.structures.get(key, null)
        if held is not null { return held }
        var parts: list[str] = [f"{features.shape}", f"{input_shape}", f"{mixed_precision}"]
        for layer in layers {
            var shapes: list[str] = []
            for parameter in layer.parameters() { shapes.push(f"{parameter.shape}") }
            parts.push(f"{layer}{shapes}")
        }
        let made = "|".join(parts)
        self.structures[key] = made
        return made
    }

    #: Run `features` on `device` ("ane", "cpu" or "auto"), exporting the
    #: layers when that pays and answering through `direct` (the GPU) until
    #: it does. `stamp` is the parameters' current stamp.
    pub fn predict(
        self,
        features: Tensor,
        device: str,
        layers: list[Layer],
        input_shape: list[int],
        mixed_precision: bool,
        stamp: int,
        parameter_count: fn() -> int,
        direct: fn(Tensor) -> Tensor
    ) -> Tensor {
        if not DEVICES.contains(device) {
            throw ValueError(f"device must be one of {DEVICES}, got {device}")
        }
        if stamp != self.routed_stamp { self.drop(stamp) }
        if device == "auto" { self.calls_since_change += 1 }
        let key = f"{features.shape}"
        let refused = self.unroutable.get(key, null)
        if refused is not null {
            if device == "auto" { return direct(features) }
            throw RuntimeError(f"this model cannot run on {device}: {refused}")
        }
        var router = self.routers.get(key, null)
        if router is null {
            var expected = 0.0
            let structure = self.structure(key, features, layers, input_shape, mixed_precision)
            if device == "auto" {
                let seen = self.route_calls.get(key, 0) + 1
                self.route_calls[key] = seen
                if seen <= WARM_CALLS { return direct(features) }
                if not self.looked_up.get(key, false) {
                    self.looked_up[key] = true
                    let found = sched.measured(
                        f"jaitensor-predict:{__prim__.jaic_build_id()}:{structure}"
                    )
                    if found is not null { self.known_timings[key] = found }
                }
                let known = self.known_timings.get(key, null)
                if known is null and not self.probes.contains(key) {
                    let clock = Instant.now()
                    let probed = direct(features)
                    gpu.synchronize()
                    self.probes[key] = clock.elapsed().to_seconds() * 1000.0
                    return probed
                }
                expected = sched.expected_calls(seen, self.calls_per_version)
                if not sched.export_pays(known, self.probes.get(key, 0.0), expected) {
                    return direct(features)
                }
            }
            let last = layers[layers.len() - 1]
            let (program, why) = inference_program(
                layers,
                features.shape[0],
                input_shape,
                last.wants_softmax_output()
            )
            if program is null or why is not null {
                if program is not null { program.free() }
                self.unroutable[key] = why ?? "no Core ML program"
                return self.predict(
                    features,
                    device,
                    layers,
                    input_shape,
                    mixed_precision,
                    stamp,
                    parameter_count,
                    direct
                )
            }
            let made = InferenceRouter(program, "jaitensor-predict", warm: 0, structure: structure)
            made.expected_calls = int(expected)
            made.probe_ms = self.probes.get(key, -1.0)
            router = made
            self.routers[key] = made
            self.route_calls.remove(key)
            let each = max(1, parameter_count() * 6)
            if self.router_order.len() >= max(1, min(MAX_ROUTERS, ROUTER_BYTES // each)) {
                let oldest = self.router_order[0]
                self.router_order = self.router_order[1:self.router_order.len()]
                let evicted = self.routers.get(oldest, null)
                if evicted is not null { evicted.free() }
                self.routers.remove(oldest)
            }
            self.router_order.push(key)
        } elif self.router_order[self.router_order.len() - 1] != key {
            var kept: list[str] = []
            for held_key in self.router_order {
                if held_key != key { kept.push(held_key) }
            }
            kept.push(key)
            self.router_order = kept
        }
        let held = router
        if held is null { return direct(features) }
        let outputs = held.run([features], fn(inputs: list[Tensor]) -> list[Tensor] {
            return [direct(inputs[0])]
        }, device)
        return outputs[0]
    }
}
