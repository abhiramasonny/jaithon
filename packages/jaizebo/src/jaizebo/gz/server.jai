#: `SimServer`: gz-sim's Server and SimulationRunner. Loads a world, its plugins (or gz's default systems), and runs
#: PreUpdate, Update and PostUpdate by priority each step with gz's pause, step and real-time semantics.
from std.time import monotonic_ns, sleep_until_ns
from std.xml import Element
from ..phys.multibody import Builder
from .ecs import Ecm, UpdateInfo, NULL_ENTITY
from .system import System, SystemRegistry
from .sdf_world import LoadedWorld, PluginRef, load_world
from .catalog import default_registry, DEFAULT_SYSTEMS

fn _now() -> float { return float(monotonic_ns()) * 1e-9 }

class _Entry {
    pub var system: System
    pub var order: int

    pub fn init(self, system: System, order: int) {
        self.system = system
        self.order = order
    }
}

#: A running world. `step(n)` advances n iterations; `paused` worlds still run PreUpdate/Update/PostUpdate with dt 0.
pub class SimServer {
    pub var ecm: Ecm
    pub var loaded: LoadedWorld
    pub var builder: Builder
    pub var registry: SystemRegistry
    pub var info: UpdateInfo
    pub var step_size: float
    pub var real_time_factor: float
    pub var systems: list[System]
    pub var issues: list[str]
    pub var world_name: str
    pub var node: any
    pub var pending_iterations: int
    var _entries: list[_Entry]
    var _pre: list[System]
    var _upd: list[System]
    var _post: list[System]
    var _t0: float
    var _queue: list[(System, int, Element?)]

    #: Load the SDF world at `path`. `node` is the transport node systems publish on (a `GzNode`, or null for none).
    pub fn init(
        self,
        path: str,
        node: any = null,
        registry: SystemRegistry? = null,
        model_paths: list[str] = [],
        paused: bool = true
    ) {
        self.ecm = Ecm()
        self.registry = registry ?? default_registry()
        self.node = node
        self.loaded = load_world(path, self.ecm, model_paths)
        self.builder = self.loaded.builder
        self.world_name = self.loaded.name
        self.info = UpdateInfo()
        self.info.paused = paused
        let ph: dict[str, any] = self.ecm.get(self.loaded.world, "Physics") ?? {}
        self.step_size = ph.get("max_step_size") ?? 0.001
        self.real_time_factor = ph.get("real_time_factor") ?? 1.0
        self.builder.timestep = self.step_size
        self.systems = []
        self.issues = self.loaded.issues[:]
        self.pending_iterations = 0
        self._entries = []
        self._pre = []
        self._upd = []
        self._post = []
        self._t0 = _now()
        self._queue = []
        var world_plugins = 0
        for p in self.loaded.plugins {
            if p.entity == self.loaded.world { world_plugins += 1 }
        }
        if world_plugins == 0 {
            for key in DEFAULT_SYSTEMS { self._load(PluginRef(self.loaded.world, key, "", null)) }
        }
        for p in self.loaded.plugins { self._load(p) }
        self._flush_queue()
        self._ensure_physics()
    }

    fn _ensure_physics(self) -> void {
        for s in self.systems {
            if s.name == "physics" { return }
        }
        self.issues.push("world has no physics system; none added (as gz)")
    }

    fn _load(self, p: PluginRef) -> void {
        let s = self.registry.make(p.filename, p.name)
        if s is null {
            let msg = f"plugin {p.filename} ({p.name}) is not implemented"
            if not self.issues.contains(msg) { self.issues.push(msg) }
            return
        }
        self._queue.push((s, p.entity, p.element))
    }

    #: Add a system at runtime (gz's `/world/<w>/entity/system/add`); it is configured before the next step.
    pub fn add_system(self, s: System, entity: int = 0, sdf: Element? = null) -> void {
        self._queue.push((s, if entity == NULL_ENTITY { self.loaded.world } else { entity }, sdf))
    }

    #: Add the plugin `filename`/`name` with `sdf` on `entity`; false when unknown.
    pub fn add_plugin(self, entity: int, filename: str, name: str, sdf: Element? = null) -> bool {
        let s = self.registry.make(filename, name)
        if s is null { return false }
        self.add_system(s, entity, sdf)
        return true
    }

    fn _flush_queue(self) -> void {
        while self._queue.len() > 0 {
            let q = self._queue[:]
            self._queue = []
            for (s, e, el) in q {
                s.entity = e
                s.configure(e, el, self.ecm, self)
                self.systems.push(s)
                self._entries.push(_Entry(s, self._entries.len()))
            }
            self._order()
        }
    }

    fn _order(self) -> void {
        let sorted = self._entries.sorted(key: |e| e.system.priority * 1000000 + e.order)
        self._pre = []
        self._upd = []
        self._post = []
        for e in sorted {
            let ph = e.system.phases()
            if ph.contains("pre") { self._pre.push(e.system) }
            if ph.contains("update") { self._upd.push(e.system) }
            if ph.contains("post") { self._post.push(e.system) }
        }
    }

    #: The first system named `key` (registry key such as `physics`), or null.
    pub fn system(self, key: str) -> System? {
        for s in self.systems {
            if s.name == key { return s }
        }
        return null
    }

    #: Simulation time in seconds.
    pub fn sim_time(self) -> float { return self.info.sim_time }

    #: True while paused.
    pub fn paused(self) -> bool { return self.info.paused }

    #: Pause or run.
    pub fn set_paused(self, paused: bool) -> void { self.info.paused = paused }

    #: One iteration with gz's `SimulationRunner::Step` order.
    pub fn step_once(self) -> void {
        self._flush_queue()
        let info = self.info
        if not info.paused {
            info.iterations += 1
            info.sim_time += self.step_size
            info.dt = self.step_size
        } else {
            info.dt = 0.0
        }
        info.real_time = _now() - self._t0
        for s in self._pre { s.pre_update(info, self.ecm) }
        for s in self._upd { s.update(info, self.ecm) }
        for s in self._post { s.post_update(info, self.ecm) }
        if not info.paused and self.pending_iterations > 0 {
            self.pending_iterations -= 1
            if self.pending_iterations <= 0 { info.paused = true }
        }
        self.ecm.process_removals()
        self.ecm.clear_step()
    }

    #: Run `n` iterations unpaused, as fast as possible.
    pub fn step(self, n: int = 1) -> void {
        let was = self.info.paused
        self.info.paused = false
        for _i in 0..n { self.step_once() }
        self.info.paused = was
    }

    #: Run until `seconds` of sim time pass, paced to `real_time_factor` when `realtime` (0 or less runs free).
    pub fn run_for(self, seconds: float, realtime: bool = false) -> void {
        let was = self.info.paused
        self.info.paused = false
        let start_sim = self.info.sim_time
        let start_wall = _now()
        let n = int(seconds / self.step_size + 0.5)
        for _i in 0..n {
            self.step_once()
            if realtime and self.real_time_factor > 0.0 {
                let target = (self.info.sim_time - start_sim) / self.real_time_factor
                let ahead = target - (_now() - start_wall)
                if ahead > 0.0005 { let _late = sleep_until_ns(monotonic_ns() + int(ahead * 1e9)) }
            }
        }
        self.info.paused = was
    }

    #: Reset to the initial state (gz `/world/<w>/control` reset): systems' `reset`, time to zero.
    pub fn reset(self) -> void {
        self.info.sim_time = 0.0
        self.info.iterations = 0
        self.info.dt = 0.0
        for s in self.systems { s.reset(self.info, self.ecm) }
    }
}
