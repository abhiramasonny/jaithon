#: `SimServer`: gz-sim's Server and SimulationRunner. Loads a world, its plugins (or gz's default systems), runs
#: PreUpdate, Update and PostUpdate by priority each step, and serves gz's clock, stats and world control topics.
from std.time import monotonic_ns, realtime_ns, sleep_until_ns
from std.xml import Element
from ..phys.multibody import Builder
from .ecs import Ecm, UpdateInfo, NULL_ENTITY
from .system import System, SystemRegistry
from .sdf_world import LoadedWorld, PluginRef, load_world
from .catalog import default_registry, DEFAULT_SYSTEMS
from .gzbus import GzBus, GzNode, Publisher
from .gzmsgs import GzMsg
from .gzconv import set_time, time_of

fn _now() -> float { return float(monotonic_ns()) * 1e-9 }

class _Entry {
    pub var system: System
    pub var order: int

    pub fn init(self, system: System, order: int) {
        self.system = system
        self.order = order
    }
}

class _Control {
    pub var pause: bool
    pub var multi_step: int
    pub var rewind: bool
    pub var run_to: float

    pub fn init(self, pause: bool, multi_step: int, rewind: bool, run_to: float) {
        self.pause = pause
        self.multi_step = multi_step
        self.rewind = rewind
        self.run_to = run_to
    }
}

#: A running world. `step(n)` advances n iterations; paused worlds still run PreUpdate/Update/PostUpdate with dt 0.
#: Topics and services are on `node` (namespace `/world/<name>`), on a fresh in-process bus unless one is given.
pub class SimServer {
    pub var ecm: Ecm
    pub var loaded: LoadedWorld
    pub var builder: Builder
    pub var registry: SystemRegistry
    pub var info: UpdateInfo
    pub var step_size: float
    pub var real_time_factor: float
    pub var measured_rtf: float
    pub var systems: list[System]
    pub var issues: list[str]
    pub var world_name: str
    pub var bus: GzBus
    pub var node: GzNode
    pub var pending_iterations: int
    pub var stepping: bool
    pub var link_poll: (fn() -> void)?
    var _entries: list[_Entry]
    var _pre: list[System]
    var _upd: list[System]
    var _post: list[System]
    var _t0: float
    var _queue: list[(System, int, Element?)]
    var _controls: list[_Control]
    var _run_to: float
    var _stats: list[Publisher]
    var _clock: list[Publisher]
    var _next_stats: float
    var _rtf_sim: list[float]
    var _rtf_real: list[float]

    #: Load the SDF world at `path`, starting paused unless `paused` is false.
    pub fn init(
        self,
        path: str,
        bus: GzBus? = null,
        registry: SystemRegistry? = null,
        model_paths: list[str] = [],
        paused: bool = true
    ) {
        self.ecm = Ecm()
        self.registry = registry ?? default_registry()
        self.loaded = load_world(path, self.ecm, model_paths)
        self.builder = self.loaded.builder
        self.world_name = self.loaded.name
        self.bus = bus ?? GzBus()
        self.node = GzNode(self.bus, "/world/" + self.world_name)
        self.info = UpdateInfo()
        self.info.paused = paused
        let ph: dict[str, any] = self.ecm.get(self.loaded.world, "Physics") ?? {}
        self.step_size = ph.get("max_step_size") ?? 0.001
        self.real_time_factor = ph.get("real_time_factor") ?? 1.0
        self.measured_rtf = 0.0
        self.builder.timestep = self.step_size
        self.systems = []
        self.issues = self.loaded.issues[:]
        self.pending_iterations = 0
        self.stepping = false
        self.link_poll = null
        self._entries = []
        self._pre = []
        self._upd = []
        self._post = []
        self._t0 = _now()
        self._queue = []
        self._controls = []
        self._run_to = -1.0
        self._stats = []
        self._clock = []
        self._next_stats = 0.0
        self._rtf_sim = []
        self._rtf_real = []
        self._advertise()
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

    fn _advertise(self) -> void {
        let n = self.node
        let root_stats = not self.bus.topics.has("/stats")
        let root_clock = not self.bus.topics.has("/clock")
        for (topic, ty, out) in [("stats", "gz.msgs.WorldStatistics", self._stats), ("clock", "gz.msgs.Clock", self._clock)] {
            let p = n.advertise(topic, ty)
            if p is not null { out.push(p ?? (throw RuntimeError("unreachable"))) }
        }
        if root_stats {
            let p = n.advertise("/stats", "gz.msgs.WorldStatistics")
            if p is not null { self._stats.push(p ?? (throw RuntimeError("unreachable"))) }
        }
        if root_clock {
            let p = n.advertise("/clock", "gz.msgs.Clock")
            if p is not null { self._clock.push(p ?? (throw RuntimeError("unreachable"))) }
        }
        let _a = n.advertise_service(
            "control",
            "gz.msgs.WorldControl",
            "gz.msgs.Boolean",
            |req| self._on_control(req)
        )
        let _b = n.advertise_service(
            "control/state",
            "gz.msgs.WorldControlState",
            "gz.msgs.Boolean",
            |req| self._on_control(req.get("world_control"))
        )
        let _c = n.advertise_service(
            "/gazebo/worlds",
            "gz.msgs.Empty",
            "gz.msgs.StringMsg_V",
            |req| GzMsg("gz.msgs.StringMsg_V", {"data": [self.world_name]})
        )
    }

    fn _on_control(self, req: GzMsg) -> GzMsg? {
        var multi = req.get("multi_step")
        if multi == 0 and req.get("step") == true { multi = 1 }
        var rewind = false
        if req.has("reset") {
            let r = req.get("reset")
            rewind = r.get("all") == true or r.get("time_only") == true
        }
        let run_to = if req.has("run_to_sim_time") {
            time_of(req.get("run_to_sim_time"))
        } else {
            -1.0
        }
        self._controls.push(_Control(req.get("pause") == true, multi, rewind, run_to))
        return GzMsg("gz.msgs.Boolean", {"data": true})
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
                if el is not null {
                    let pe = el.find("gz:system_priority")
                    if pe is not null { s.priority = pe.text.strip().to_int() ?? s.priority }
                }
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

    fn _update_info(self) -> void {
        let info = self.info
        info.real_time = _now() - self._t0
        if not info.paused {
            info.iterations += 1
            info.dt_ns = int(self.step_size * 1e9 + 0.5)
            info.sim_ns += info.dt_ns
            info.sim_time = float(info.sim_ns) * 1e-9
            info.dt = float(info.dt_ns) * 1e-9
        } else {
            info.dt_ns = 0
            info.dt = 0.0
        }
        self._rtf_sim.push(info.sim_time)
        self._rtf_real.push(info.real_time)
        if self._rtf_sim.len() > 100 {
            let _a = self._rtf_sim.remove_at(0)
            let _b = self._rtf_real.remove_at(0)
        }
        let n = self._rtf_sim.len()
        let dr = self._rtf_real[n - 1] - self._rtf_real[0]
        if dr > 0.0 { self.measured_rtf = (self._rtf_sim[n - 1] - self._rtf_sim[0]) / dr }
    }

    fn _publish_stats(self) -> void {
        let info = self.info
        if info.real_time >= self._next_stats {
            self._next_stats = info.real_time + 0.1
            let m = GzMsg("gz.msgs.WorldStatistics")
            let _r = m.set("real_time_factor", self.measured_rtf)
            let _rt = set_time(m.msg("real_time"), info.real_time)
            let _st = set_time(m.msg("sim_time"), info.sim_time)
            let _i = m.set("iterations", info.iterations)
            let _p = m.set("paused", info.paused)
            let _ss = set_time(m.msg("step_size"), info.dt)
            if self.stepping {
                let d = m.msg("header").add("data")
                let _k = d.set("key", "step")
                let _s = m.set("stepping", true)
            }
            for p in self._stats { let _o = p.publish(m) }
        }
        let c = GzMsg("gz.msgs.Clock")
        let _r = set_time(c.msg("real"), info.real_time)
        let _s = set_time(c.msg("sim"), info.sim_time)
        let _y = set_time(c.msg("system"), float(realtime_ns()) * 1e-9)
        for p in self._clock { let _o = p.publish(c) }
    }

    fn _process_controls(self) -> void {
        self.stepping = false
        for c in self._controls {
            self.info.paused = c.pause
            if self.info.paused and c.multi_step > 0 {
                self.pending_iterations += c.multi_step
                self.info.paused = false
                self.stepping = true
            }
            if c.rewind { self.reset() }
            self._run_to = c.run_to
            if c.run_to >= 0.0 { self.info.paused = false }
        }
        self._controls = []
    }

    #: One iteration in gz's `SimulationRunner::Run` and `Step` order.
    pub fn step_once(self) -> void {
        self._update_info()
        let info = self.info
        self._publish_stats()
        self._flush_queue()
        for s in self._pre { s.pre_update(info, self.ecm) }
        for s in self._upd { s.update(info, self.ecm) }
        for s in self._post { s.post_update(info, self.ecm) }
        if not info.paused and self._run_to >= 0.0 and info.sim_time >= self._run_to {
            info.paused = true
            self._run_to = -1.0
        }
        if not info.paused and self.pending_iterations > 0 {
            self.pending_iterations -= 1
            if self.pending_iterations <= 0 { info.paused = true }
        }
        self._process_controls()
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

    #: Run `iterations` unpaused iterations (0 for ever) as gz's `Server::Run`; paused turns still run systems. With
    #: `realtime` the loop is paced to `real_time_factor`; `keep_going()` is checked each turn when given.
    pub fn run(
        self,
        iterations: int = 0,
        realtime: bool = true,
        keep_going: (fn() -> bool)? = null
    ) -> void {
        var done = 0
        var start_wall = _now()
        var start_sim = self.info.sim_time
        while iterations == 0 or done < iterations {
            if keep_going is not null and not (keep_going ?? (|| true))() { return }
            let was_paused = self.info.paused
            self.step_once()
            if not was_paused { done += 1 }
            let lp = self.link_poll
            if lp is not null { lp() }
            if was_paused {
                start_wall = _now()
                start_sim = self.info.sim_time
                let _late = sleep_until_ns(monotonic_ns() + 1000000)
                continue
            }
            if realtime and self.real_time_factor > 0.0 {
                let target = (self.info.sim_time - start_sim) / self.real_time_factor
                let ahead = target - (_now() - start_wall)
                if ahead > 0.0002 { let _late = sleep_until_ns(monotonic_ns() + int(ahead * 1e9)) }
            }
        }
    }

    #: Run until `seconds` of sim time pass, paced to `real_time_factor` when `realtime`.
    pub fn run_for(self, seconds: float, realtime: bool = false) -> void {
        let was = self.info.paused
        self.info.paused = false
        self.run(int(seconds / self.step_size + 0.5), realtime)
        self.info.paused = was
    }

    #: Rewind to the initial state (gz's world control reset): time to zero and every system's `reset`.
    pub fn reset(self) -> void {
        self.info.sim_time = 0.0
        self.info.sim_ns = 0
        self.info.iterations = 0
        self.info.dt = 0.0
        self.info.dt_ns = 0
        self._rtf_sim = []
        self._rtf_real = []
        for s in self.systems { s.reset(self.info, self.ecm) }
    }
}
