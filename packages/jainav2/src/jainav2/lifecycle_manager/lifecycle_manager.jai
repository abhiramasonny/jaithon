#: nav2_lifecycle_manager::LifecycleManager: brings managed lifecycle nodes up and down in order through their
#: change_state/get_state services, holds a bond with each active node and resets everything when one dies.
#: Nav2 blocks on each service call; here each transition is a step of an asynchronous sequence.
from jairos import Node, Context, NodeOptions, QoS, Future
from jairos.msg.lifecycle_msgs import ChangeState, GetState, Transition
from jairos.msg.std_srvs import Trigger
from jainav2.msg.nav2_msgs import ManageLifecycleNodes
from ..util.bond import Bond

pub let TRANSITION_CONFIGURE: int = 1
pub let TRANSITION_CLEANUP: int = 2
pub let TRANSITION_ACTIVATE: int = 3
pub let TRANSITION_DEACTIVATE: int = 4
pub let TRANSITION_UNCONFIGURED_SHUTDOWN: int = 5

pub enum NodeState { UNCONFIGURED, ACTIVE, INACTIVE, FINALIZED, UNKNOWN }

let _GOAL_STATE: dict[int, int] = {1: 2, 2: 1, 3: 3, 4: 2, 5: 4}
let _LABEL: dict[int, str] = {
    1: "Configuring ",
    2: "Cleaning up ",
    3: "Activating ",
    4: "Deactivating ",
    5: "Shutting down ",
}

#: One managed node's lifecycle service clients.
pub class LifecycleServiceClient {
    pub var name: str
    pub var change: any
    pub var get: any

    pub fn init(self, node: Node, name: str) {
        self.name = name
        let base = if name.starts_with("/") { name } else { "/" + name }
        self.change = node.client(ChangeState, base + "/change_state")
        self.get = node.client(GetState, base + "/get_state")
    }
}

pub class LifecycleManager extends Node {
    pub var node_names: list[str]
    pub var autostart: bool
    pub var bond_timeout: float
    pub var bond_respawn_max_duration: float
    pub var attempt_respawn_reconnection: bool
    pub var managed_nodes_state: NodeState
    pub var node_map: dict[str, LifecycleServiceClient]
    pub var bond_map: dict[str, Bond]
    pub var busy: bool
    pub var manage_srv: any
    var _init_timer: any
    var _bond_timer: any
    var _respawn_timer: any
    var _respawn_start_ns: int
    var _steps: list[(str, int, bool)]
    var _on_done: any
    var _ok: bool
    var _wait_timer: any

    pub fn init(
        self,
        name: str = "lifecycle_manager",
        namespace: str = "",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {}
    ) {
        super.init(name, namespace, context, parameter_overrides: parameter_overrides)
        self.get_logger().info("Creating")
        self.declare_parameter("node_names", [""])
        self.declare_parameter("autostart", false)
        self.declare_parameter("bond_timeout", 4.0)
        self.declare_parameter("bond_respawn_max_duration", 10.0)
        self.declare_parameter("attempt_respawn_reconnection", true)
        let names: list[str] = self.get_parameter("node_names").value
        self.node_names = names.filter(|n| n != "")
        self.autostart = self.get_parameter("autostart").value
        self.bond_timeout = self.get_parameter("bond_timeout").value
        self.bond_respawn_max_duration = self.get_parameter("bond_respawn_max_duration").value
        self.attempt_respawn_reconnection = self.get_parameter("attempt_respawn_reconnection").value
        self.managed_nodes_state = NodeState.UNCONFIGURED
        self.node_map = {}
        self.bond_map = {}
        self.busy = false
        self.manage_srv = null
        self._bond_timer = null
        self._respawn_timer = null
        self._respawn_start_ns = 0
        self._steps = []
        self._on_done = null
        self._ok = true
        self._wait_timer = null
        self.manage_srv = self.service(
            ManageLifecycleNodes,
            self.get_name() + "/manage_nodes",
            |h, req| self.manager_callback(h, req),
            deferred: true
        )
        self.service(
            Trigger,
            self.get_name() + "/is_active",
            |req, rsp| self.is_active_callback(req, rsp)
        )
        self._init_timer = self.create_wall_timer(0.000001, || self._initialize())
    }

    fn _initialize(self) -> void {
        self.destroy_timer(self._init_timer)
        self.message("Creating and initializing lifecycle service clients")
        for n in self.node_names { self.node_map[n] = LifecycleServiceClient(self, n) }
        if self.autostart { self.startup(null) }
    }

    pub fn message(self, msg: str) -> void {
        self.get_logger().info(f"\x1b[34m\x1b[1m{msg}\x1b[0m\x1b[0m")
    }

    pub fn is_active(self) -> bool { return self.managed_nodes_state == NodeState.ACTIVE }

    pub fn is_active_callback(self, req: any, rsp: any) -> any {
        rsp.success = self.is_active()
        return rsp
    }

    pub fn manager_callback(self, header: any, req: any) -> void {
        let done = |ok| self._respond(header, ok)
        let c = req.command
        if c == ManageLifecycleNodes.Request.STARTUP {
            self.startup(done)
        } elif c == ManageLifecycleNodes.Request.CONFIGURE {
            self.configure(done)
        } elif c == ManageLifecycleNodes.Request.CLEANUP {
            self.cleanup(done)
        } elif c == ManageLifecycleNodes.Request.RESET {
            self.reset(false, done)
        } elif c == ManageLifecycleNodes.Request.SHUTDOWN {
            self.shutdown(done)
        } elif c == ManageLifecycleNodes.Request.PAUSE {
            self.pause(done)
        } elif c == ManageLifecycleNodes.Request.RESUME {
            self.resume(done)
        }
    }

    pub fn _respond(self, header: any, ok: bool) -> void {
        self.manage_srv.send_response(header, ManageLifecycleNodes.Response(success: ok))
    }

    #: The steps (node, transition) of one changeStateForAllNodes: forward for configure/activate, reverse otherwise.
    fn _all(self, transition: int, hard: bool) -> list[(str, int, bool)] {
        var names = self.node_names[:]
        if transition != TRANSITION_CONFIGURE and transition != TRANSITION_ACTIVATE {
            names = names.reverse()
        }
        return names.map(|n| (n, transition, hard))
    }

    #: Run `steps` one after another, then `done(ok)`; a failed step stops the sequence unless it is hard.
    fn _run(self, steps: list[(str, int, bool)], done: any) -> void {
        self._steps = steps
        self._on_done = done
        self._ok = true
        self.busy = true
        self._next()
    }

    fn _finish(self, ok: bool) -> void {
        self.busy = false
        let d = self._on_done
        self._on_done = null
        if d is not null { d(ok) }
    }

    fn _next(self) -> void {
        if self._steps.len() == 0 {
            self._finish(self._ok)
            return
        }
        let (name, transition, hard) = self._steps[0]
        self._steps = self._steps[1:]
        self.message(_LABEL[transition] + name)
        let cl = self.node_map.get(name, null)
        if cl is null {
            self._step_failed(name, hard)
            return
        }
        let fut = cl.change.call_async(ChangeState.Request(transition: Transition(id: transition)))
        fut.then(|r| self._after_change(name, transition, hard, r))
    }

    fn _step_failed(self, name: str, hard: bool) -> void {
        self.get_logger().error(f"Failed to change state for node: {name}")
        if hard {
            self._next()
        } else {
            self._steps = []
            self._ok = false
            self._finish(false)
        }
    }

    fn _after_change(self, name: str, transition: int, hard: bool, r: any) -> void {
        if r is null or not r.success {
            self._step_failed(name, hard)
            return
        }
        self.node_map[name].get.call_async(GetState.Request()).then(
            |s| self._after_get(name, transition, hard, s)
        )
    }

    fn _after_get(self, name: str, transition: int, hard: bool, s: any) -> void {
        if s is null or s.current_state.id != _GOAL_STATE[transition] {
            self._step_failed(name, hard)
            return
        }
        if transition == TRANSITION_ACTIVATE {
            self._create_bond(name, hard)
            return
        }
        if transition == TRANSITION_DEACTIVATE and self.bond_map.has(name) {
            self.bond_map[name].destroy()
            self.bond_map.remove(name)
        }
        self._next()
    }

    fn _create_bond(self, name: str, hard: bool) -> void {
        if self.bond_map.has(name) or self.bond_timeout <= 0.0 {
            self._next()
            return
        }
        let b = Bond("bond", name, self)
        b.set_heartbeat_timeout(self.bond_timeout)
        b.set_heartbeat_period(0.10)
        b.start()
        self.bond_map[name] = b
        let deadline = self.get_clock().now().nanoseconds + int(self.bond_timeout * 1e9 / 2.0)
        self._wait_timer = self.create_wall_timer(0.01, || self._poll_bond(name, hard, deadline))
    }

    fn _poll_bond(self, name: str, hard: bool, deadline: int) -> void {
        let b = self.bond_map[name]
        if b.is_formed() {
            self.destroy_timer(self._wait_timer)
            self.get_logger().info(f"Server {name} connected with bond.")
            self._next()
        } elif self.get_clock().now().nanoseconds > deadline {
            self.destroy_timer(self._wait_timer)
            self.get_logger().error(
                f"Server {name} was unable to be reached after {self.bond_timeout:.2f}s by bond. This server may be misconfigured."
            )
            self._step_failed(name, hard)
        }
    }

    pub fn startup(self, done: any) -> void {
        self.message("Starting managed nodes bringup...")
        self._run(
            self._all(TRANSITION_CONFIGURE, false) + self._all(TRANSITION_ACTIVATE, false),
            |ok| self._after_startup(ok, done)
        )
    }

    fn _after_startup(self, ok: bool, done: any) -> void {
        if ok {
            self.message("Managed nodes are active")
            self.managed_nodes_state = NodeState.ACTIVE
            self.create_bond_timer()
        } else {
            self.get_logger().error("Failed to bring up all requested nodes. Aborting bringup.")
            self.managed_nodes_state = NodeState.UNKNOWN
        }
        if done is not null { done(ok) }
    }

    pub fn configure(self, done: any) -> void {
        self.message("Configuring managed nodes...")
        self._run(
            self._all(TRANSITION_CONFIGURE, false),
            |ok| self._settle(ok, NodeState.INACTIVE, "Managed nodes are now configured", "Failed to configure all requested nodes. Aborting bringup.", done)
        )
    }

    pub fn cleanup(self, done: any) -> void {
        self.message("Cleaning up managed nodes...")
        self._run(
            self._all(TRANSITION_CLEANUP, false),
            |ok| self._settle(ok, NodeState.UNCONFIGURED, "Managed nodes have been cleaned up", "Failed to cleanup all requested nodes. Aborting cleanup.", done)
        )
    }

    pub fn pause(self, done: any) -> void {
        self.destroy_bond_timer()
        self.message("Pausing managed nodes...")
        self._run(
            self._all(TRANSITION_DEACTIVATE, false),
            |ok| self._settle(ok, NodeState.INACTIVE, "Managed nodes have been paused", "Failed to pause nodes: aborting pause", done)
        )
    }

    pub fn resume(self, done: any) -> void {
        self.message("Resuming managed nodes...")
        self._run(self._all(TRANSITION_ACTIVATE, false), |ok| self._after_resume(ok, done))
    }

    fn _after_resume(self, ok: bool, done: any) -> void {
        self._settle(
            ok,
            NodeState.ACTIVE,
            "Managed nodes are active",
            "Failed to resume nodes: aborting resume",
            done
        )
        if ok { self.create_bond_timer() }
    }

    pub fn reset(self, hard: bool, done: any) -> void {
        self.destroy_bond_timer()
        self.message("Resetting managed nodes...")
        self._run(
            self._all(TRANSITION_DEACTIVATE, hard) + self._all(TRANSITION_CLEANUP, hard),
            |ok| self._after_reset(ok or hard, done)
        )
    }

    fn _after_reset(self, ok: bool, done: any) -> void {
        self._settle(
            ok,
            NodeState.UNCONFIGURED,
            "Managed nodes have been reset",
            "Failed to reset nodes: aborting reset",
            done
        )
    }

    pub fn shutdown(self, done: any) -> void {
        self.destroy_bond_timer()
        self.message("Shutting down managed nodes...")
        self.message("Deactivate, cleanup, and shutdown nodes")
        self.managed_nodes_state = NodeState.FINALIZED
        let steps = self._all(TRANSITION_DEACTIVATE, true) +
            self._all(TRANSITION_CLEANUP, true) +
            self._all(TRANSITION_UNCONFIGURED_SHUTDOWN, true)
        self._run(steps, |ok| self._after_shutdown(done))
    }

    fn _after_shutdown(self, done: any) -> void {
        self.message("Destroying lifecycle service clients")
        self.message("Managed nodes have been shut down")
        if done is not null { done(true) }
    }

    fn _settle(self, ok: bool, state: NodeState, good: str, bad: str, done: any) -> void {
        if ok {
            self.message(good)
            self.managed_nodes_state = state
        } else {
            self.get_logger().error(bad)
            self.managed_nodes_state = NodeState.UNKNOWN
        }
        if done is not null { done(ok) }
    }

    pub fn create_bond_timer(self) -> void {
        if self.bond_timeout <= 0.0 { return }
        self.message("Creating bond timer...")
        self._bond_timer = self.create_wall_timer(0.2, || self.check_bond_connections())
    }

    pub fn destroy_bond_timer(self) -> void {
        if self._bond_timer is not null {
            self.message("Terminating bond timer...")
            self.destroy_timer(self._bond_timer)
            self._bond_timer = null
        }
    }

    pub fn check_bond_connections(self) -> void {
        if not self.is_active() or self.bond_map.len() == 0 or self.busy { return }
        for n in self.node_names {
            let b = self.bond_map.get(n, null)
            if b is not null and b.is_broken() {
                self.message(f"Have not received a heartbeat from {n}.")
                self.get_logger().error(
                    f"CRITICAL FAILURE: SERVER {n} IS DOWN after not receiving a heartbeat for {int(self.bond_timeout * 1000.0)} ms. Shutting down related nodes."
                )
                self.reset(true, null)
                self.bond_map = {}
                if self.attempt_respawn_reconnection {
                    self._respawn_start_ns = 0
                    self._respawn_timer = self.create_wall_timer(
                        1.0,
                        || self.check_bond_respawn_connection()
                    )
                }
                return
            }
        }
    }

    pub fn check_bond_respawn_connection(self) -> void {
        let now = self.get_clock().now().nanoseconds
        if self._respawn_start_ns == 0 { self._respawn_start_ns = now }
        if self.is_active() or self.node_names.len() == 0 {
            self.destroy_timer(self._respawn_timer)
            return
        }
        var live = 0
        for n in self.node_names {
            if self.node_map[n].get.service_is_ready() { live += 1 }
        }
        if live == self.node_names.len() {
            self.message(
                "Successfully re-established connections from server respawns, starting back up."
            )
            self.destroy_timer(self._respawn_timer)
            self.startup(null)
        } elif float(now - self._respawn_start_ns) / 1e9 >= self.bond_respawn_max_duration {
            self.message(
                "Failed to re-establish connection from a server crash after maximum timeout."
            )
            self.destroy_timer(self._respawn_timer)
        }
    }
}
