#: controller_manager's spawner as a node: loads, configures and activates controllers through the
#: controller manager's services, one request at a time from a timer, so it composes into any app.
from ..node import Node
from ..runtime import Context
from ..entities import Future
from ..params import Parameter
from ..param_services import AsyncParametersClient
from .controller import string_list_param
import jairos.msg.controller_manager_msgs as cmm

#: Parameters: `controllers` (names, in order), `controller_manager` (default `/controller_manager`),
#: `inactive` (load and configure only), `param_file` (set as `<name>.params_file` on the manager first)
#: and `controller_manager_timeout` (seconds to wait for the manager, default 10). `done` is true once
#: every controller reached its state, `failed` holds the error otherwise.
pub class Spawner extends Node {
    pub var names: list[str]
    pub var cm: str
    pub var inactive: bool
    pub var param_file: str
    pub var steps: list[(str, str)]
    pub var pending: Future?
    pub var current: (str, str)
    pub var done: bool
    pub var failed: str
    pub var deadline_ns: int
    pub var params_client: any
    pub var timer: any
    pub var clients: dict[str, any]

    pub fn init(
        self,
        name: str = "spawner",
        namespace: str = "",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {}
    ) {
        super.init(name, namespace, context, [], true, true, parameter_overrides)
        self.names = string_list_param(self, "controllers")
        self.cm = self.param("controller_manager", "/controller_manager")
        if not self.cm.starts_with("/") { self.cm = "/" + self.cm }
        self.inactive = self.param("inactive", false)
        self.param_file = self.param("param_file", "")
        let timeout: float = self.param("controller_manager_timeout", 10.0)
        self.deadline_ns = self.now().nanoseconds + int(timeout * 1e9)
        self.steps = [("list", "")]
        if self.param_file != "" {
            for n in self.names { self.steps.push(("params", n)) }
        }
        for n in self.names {
            self.steps.push(("load", n))
            self.steps.push(("configure", n))
        }
        if not self.inactive and self.names.len() > 0 { self.steps.push(("switch", "")) }
        self.pending = null
        self.current = ("", "")
        self.done = self.names.is_empty()
        self.failed = ""
        self.params_client = null
        self.clients = {}
        self.timer = self.create_wall_timer(0.02, self.tick)
    }

    fn fail(self, message: str) -> void {
        self.failed = message
        self.get_logger().error(message)
        self.timer.cancel()
    }

    fn tick(self) -> void {
        if self.done or self.failed != "" {
            self.timer.cancel()
            return
        }
        let p = self.pending
        if p != null {
            let f = p ?? (throw RuntimeError("pending"))
            if not f.done() { return }
            self.pending = null
            self.finish(self.current, f.result())
            return
        }
        if self.steps.is_empty() {
            self.done = true
            return
        }
        self.issue(self.steps[0])
    }

    fn client_for(self, srv: any, name: str) -> any {
        if not self.clients.has(name) {
            self.clients[name] = self.client(srv, self.cm + "/" + name)
        }
        let c = self.clients[name]
        if not c.service_is_ready() {
            if self.now().nanoseconds > self.deadline_ns {
                self.fail(f"Controller manager {self.cm} not available")
            }
            return null
        }
        return c
    }

    fn issue(self, step: (str, str)) -> void {
        let kind = step[0]
        let name = step[1]
        var f: any = null
        if kind == "list" {
            let c = self.client_for(cmm.ListControllers, "list_controllers")
            if c != null { f = c.call_async(cmm.ListControllers.Request()) }
        } elif kind == "params" {
            if self.params_client == null {
                self.params_client = AsyncParametersClient(self, self.cm)
            }
            f = self.params_client.set_parameters(
                [Parameter(name + ".params_file", self.param_file)]
            )
        } elif kind == "load" {
            let c = self.client_for(cmm.LoadController, "load_controller")
            if c != null { f = c.call_async(cmm.LoadController.Request(name: name)) }
        } elif kind == "configure" {
            let c = self.client_for(cmm.ConfigureController, "configure_controller")
            if c != null { f = c.call_async(cmm.ConfigureController.Request(name: name)) }
        } else {
            let c = self.client_for(cmm.SwitchController, "switch_controller")
            if c != null {
                f = c.call_async(
                    cmm.SwitchController.Request(
                        activate_controllers: self.names,
                        strictness: 2
                    )
                )
            }
        }
        if f != null {
            self.current = step
            self.pending = f
            self.steps.remove_at(0)
        }
    }

    fn finish(self, step: (str, str), result: any) -> void {
        let kind = step[0]
        let name = step[1]
        if kind == "list" {
            for c in result.controller {
                if self.names.contains(c.name) {
                    self.steps = self.steps.filter(|s| not (s[0] == "load" and s[1] == c.name))
                    if c.state != "unconfigured" {
                        self.steps = self.steps.filter(
                            |s| not (s[0] == "configure" and s[1] == c.name)
                        )
                    }
                }
            }
        } elif kind == "load" {
            if not result.ok {
                self.fail(f"Failed loading controller {name}")
                return
            }
            self.get_logger().info(f"Loaded {name}")
        } elif kind == "configure" {
            if not result.ok {
                self.fail(f"Failed to configure controller {name}")
                return
            }
            if self.inactive { self.get_logger().info(f"Configured {name}") }
        } elif kind == "switch" {
            if not result.ok {
                self.fail(f"Failed to activate controllers: {', '.join(self.names)}")
                return
            }
            for n in self.names { self.get_logger().info(f"Configured and activated {n}") }
        }
        if self.steps.is_empty() {
            self.done = true
            self.timer.cancel()
        }
    }
}
