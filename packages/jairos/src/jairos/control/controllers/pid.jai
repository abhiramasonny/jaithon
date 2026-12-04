#: pid_controller/PidController: a chainable PID per degree of freedom. References come from `~/reference`
#: (`control_msgs/MultiDOFCommand`) or, chained, from the controller that claims its reference interfaces.
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...msg.control_msgs import MultiDOFCommand, MultiDOFStateStamped, SingleDOFState
from ..hardware import ReturnType
from ..controller import ChainableControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import pid_step, is_finite

#: Parameters: `dof_names`, `reference_and_state_dof_names` (defaults to `dof_names`), `command_interface`,
#: `reference_and_state_interfaces` (one or two, such as `["position"]` or `["position", "velocity"]`),
#: `use_external_measured_states`, and `gains.<dof>.p|i|d|i_clamp_max|i_clamp_min|feedforward_gain|angle_wraparound`.
pub class PidController extends ChainableControllerInterface {
    pub var dofs: list[str]
    pub var state_dofs: list[str]
    pub var command_kind: str
    pub var kinds: list[str]
    pub var external: bool
    pub var gains: list[list[float]]
    pub var ff: list[float]
    pub var pid: list[list[float]]
    pub var measured: list[float]
    pub var ref_msg: MultiDOFCommand?
    pub var state_msg_values: list[float]
    pub var sub: any
    pub var meas_sub: any
    pub var state_pub: any
    pub var outputs: list[float]
    pub var errs: list[float]

    pub fn init(self) {
        super.init()
        self.chainable = true
        self.dofs = []
        self.state_dofs = []
        self.command_kind = ""
        self.kinds = []
        self.external = false
        self.gains = []
        self.ff = []
        self.pid = []
        self.measured = []
        self.ref_msg = null
        self.state_msg_values = []
        self.sub = null
        self.meas_sub = null
        self.state_pub = null
        self.outputs = []
        self.errs = []
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        self.strings("dof_names")
        self.strings("reference_and_state_dof_names")
        self.param("command_interface", "")
        self.strings("reference_and_state_interfaces")
        self.param("use_external_measured_states", false)
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.dofs = self.strings("dof_names")
        let rs = self.strings("reference_and_state_dof_names")
        self.state_dofs = if rs.is_empty() { self.dofs } else { rs }
        self.command_kind = self.param("command_interface", "")
        self.kinds = self.strings("reference_and_state_interfaces")
        self.external = self.param("use_external_measured_states", false)
        if self.dofs.is_empty() or
            self.command_kind == "" or
            self.kinds.is_empty() or
            self.kinds.len() > 2 {
            self.get_logger().error(
                "'dof_names', 'command_interface' and one or two 'reference_and_state_interfaces' are required"
            )
            return TransitionCallbackReturn.ERROR
        }
        if self.state_dofs.len() != self.dofs.len() {
            self.get_logger().error(
                "'reference_and_state_dof_names' must have as many entries as 'dof_names'"
            )
            return TransitionCallbackReturn.ERROR
        }
        self.gains = []
        self.ff = []
        self.pid = []
        for d in self.dofs {
            let lo: float = self.param(f"gains.{d}.i_clamp_min", -float("inf"))
            let hi: float = self.param(f"gains.{d}.i_clamp_max", float("inf"))
            self.gains.push(
                [
                    float(self.param(f"gains.{d}.p", 0.0)),
                    float(self.param(f"gains.{d}.i", 0.0)),
                    float(self.param(f"gains.{d}.d", 0.0)),
                    hi,
                    lo,
                ]
            )
            self.ff.push(self.param(f"gains.{d}.feedforward_gain", 0.0))
            self.pid.push([0.0, 0.0, 0.0, 0.0])
        }
        let n = self.dofs.len()
        self.measured = [float("nan")] * (n * self.kinds.len())
        self.outputs = [0.0] * n
        self.errs = [0.0] * (2 * n)
        let node = self.get_node()
        if self.sub == null {
            self.sub = node.subscribe(MultiDOFCommand, "~/reference", self.on_reference)
            self.meas_sub = node.subscribe(MultiDOFCommand, "~/measured_state", self.on_measured)
            self.state_pub = node.publisher(MultiDOFStateStamped, "~/controller_state")
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn on_reference(self, msg: MultiDOFCommand) -> void {
        if msg.dof_names.len() != self.dofs.len() and msg.values.len() != self.dofs.len() {
            self.get_logger().error(
                "Size of input data names and values must match the number of DOFs"
            )
            return
        }
        self.ref_msg = msg
    }

    fn on_measured(self, msg: MultiDOFCommand) -> void {
        let n = self.dofs.len()
        for i in 0..min(n, msg.values.len()) { self.measured[i] = msg.values[i] }
        if self.kinds.len() == 2 {
            for i in 0..min(n, msg.values_dot.len()) { self.measured[n + i] = msg.values_dot[i] }
        }
    }

    pub fn on_export_reference_interfaces(self) -> list[str] {
        var out: list[str] = []
        for k in self.kinds {
            for d in self.state_dofs { out.push(d + "/" + k) }
        }
        return out
    }

    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            self.dofs.map(|d| d + "/" + self.command_kind)
        )
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        if self.external { return InterfaceConfiguration(InterfaceConfigurationType.NONE) }
        var names: list[str] = []
        for k in self.kinds {
            for d in self.state_dofs { names.push(d + "/" + k) }
        }
        return InterfaceConfiguration(InterfaceConfigurationType.INDIVIDUAL, names)
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        for i in 0..self.reference_slots.len() { self.set_reference(i, float("nan")) }
        for s in self.pid { for k in 0..4 { s[k] = 0.0 } }
        self.ref_msg = null
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn update_reference_from_subscribers(self, time: Time, period: Duration) -> ReturnType {
        let m = self.ref_msg
        if m == null { return ReturnType.OK }
        let msg = m ?? (throw RuntimeError("reference"))
        let n = self.dofs.len()
        for i in 0..n {
            self.set_reference(i, msg.values[i])
            if self.kinds.len() == 2 and msg.values_dot.len() == n {
                self.set_reference(n + i, msg.values_dot[i])
            }
        }
        self.ref_msg = null
        return ReturnType.OK
    }

    pub fn update_and_write_commands(self, time: Time, period: Duration) -> ReturnType {
        let n = self.dofs.len()
        let two = self.kinds.len() == 2
        if not self.external {
            for i in 0..self.state_interfaces.len() {
                self.measured[i] = self.values[self.state_interfaces[i].slot]
            }
        }
        let dt = float(period.nanoseconds) / 1e9
        for i in 0..n {
            let r = self.get_reference(i)
            let y = self.measured[i]
            var out = 0.0
            if is_finite(r) and is_finite(y) {
                if two {
                    let rd = self.get_reference(n + i)
                    if is_finite(rd) { out = rd * self.ff[i] }
                } else {
                    out = r * self.ff[i]
                }
                let e = r - y
                var ed = 0.0
                var use_dot = false
                if two {
                    let rd = self.get_reference(n + i)
                    let yd = self.measured[n + i]
                    if is_finite(rd) and is_finite(yd) {
                        ed = rd - yd
                        use_dot = true
                    }
                }
                out += pid_step(self.pid[i], self.gains[i], e, ed, dt, use_dot)
                self.errs[i] = e
                self.errs[n + i] = ed
                self.values[self.command_interfaces[i].slot] = out
            }
            self.outputs[i] = out
        }
        let st = MultiDOFStateStamped()
        st.header.stamp = time.to_msg()
        var states: list[any] = []
        for i in 0..n {
            states.push(SingleDOFState(self.dofs[i], self.get_reference(i), self.measured[i], if two {
                self.measured[n + i]
            } else {
                0.0
            }, self.errs[i], self.errs[n + i], dt, self.outputs[i]))
        }
        st.dof_states = states
        self.state_pub.publish(st)
        return ReturnType.OK
    }
}

register_controller("pid_controller/PidController", PidController)
