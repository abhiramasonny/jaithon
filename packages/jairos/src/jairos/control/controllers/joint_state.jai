#: joint_state_broadcaster/JointStateBroadcaster: publishes every claimed state interface as
#: `sensor_msgs/JointState` on `/joint_states` and `control_msgs/DynamicJointState` on `/dynamic_joint_states`.
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...msg.sensor_msgs import JointState
from ...msg.control_msgs import DynamicJointState, InterfaceValue
from ..hardware import ReturnType
from ..controller import ControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import load

#: Parameters: `joints` and `interfaces` (both empty: every state interface), `extra_joints` (published
#: with zeros), `use_local_topics` (`~/joint_states` instead of `/joint_states`), `frame_id`, and
#: `map_interface_to_joint_state.position|velocity|effort` (which interface fills each field).
pub class JointStateBroadcaster extends ControllerInterface {
    pub var joints: list[str]
    pub var interfaces: list[str]
    pub var extra_joints: list[str]
    pub var frame_id: str
    pub var map_position: str
    pub var map_velocity: str
    pub var map_effort: str
    pub var joint_pub: any
    pub var dynamic_pub: any
    pub var names: list[str]
    pub var pos_slots: list[int]
    pub var vel_slots: list[int]
    pub var eff_slots: list[int]
    pub var groups: list[(str, list[str], list[int])]
    pub var scratch: list[float]

    pub fn init(self) {
        super.init()
        self.joints = []
        self.interfaces = []
        self.extra_joints = []
        self.frame_id = "base_link"
        self.map_position = "position"
        self.map_velocity = "velocity"
        self.map_effort = "effort"
        self.joint_pub = null
        self.dynamic_pub = null
        self.names = []
        self.pos_slots = []
        self.vel_slots = []
        self.eff_slots = []
        self.groups = []
        self.scratch = []
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        self.strings("joints")
        self.strings("interfaces")
        self.strings("extra_joints")
        self.param("use_local_topics", false)
        self.param("frame_id", "base_link")
        self.param("map_interface_to_joint_state.position", "position")
        self.param("map_interface_to_joint_state.velocity", "velocity")
        self.param("map_interface_to_joint_state.effort", "effort")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        if self.joints.is_empty() and self.interfaces.is_empty() {
            return InterfaceConfiguration(InterfaceConfigurationType.ALL)
        }
        var names: list[str] = []
        for j in self.joints {
            for i in self.interfaces { names.push(j + "/" + i) }
        }
        return InterfaceConfiguration(InterfaceConfigurationType.INDIVIDUAL, names)
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.joints = self.strings("joints")
        self.interfaces = self.strings("interfaces")
        self.extra_joints = self.strings("extra_joints")
        if self.joints.is_empty() != self.interfaces.is_empty() {
            self.get_logger().error(
                "'joints' and 'interfaces' parameters have to be specified together"
            )
            return TransitionCallbackReturn.ERROR
        }
        self.frame_id = self.param("frame_id", "base_link")
        self.map_position = self.param("map_interface_to_joint_state.position", "position")
        self.map_velocity = self.param("map_interface_to_joint_state.velocity", "velocity")
        self.map_effort = self.param("map_interface_to_joint_state.effort", "effort")
        let local = self.param("use_local_topics", false)
        let prefix = if local { "~/" } else { "/" }
        let n = self.get_node()
        self.joint_pub = n.publisher(JointState, prefix + "joint_states")
        self.dynamic_pub = n.publisher(DynamicJointState, prefix + "dynamic_joint_states")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.names = []
        self.pos_slots = []
        self.vel_slots = []
        self.eff_slots = []
        self.groups = []
        var by_prefix: dict[str, list[str]] = {}
        var slot_of: dict[str, int] = {}
        var prefixes: list[str] = []
        for s in self.state_interfaces {
            let p = s.get_prefix_name()
            if not by_prefix.has(p) {
                by_prefix[p] = []
                prefixes.push(p)
            }
            by_prefix[p].push(s.get_interface_name())
            slot_of[s.get_name()] = s.slot
        }
        for p in prefixes {
            let ifaces = by_prefix[p]
            if ifaces.contains(self.map_position) or
                ifaces.contains(self.map_velocity) or
                ifaces.contains(self.map_effort) {
                self.names.push(p)
                self.pos_slots.push(slot_of.get(p + "/" + self.map_position) ?? -1)
                self.vel_slots.push(slot_of.get(p + "/" + self.map_velocity) ?? -1)
                self.eff_slots.push(slot_of.get(p + "/" + self.map_effort) ?? -1)
            }
            self.groups.push((p, ifaces, ifaces.map(|i| slot_of[p + "/" + i])))
        }
        if self.names.is_empty() and self.extra_joints.is_empty() {
            self.get_logger().warn("None of requested interfaces exist. Controller will not run.")
            return TransitionCallbackReturn.ERROR
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn field(self, slots: list[int]) -> list[float] {
        var out: list[float] = []
        for s in slots { out.push(if s >= 0 { self.values[s] } else { float("nan") }) }
        for e in self.extra_joints { out.push(0.0) }
        return out
    }

    pub fn update(self, time: Time, period: Duration) -> ReturnType {
        let js = JointState()
        js.header.stamp = time.to_msg()
        js.header.frame_id = self.frame_id
        js.name = self.names + self.extra_joints
        js.position = self.field(self.pos_slots)
        js.velocity = self.field(self.vel_slots)
        js.effort = self.field(self.eff_slots)
        self.joint_pub.publish(js)
        let dj = DynamicJointState()
        dj.header.stamp = js.header.stamp
        dj.header.frame_id = self.frame_id
        var names: list[str] = []
        var vals: list[any] = []
        for g in self.groups {
            names.push(g[0])
            var data: list[float] = g[2].map(|s| 0.0)
            load(self.values, g[2], data)
            vals.push(InterfaceValue(g[1], data))
        }
        dj.joint_names = names
        dj.interface_values = vals
        self.dynamic_pub.publish(dj)
        return ReturnType.OK
    }
}

register_controller("joint_state_broadcaster/JointStateBroadcaster", JointStateBroadcaster)
