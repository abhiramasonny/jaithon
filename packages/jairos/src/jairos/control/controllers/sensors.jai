#: imu_sensor_broadcaster and force_torque_sensor_broadcaster: publish a sensor's state interfaces as
#: `sensor_msgs/Imu` on `~/imu` and `geometry_msgs/WrenchStamped` on `~/wrench`.
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...msg.sensor_msgs import Imu
from ...msg.geometry_msgs import WrenchStamped
from ..hardware import ReturnType
from ..controller import ControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller

let _IMU = [
    "orientation.x",
    "orientation.y",
    "orientation.z",
    "orientation.w",
    "angular_velocity.x",
    "angular_velocity.y",
    "angular_velocity.z",
    "linear_acceleration.x",
    "linear_acceleration.y",
    "linear_acceleration.z",
]

let _FT = ["force.x", "force.y", "force.z", "torque.x", "torque.y", "torque.z"]

#: imu_sensor_broadcaster/IMUSensorBroadcaster: parameters `sensor_name`, `frame_id` and the three
#: `static_covariance_*` arrays (9 values each).
pub class IMUSensorBroadcaster extends ControllerInterface {
    pub var sensor: str
    pub var frame_id: str
    pub var cov: list[list[float]]
    pub var pub_: any
    pub var slots: list[int]

    pub fn init(self) {
        super.init()
        self.sensor = ""
        self.frame_id = ""
        self.cov = []
        self.pub_ = null
        self.slots = []
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        self.param("sensor_name", "")
        self.param("frame_id", "")
        for k in ["orientation", "angular_velocity", "linear_acceleration"] {
            self.floats("static_covariance_" + k)
        }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.sensor = self.param("sensor_name", "")
        self.frame_id = self.param("frame_id", "")
        if self.sensor == "" {
            self.get_logger().error("'sensor_name' parameter has to be specified.")
            return TransitionCallbackReturn.ERROR
        }
        if self.frame_id == "" {
            self.get_logger().error("'frame_id' parameter has to be provided.")
            return TransitionCallbackReturn.ERROR
        }
        self.cov = []
        for k in ["orientation", "angular_velocity", "linear_acceleration"] {
            let c = self.floats("static_covariance_" + k)
            self.cov.push(if c.len() == 9 { c } else { [0.0] * 9 })
        }
        if self.pub_ == null { self.pub_ = self.get_node().publisher(Imu, "~/imu") }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            _IMU.map(|i| self.sensor + "/" + i)
        )
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.slots = self.state_interfaces.map(|s| s.slot)
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn update(self, time: Time, period: Duration) -> ReturnType {
        let v = self.values
        let s = self.slots
        let m = Imu()
        m.header.stamp = time.to_msg()
        m.header.frame_id = self.frame_id
        m.orientation.x = v[s[0]]
        m.orientation.y = v[s[1]]
        m.orientation.z = v[s[2]]
        m.orientation.w = v[s[3]]
        m.angular_velocity.x = v[s[4]]
        m.angular_velocity.y = v[s[5]]
        m.angular_velocity.z = v[s[6]]
        m.linear_acceleration.x = v[s[7]]
        m.linear_acceleration.y = v[s[8]]
        m.linear_acceleration.z = v[s[9]]
        m.orientation_covariance = self.cov[0]
        m.angular_velocity_covariance = self.cov[1]
        m.linear_acceleration_covariance = self.cov[2]
        self.pub_.publish(m)
        return ReturnType.OK
    }
}

#: force_torque_sensor_broadcaster/ForceTorqueSensorBroadcaster: `sensor_name` (all six interfaces) or
#: `interface_names.force.x` ... `interface_names.torque.z` (any subset, the rest read 0), and `frame_id`.
pub class ForceTorqueSensorBroadcaster extends ControllerInterface {
    pub var names: list[str]
    pub var frame_id: str
    pub var pub_: any
    pub var slots: list[int]

    pub fn init(self) {
        super.init()
        self.names = []
        self.frame_id = ""
        self.pub_ = null
        self.slots = []
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        self.param("sensor_name", "")
        self.param("frame_id", "")
        for k in _FT { self.param("interface_names." + k, "") }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        let sensor: str = self.param("sensor_name", "")
        let given = _FT.map(|k| str(self.param("interface_names." + k, "")))
        let any_given = given.any(|g| g != "")
        if sensor == "" and not any_given {
            self.get_logger().error(
                "'sensor_name' or at least one 'interface_names.[force|torque].[x|y|z]' parameter has to be specified."
            )
            return TransitionCallbackReturn.ERROR
        }
        if sensor != "" and any_given {
            self.get_logger().error(
                "both 'sensor_name' and 'interface_names.[force|torque].[x|y|z]' parameters can not be specified together."
            )
            return TransitionCallbackReturn.ERROR
        }
        self.frame_id = self.param("frame_id", "")
        if self.frame_id == "" {
            self.get_logger().error("'frame_id' parameter has to be provided.")
            return TransitionCallbackReturn.ERROR
        }
        self.names = if sensor != "" { _FT.map(|k| sensor + "/" + k) } else { given }
        if self.pub_ == null { self.pub_ = self.get_node().publisher(WrenchStamped, "~/wrench") }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            self.names.filter(|n| n != "")
        )
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.slots = []
        for n in self.names {
            var slot = -1
            for s in self.state_interfaces {
                if s.name == n { slot = s.slot }
            }
            self.slots.push(slot)
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn get(self, i: int) -> float {
        return if self.slots[i] >= 0 { self.values[self.slots[i]] } else { 0.0 }
    }

    pub fn update(self, time: Time, period: Duration) -> ReturnType {
        let m = WrenchStamped()
        m.header.stamp = time.to_msg()
        m.header.frame_id = self.frame_id
        m.wrench.force.x = self.get(0)
        m.wrench.force.y = self.get(1)
        m.wrench.force.z = self.get(2)
        m.wrench.torque.x = self.get(3)
        m.wrench.torque.y = self.get(4)
        m.wrench.torque.z = self.get(5)
        self.pub_.publish(m)
        return ReturnType.OK
    }
}

register_controller("imu_sensor_broadcaster/IMUSensorBroadcaster", IMUSensorBroadcaster)
register_controller(
    "force_torque_sensor_broadcaster/ForceTorqueSensorBroadcaster",
    ForceTorqueSensorBroadcaster
)
