#: The JaiPX4 flight stack in lockstep: one `step` per simulator sensor frame runs PX4's modules in the order the
#: SITL work queues run them (rate loop and allocation on the gyro, then sensors, EKF2, flight task, position and
#: attitude control) and leaves the motor outputs for the simulator.
import std.math as math
from .paramstore import ParamStore
from .sensors import SensorFrontEnd
from .ekf2 import Ekf2
from .controllers import PositionControlModule, AttitudeControlModule, RateControlModule
from .topics import TrajectorySetpoint, VehicleConstraints, VehicleControlMode, VehicleLandDetected, HoverThrustEstimate, VehicleAttitudeSetpoint

#: Every module and topic of one vehicle.
pub class FlightStack {
    pub var params: ParamStore
    pub var sensors: SensorFrontEnd
    pub var ekf2: Ekf2
    pub var pos: PositionControlModule
    pub var att: AttitudeControlModule
    pub var rate: RateControlModule
    pub var mode: VehicleControlMode
    pub var land: VehicleLandDetected
    pub var hte: HoverThrustEstimate
    pub var trajectory: TrajectorySetpoint
    pub var constraints: VehicleConstraints
    pub var att_sp: VehicleAttitudeSetpoint
    pub var armed: bool
    pub var now: int
    pub var motors: list[float]
    var trajectory_new: bool
    var hte_new: bool

    pub fn init(self, params: ParamStore) {
        self.params = params
        self.sensors = SensorFrontEnd(
            params.get("SENS_BARO_RATE"),
            params.get("SENS_MAG_RATE"),
            params.get_int("SENS_GNSS0_DELAY")
        )
        self.ekf2 = Ekf2(params)
        self.pos = PositionControlModule(params)
        self.att = AttitudeControlModule(params)
        self.rate = RateControlModule(params)
        self.mode = VehicleControlMode()
        self.land = VehicleLandDetected()
        self.hte = HoverThrustEstimate()
        self.trajectory = TrajectorySetpoint()
        self.constraints = VehicleConstraints()
        self.att_sp = VehicleAttitudeSetpoint()
        self.armed = false
        self.now = 0
        self.motors = [0.0, 0.0, 0.0, 0.0]
        self.trajectory_new = false
        self.hte_new = false
    }

    #: Publish a trajectory setpoint (as a flight task does) for the next position-control cycle.
    pub fn publish_trajectory(self, sp: TrajectorySetpoint) -> void {
        self.trajectory = sp
        self.trajectory_new = true
    }

    #: The rate loop on the newest gyro FIFO sample: bias-corrected rates, rate control, allocation.
    pub fn rate_loop(self) -> void {
        let s = self.sensors
        let e = self.ekf2
        let g: list[float] = [0.0, 0.0, 0.0]
        for k in 0..3 { g[k] = s.gyro_fifo[k] - (if e.bias_valid { e.gyro_bias[k] } else { 0.0 }) }
        let landed = self.land.maybe_landed or self.land.landed
        let thrust = if self.mode.flag_control_rates_enabled { self.att.thrust_body } else { [0.0, 0.0, 0.0] }
        self.rate.run(s.gyro_fifo_ts, g, self.att.rates_sp, thrust, self.armed, landed)
        self.motors = if self.armed { self.rate.motors.copy() } else { [0.0, 0.0, 0.0, 0.0] }
    }

    #: Everything downstream of the IMU for this sensor frame: EKF2, then position and attitude control.
    pub fn estimate_and_control(self) -> void {
        let s = self.sensors
        if not s.imu_new { return }
        let e = self.ekf2
        e.system_flags(
            s.imu_ts,
            self.armed,
            not self.land.landed,
            self.land.at_rest,
            self.land.in_ground_effect
        )
        if e.run(s) {
            let hte: HoverThrustEstimate? = if self.hte_new { self.hte } else { null }
            let sp: TrajectorySetpoint? = if self.trajectory_new { self.trajectory } else { null }
            self.hte_new = false
            self.trajectory_new = false
            self.pos.run(e.lpos, self.mode, self.land, hte, sp, self.constraints)
            if self.pos.published { self.att_sp = self.pos.att_sp }
        }
        self.att.run(e.att, self.mode, self.att_sp)
    }

    #: Set a new hover thrust estimate (from the estimator module).
    pub fn publish_hte(self, h: HoverThrustEstimate) -> void {
        self.hte = h
        self.hte_new = true
    }
}
