#: The Phase 2/3 flight scenarios, flown by `Gcs` against any autopilot (PX4 SITL or JaiPX4) and timed in the
#: vehicle's clock: `mission` (takeoff, hover, 10 m square, landing), `steps` (offboard position, altitude, yaw
#: and velocity steps, then a landing) and `wind` (the mission in a 5 m/s east, 2 m/s north wind).
import std.math as math
from std.time import monotonic_ns
from .gcs import Gcs, square_mission, qgc_plan, MAV_CMD_RTL, MAV_CMD_ARM, MAV_CMD_TAKEOFF, MAV_CMD_LAND, MAV_CMD_SET_MODE, AUTO_LOITER, OFFBOARD

#: The failsafe scenarios `Scenario.failsafe` flies.
pub let FAILSAFES: list[str] = ["dll", "geofence", "battery"]

#: Runs a scenario, advancing the simulation through `pump` and recording phase times (vehicle milliseconds).
pub class Scenario {
    pub var gcs: Gcs
    pub var pump: fn() -> void
    pub var events: dict[str, int]
    pub var ok: bool
    pub var wall_limit: float
    #: The joystick MANUAL_CONTROL sample (x, y, z, r) streamed at 20 Hz while `sticks_on`.
    pub var sticks: list[int]
    pub var sticks_on: bool
    var sticks_next: int

    pub fn init(self, gcs: Gcs, pump: fn() -> void) {
        self.gcs = gcs
        self.pump = pump
        self.events = {}
        self.ok = false
        self.wall_limit = 600.0
        self.sticks = [0, 0, 500, 0]
        self.sticks_on = false
        self.sticks_next = 0
    }

    fn _until(self, done: fn() -> bool, seconds: float, what: str) -> bool {
        let start = self.gcs.time_ms
        let wall = monotonic_ns()
        while not done() {
            self.pump()
            self.gcs.poll()
            if self.sticks_on and self.gcs.time_ms >= self.sticks_next {
                let s = self.sticks
                self.gcs.manual_control(s[0], s[1], s[2], s[3])
                self.sticks_next = self.gcs.time_ms + 50
            }
            if self.gcs.heard and self.gcs.time_ms - start > int(seconds * 1000.0) {
                print(f"timeout waiting for {what}")
                return false
            }
            if (monotonic_ns() - wall) / 1e9 > seconds * 20.0 + 120.0 {
                print(f"wall-clock timeout waiting for {what}")
                return false
            }
        }
        return true
    }

    fn _wait(self, seconds: float) -> void {
        let until = self.gcs.time_ms + int(seconds * 1000.0)
        let g = self.gcs
        let _ok = self._until(|| g.time_ms >= until, seconds + 5.0, "a pause")
    }

    fn _mark(self, name: str) -> void {
        self.events[name] = self.gcs.time_ms
        print(f"[{self.gcs.time_ms / 1000.0:.3f}] == {name}")
    }

    fn _command(self, cmd: int, params: list[float], what: str, attempts: int = 30) -> bool {
        let g = self.gcs
        for _k in 0..attempts {
            g.command(cmd, params)
            let start = g.time_ms
            let _got = self._until(|| g.acks.contains(cmd) or g.time_ms - start > 1000, 5.0, what)
            if g.acks.get(cmd) == 0 { return true }
            self._wait(1.0)
        }
        print(f"{what} was refused")
        return false
    }

    fn _ready(self) -> bool {
        let g = self.gcs
        if not self._until(|| g.heard and g.lat != 0 and g.logging, 300.0, "the autopilot") {
            return false
        }
        self._mark("logging")
        self._wait(15.0)
        return true
    }

    fn _takeoff(self) -> bool {
        let g = self.gcs
        if not self._command(MAV_CMD_ARM, [1.0], "arming") { return false }
        self._mark("armed")
        let nan = math.NAN
        if not self._command(MAV_CMD_TAKEOFF, [0.0, 0.0, 0.0, nan, nan, nan, nan], "takeoff", 3) {
            return false
        }
        self._mark("takeoff")
        if not self._until(|| g.custom_mode == AUTO_LOITER and g.position[2] < -4.0, 60.0, "takeoff to finish") {
            return false
        }
        self._mark("hover")
        return true
    }

    #: Takeoff to 5 m, a `hover_seconds` hover, a `side` metre square mission at 5 m and its landing.
    pub fn mission(self, side: float = 10.0, hover_seconds: float = 20.0) -> bool {
        let g = self.gcs
        if not self._ready() { return false }
        g.upload(square_mission(g.lat, g.lon, side, 5.0))
        if not self._until(|| g.mission_acked >= 0, 30.0, "mission upload") { return false }
        if g.mission_acked != 0 { return false }
        self._mark("ready")
        if not self._takeoff() { return false }
        self._wait(hover_seconds)
        if not self._command(MAV_CMD_SET_MODE, [1.0, 4.0, 4.0], "mission start", 3) { return false }
        self._mark("mission")
        if not self._until(|| not g.armed, 300.0, "landing") { return false }
        self._mark("landed")
        self._wait(2.0)
        self.ok = true
        return true
    }

    #: QGroundControl's flow: upload a plan with a takeoff item and Return, arm, MISSION_START, until disarmed.
    pub fn qgc(self) -> bool {
        let g = self.gcs
        if not self._ready() { return false }
        g.upload(qgc_plan(g.lat, g.lon))
        if not self._until(|| g.mission_acked >= 0, 30.0, "mission upload") { return false }
        if g.mission_acked != 0 { return false }
        self._mark("ready")
        if not self._command(MAV_CMD_ARM, [1.0], "arming") { return false }
        self._mark("armed")
        if not self._command(300, [0.0, 4.0], "mission start", 3) { return false }
        self._mark("mission")
        if not self._until(|| g.armed and g.landed_state == 2, 60.0, "the climb") { return false }
        if not self._until(|| not g.armed, 300.0, "the return landing") { return false }
        self._mark("landed")
        self._wait(2.0)
        self.ok = true
        return true
    }

    #: Takeoff and hover, then MAV_CMD_INJECT_FAILURE GPS off (instance 1) until the position-loss failsafe has
    #: landed and disarmed, then GPS back on.
    pub fn posloss(self) -> bool {
        let g = self.gcs
        if not self._ready() { return false }
        self._mark("ready")
        if not self._takeoff() { return false }
        self._wait(10.0)
        if not self._command(420, [4.0, 1.0, 1.0], "gps off", 3) { return false }
        self._mark("gps_off")
        if not self._until(|| not g.armed, 180.0, "the failsafe landing") { return false }
        self._mark("landed")
        self._wait(2.0)
        if not self._command(420, [4.0, 0.0, 1.0], "gps on", 3) { return false }
        self._mark("gps_on")
        self._wait(20.0)
        self.ok = true
        return true
    }

    fn _hold_offboard(self, seconds: float, sp: fn() -> void) -> void {
        let g = self.gcs
        let until = g.time_ms + int(seconds * 1000.0)
        let next: list[int] = [0]
        let done = fn() -> bool {
            if g.time_ms >= next[0] {
                sp()
                next[0] = g.time_ms + 50
            }
            return g.time_ms >= until
        }
        let _ok = self._until(done, seconds + 5.0, "an offboard step")
    }

    #: Takeoff, then offboard steps: 5 m north, 5 m east, 3 m up, a 90 degree yaw, a 3 m/s north velocity and
    #: a stop, each held 6 s, then a landing.
    pub fn steps(self) -> bool {
        let g = self.gcs
        if not self._ready() { return false }
        self._mark("ready")
        if not self._takeoff() { return false }
        self._wait(5.0)
        let x0 = g.position[0]
        let y0 = g.position[1]
        let z0 = g.position[2]
        let yaw0 = g.attitude[2]
        self._hold_offboard(1.0, || g.offboard_position(x0, y0, z0, yaw0))
        if not self._command(MAV_CMD_SET_MODE, [1.0, 6.0, 0.0], "offboard", 3) { return false }
        self._mark("offboard")
        self._hold_offboard(6.0, || g.offboard_position(x0 + 5.0, y0, z0, yaw0))
        self._mark("step_north")
        self._hold_offboard(6.0, || g.offboard_position(x0 + 5.0, y0 + 5.0, z0, yaw0))
        self._mark("step_east")
        self._hold_offboard(6.0, || g.offboard_position(x0 + 5.0, y0 + 5.0, z0 - 3.0, yaw0))
        self._mark("step_up")
        let yaw1 = yaw0 + math.PI / 2.0
        self._hold_offboard(6.0, || g.offboard_position(x0 + 5.0, y0 + 5.0, z0 - 3.0, yaw1))
        self._mark("step_yaw")
        self._hold_offboard(4.0, || g.offboard_velocity(3.0, 0.0, 0.0, yaw1))
        self._mark("step_velocity")
        self._hold_offboard(6.0, || g.offboard_velocity(0.0, 0.0, 0.0, yaw1))
        self._mark("stop")
        if not self._command(MAV_CMD_LAND, [], "land", 3) { return false }
        self._mark("land")
        if not self._until(|| not g.armed, 120.0, "landing") { return false }
        self._mark("landed")
        self._wait(2.0)
        self.ok = true
        return true
    }

    fn _stick(self, x: int, y: int, z: int, r: int, seconds: float, name: str) -> void {
        self.sticks = [x, y, z, r]
        self._mark(name)
        self._wait(seconds)
    }

    #: Joystick flight over MAVLink MANUAL_CONTROL at 20 Hz (COM_RC_IN_MODE 1): arm by the stick gesture in
    #: Position mode, climb by throttle to 5 m, Position steps (forward, right, yaw, climb), Altitude mode steps,
    #: Stabilized briefly, back to Position, descend by throttle to touchdown and disarm by the stick gesture.
    pub fn manual(self) -> bool {
        let g = self.gcs
        if not self._ready() { return false }
        if not self._set_params([("COM_RC_IN_MODE", 1.0, true)]) { return false }
        self.sticks_on = true
        self._stick(0, 0, 500, 0, 3.0, "ready")
        if not self._command(MAV_CMD_SET_MODE, [1.0, 3.0, 0.0], "position mode", 3) { return false }
        self._stick(0, 0, 500, 0, 1.0, "position_mode")
        self.sticks = [0, 0, 0, 1000]
        if not self._until(|| g.armed, 10.0, "the arm gesture") { return false }
        self._mark("armed")
        self._stick(0, 0, 500, 0, 2.0, "centre")
        self.sticks = [0, 0, 800, 0]
        self._mark("climb")
        if not self._until(|| g.position[2] < -5.0, 30.0, "the climb by throttle") { return false }
        self._stick(0, 0, 500, 0, 8.0, "hover")
        self._stick(600, 0, 500, 0, 4.0, "pos_forward")
        self._stick(0, 0, 500, 0, 6.0, "pos_stop1")
        self._stick(0, 600, 500, 0, 4.0, "pos_right")
        self._stick(0, 0, 500, 0, 6.0, "pos_stop2")
        self._stick(0, 0, 500, 500, 3.0, "pos_yaw")
        self._stick(0, 0, 500, 0, 5.0, "pos_stop3")
        self._stick(0, 0, 750, 0, 3.0, "pos_climb")
        self._stick(0, 0, 500, 0, 6.0, "pos_stop4")
        if not self._command(MAV_CMD_SET_MODE, [1.0, 2.0, 0.0], "altitude mode", 3) { return false }
        self._stick(0, 0, 500, 0, 3.0, "altitude")
        self._stick(400, 0, 500, 0, 3.0, "alt_forward")
        self._stick(0, 0, 500, 0, 5.0, "alt_stop1")
        self._stick(0, 0, 300, 0, 2.0, "alt_descend")
        self._stick(0, 0, 500, 0, 4.0, "alt_stop2")
        if not self._command(MAV_CMD_SET_MODE, [1.0, 7.0, 0.0], "stabilized mode", 3) {
            return false
        }
        self._stick(0, 0, 500, 0, 3.0, "stabilized")
        if not self._command(MAV_CMD_SET_MODE, [1.0, 3.0, 0.0], "position mode", 3) { return false }
        self._stick(0, 0, 500, 0, 8.0, "position")
        self.sticks = [0, 0, 150, 0]
        self._mark("descend")
        if not self._until(|| g.landed_state == 1 or not g.armed, 60.0, "touchdown") {
            return false
        }
        self._mark("touchdown")
        self.sticks = [0, 0, 0, -1000]
        if not self._until(|| not g.armed, 10.0, "the disarm gesture") { return false }
        self._mark("landed")
        self._stick(0, 0, 0, 0, 2.0, "release")
        self.sticks_on = false
        self.ok = true
        return true
    }

    #: Set each `(name, value, integer)` and wait until the autopilot reports it back.
    pub fn prime(self, params: list[tuple[str, float, bool]]) -> bool {
        let g = self.gcs
        if not self._until(|| g.heard and g.logging, 300.0, "the autopilot") { return false }
        return self._set_params(params)
    }

    #: Takeoff and a 10 s hover with `params` set, then the failsafe `kind` is provoked (`dll`: the ground station
    #: goes silent; `geofence`: an offboard 2 m/s flight north through an 8 m fence; `battery`: a fast simulated
    #: drain) and the scenario runs until the failsafe action has landed and disarmed the vehicle.
    pub fn failsafe(self, kind: str) -> bool {
        let g = self.gcs
        if not self._ready() { return false }
        let params: list[tuple[str, float, bool]] = if kind == "dll" {
            [("NAV_DLL_ACT", 2.0, true)]
        } elif kind == "geofence" {
            [("GF_MAX_HOR_DIST", 8.0, false), ("GF_ACTION", 3.0, true)]
        } else {
            [("SIM_BAT_DRAIN", 80.0, false), ("SIM_BAT_MIN_PCT", 0.0, false)]
        }
        if not self._set_params(params) { return false }
        self._mark("ready")
        if not self._takeoff() { return false }
        self._wait(10.0)
        self._mark("trigger")
        if kind == "dll" {
            g.silent = true
        } elif kind == "geofence" {
            let x0 = g.position[0]
            let y0 = g.position[1]
            let z0 = g.position[2]
            let yaw0 = g.attitude[2]
            self._hold_offboard(1.0, || g.offboard_position(x0, y0, z0, yaw0))
            if not self._command(MAV_CMD_SET_MODE, [1.0, 6.0, 0.0], "offboard", 3) { return false }
            self._mark("offboard")
            let until = g.time_ms + 20000
            let next: list[int] = [0]
            let entered: list[bool] = [false]
            let flying = fn() -> bool {
                if g.time_ms >= next[0] {
                    g.offboard_velocity(2.0, 0.0, 0.0, yaw0)
                    next[0] = g.time_ms + 50
                }
                if g.custom_mode == OFFBOARD {
                    entered[0] = true
                }
                return entered[0] and g.custom_mode != OFFBOARD or g.time_ms >= until
            }
            if not self._until(flying, 25.0, "the geofence breach") { return false }
            self._mark("breach")
        }
        if not self._until(|| not g.armed, 400.0, "the failsafe landing") { return false }
        self._mark("landed")
        g.silent = false
        self._wait(2.0)
        self.ok = true
        return true
    }

    fn _set_params(self, params: list[tuple[str, float, bool]]) -> bool {
        let g = self.gcs
        for (name, value, integer) in params {
            var done = false
            for _k in 0..10 {
                g.set_param(name, value, integer)
                let start = g.time_ms
                let _got = self._until(
                    || g.params.contains(name) or g.time_ms - start > 1000,
                    5.0,
                    name
                )
                if g.params.get(name) == value {
                    done = true
                    break
                }
            }
            if not done {
                print(f"the autopilot did not take {name} = {value}")
                return false
            }
        }
        self._wait(2.0)
        return true
    }

    #: The recorded trajectory as CSV: time (s), NED position and velocity, roll, pitch, yaw.
    pub fn track_csv(self) -> str {
        var lines: list[str] = ["t,x,y,z,vx,vy,vz,roll,pitch,yaw"]
        for r in self.gcs.track { lines.push(",".join([f"{x}" for x in r])) }
        return "\n".join(lines) + "\n"
    }
}
