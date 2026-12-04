#: Fixed-wing and VTOL scenarios, each flown as one PX4 mission and timed in PX4 milliseconds: a fixed-wing
#: runway takeoff to the east, a waypoint circuit with an altitude change and a timed loiter, then a straight-in
#: approach and landing; the VTOL equivalent with a VTOL takeoff and VTOL landing; and optionally an offboard
#: aerobatic phase (a held 45 degree bank, then a pull-up with the throttle cut into a stall, and the recovery)
#: inserted on the leg to the loiter, after which the mission resumes.
import std.math as math
from std.time import monotonic_ns
from .scenario import Gcs, MAV_CMD_ARM, MAV_CMD_SET_MODE, OFFBOARD_MODE

pub const NAV_TAKEOFF: int = 22
pub const NAV_WAYPOINT: int = 16
pub const NAV_LOITER_TIME: int = 19
pub const NAV_LAND: int = 21
pub const NAV_VTOL_TAKEOFF: int = 84
pub const NAV_VTOL_LAND: int = 85

#: `(command, east, north, rel_alt, param1, param2, param3, param4)` of the fixed-wing circuit, metres from home.
pub fn circuit() -> list[list[float]] {
    return [
        [22.0, 300.0, 0.0, 30.0, 0.0, 0.0, 0.0, math.NAN],
        [16.0, 700.0, 0.0, 40.0, 0.0, 0.0, 0.0, math.NAN],
        [16.0, 700.0, 400.0, 50.0, 0.0, 0.0, 0.0, math.NAN],
        [19.0, 300.0, 400.0, 50.0, 30.0, 0.0, 80.0, 0.0],
        [16.0, -500.0, 250.0, 40.0, 0.0, 0.0, 0.0, math.NAN],
        [16.0, -500.0, 0.0, 25.0, 0.0, 0.0, 0.0, math.NAN],
        [21.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.NAN],
    ]
}

#: The VTOL circuit: VTOL takeoff toward the east, the same shape flown in fixed-wing, and a VTOL landing at home.
pub fn vtol_circuit() -> list[list[float]] {
    return [
        [84.0, 200.0, 0.0, 20.0, 0.0, 0.0, 0.0, math.NAN],
        [16.0, 700.0, 0.0, 40.0, 0.0, 0.0, 0.0, math.NAN],
        [16.0, 700.0, 400.0, 50.0, 0.0, 0.0, 0.0, math.NAN],
        [19.0, 300.0, 400.0, 50.0, 30.0, 0.0, 80.0, 0.0],
        [16.0, -300.0, 250.0, 40.0, 0.0, 0.0, 0.0, math.NAN],
        [16.0, -300.0, 0.0, 30.0, 0.0, 0.0, 0.0, math.NAN],
        [85.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.NAN],
    ]
}

#: `(name, roll_deg, pitch_deg, thrust, seconds)` of the offboard aerobatic phase.
pub fn aero_phases() -> list[tuple[str, float, float, float, float]] {
    return [
        ("level_in", 0.0, 3.0, 0.65, 3.0),
        ("bank45", 45.0, 5.0, 0.8, 8.0),
        ("level", 0.0, 3.0, 0.65, 5.0),
        ("pullup", 0.0, 30.0, 0.0, 5.0),
        ("recover_dive", 0.0, -5.0, 0.9, 4.0),
        ("recover_level", 0.0, 3.0, 0.7, 5.0),
    ]
}

#: Mission items for `Gcs.upload` from `plan` around the home position.
pub fn mission(home_lat: int, home_lon: int, plan: list[list[float]]) -> list[list[any]] {
    let lat0 = home_lat / 1e7
    let lon0 = home_lon / 1e7
    let out: list[list[any]] = []
    for c in plan {
        let lat = lat0 + math.degrees(c[2] / 6371000.0)
        let lon = lon0 + math.degrees(c[1] / (6371000.0 * math.cos(math.radians(lat0))))
        let item: list[any] = [
            int(c[0]),
            int(math.round(lat * 1e7)),
            int(math.round(lon * 1e7)),
            c[3],
            c[4],
            c[5],
            c[6],
            c[7],
        ]
        out.push(item)
    }
    return out
}

#: Runs a mission (`plan`, default the fixed-wing circuit) against PX4 through `gcs`, advancing the simulator
#: with `pump`; with `aero` the offboard phase of `aero_phases` runs when PX4 starts item 3.
pub class FwScenario {
    pub var gcs: Gcs
    pub var pump: fn() -> void
    pub var plan: list[list[float]]
    pub var aero: bool
    pub var events: dict[str, int]
    pub var ok: bool

    pub fn init(
        self,
        gcs: Gcs,
        pump: fn() -> void,
        plan: list[list[float]]? = null,
        aero: bool = false
    ) {
        self.gcs = gcs
        self.pump = pump
        self.plan = plan ?? circuit()
        self.aero = aero
        self.events = {}
        self.ok = false
    }

    fn until(self, done: fn() -> bool, seconds: float, what: str) -> bool {
        let start = self.gcs.time_ms
        let wall = monotonic_ns()
        while not done() {
            self.pump()
            self.gcs.poll()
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

    fn wait(self, seconds: float) -> void {
        let g = self.gcs
        let end = g.time_ms + int(seconds * 1000.0)
        let _ok = self.until(|| g.time_ms >= end, seconds + 5.0, "a pause")
    }

    fn mark(self, name: str) -> void {
        self.events[name] = self.gcs.time_ms
        print(f"[{self.gcs.time_ms / 1000.0:.3f}] == {name}")
    }

    fn command(self, cmd: int, params: list[float], what: str, attempts: int) -> bool {
        let g = self.gcs
        for _k in 0..attempts {
            g.command(cmd, params)
            let start = g.time_ms
            let _got = self.until(|| g.acks.contains(cmd) or g.time_ms - start > 1000, 5.0, what)
            if g.acks.get(cmd) == 0 { return true }
            self.wait(1.0)
        }
        print(f"{what} was refused")
        return false
    }

    fn fly_aero(self) -> bool {
        let g = self.gcs
        if not self.until(|| g.mission_current >= 3, 300.0, "mission item 3") { return false }
        self.wait(3.0)
        let yaw = g.attitude[2]
        g.hold_attitude(0.0, math.radians(3.0), yaw, 0.65)
        self.wait(1.0)
        if not self.command(MAV_CMD_SET_MODE, [1.0, OFFBOARD_MODE], "offboard", 5) { return false }
        for (k, phase) in aero_phases().enumerate() {
            let (name, roll, pitch, thrust, seconds) = phase
            g.marker(k + 1)
            g.hold_attitude(math.radians(roll), math.radians(pitch), yaw, thrust)
            self.mark(name)
            self.wait(seconds)
        }
        g.marker(aero_phases().len() + 1)
        if not self.command(MAV_CMD_SET_MODE, [1.0, 4.0, 4.0], "mission resume", 5) { return false }
        g.release()
        self.mark("resume")
        return true
    }

    #: Upload the plan, arm, start the mission and wait for the landing and disarm; true on success.
    pub fn run(self) -> bool {
        let g = self.gcs
        if not self.until(|| g.heard and g.lat != 0 and g.logging, 300.0, "PX4") { return false }
        self.mark("logging")
        self.wait(15.0)
        g.home_lat = g.lat
        g.home_lon = g.lon
        g.upload(mission(g.home_lat, g.home_lon, self.plan))
        if not self.until(|| g.mission_acked >= 0, 30.0, "mission upload") { return false }
        if g.mission_acked != 0 { return false }
        self.mark("ready")
        if not self.command(MAV_CMD_ARM, [1.0], "arming", 30) { return false }
        if not self.until(|| g.armed, 10.0, "the armed heartbeat") { return false }
        self.mark("armed")
        if not self.command(MAV_CMD_SET_MODE, [1.0, 4.0, 4.0], "mission start", 5) { return false }
        self.mark("mission")
        if self.aero and not self.fly_aero() { return false }
        if not self.until(|| not g.armed, 900.0, "landing") { return false }
        self.mark("landed")
        self.wait(2.0)
        self.ok = true
        return true
    }
}
