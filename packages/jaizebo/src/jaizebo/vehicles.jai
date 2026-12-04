#: The PX4 SITL vehicles jaiZebo flies: airframe, gz model and world, and the parameters that make
#: PX4's simulator_mavlink path drive the same actuators the gz path drives.

#: One PX4 gz vehicle. `outputs` lists `PWM_MAIN_FUNCn` in channel order: the `SIM_GZ_EC_FUNCn` motor
#: functions, then the `SIM_GZ_SV_FUNCn` servo functions, so HIL channel k is the k-th gz output.
pub class Vehicle {
    pub var name: str
    pub var autostart: int
    pub var model: str
    pub var world: str
    pub var motors: int
    pub var outputs: list[int]
    #: Scenario parameters set for both simulators (on top of `px4.COMMON_PARAMS`).
    pub var scenario_params: dict[str, str]
    #: `fw` or `vtol`: which mission `fleet` flies.
    pub var kind: str

    pub fn init(
        self,
        name: str,
        autostart: int,
        model: str,
        world: str,
        motors: int,
        outputs: list[int],
        scenario_params: dict[str, str],
        kind: str = "fw"
    ) {
        self.name = name
        self.autostart = autostart
        self.model = model
        self.world = world
        self.motors = motors
        self.outputs = outputs
        self.scenario_params = scenario_params
        self.kind = kind
    }

    #: Parameters that undo what the mavlink simulator path changes, so PX4 behaves as it does under gz.
    pub fn mavlink_params(self) -> dict[str, str] {
        let p: dict[str, str] = {
            "SIM_GZ_EN": "0",
            "SENS_GNSS0_DELAY": "110",
            "SENS_GNSS1_DELAY": "110",
            "EKF2_MULTI_IMU": "0",
            "SENS_IMU_MODE": "1",
        }
        for (k, f) in self.outputs.enumerate() { p[f"PWM_MAIN_FUNC{k + 1}"] = f"{f}" }
        return p
    }
}

#: The vehicles by name. `x500` matches `px4.MAVLINK_PARAMS`. Fixed-wing mission landings abort by default
#: when no rangefinder reports terrain (`FW_LND_ABORT` bit 0) and the gz models carry none, so it is cleared.
pub fn all() -> dict[str, Vehicle] {
    return {
        "x500": Vehicle("x500", 4001, "x500", "default", 4, [101, 102, 103, 104], {}),
        "rc_cessna": Vehicle(
            "rc_cessna",
            4003,
            "rc_cessna",
            "default",
            1,
            [101, 201, 202, 203, 204, 205, 206],
            {"FW_LND_ABORT": "0"}
        ),
        "standard_vtol": Vehicle(
            "standard_vtol",
            4004,
            "standard_vtol",
            "default",
            5,
            [101, 102, 103, 104, 105, 201, 202, 203],
            {},
            "vtol"
        ),
        "quadtailsitter": Vehicle(
            "quadtailsitter",
            4018,
            "quadtailsitter",
            "default",
            4,
            [101, 102, 103, 104],
            {},
            "vtol"
        ),
    }
}

#: The vehicle called `name`.
pub fn get(name: str) -> Vehicle {
    let v = all().get(name)
    if v is null {
        throw ValueError(f"unknown vehicle {name}: expected one of {all().keys().sorted()}")
    }
    return v ?? (throw ValueError("unreachable"))
}
