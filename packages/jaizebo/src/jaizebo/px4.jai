#: Starting an unmodified PX4 SITL binary against jaiZebo (simulator_mavlink over TCP) or against
#: stock Gazebo Harmonic (`gz_x500`), each in a fresh working directory with its log redirected.
import std.os as os
from std.io import write_file
from std.os import Process
import .vehicles as vehicles

#: Parameters set for both simulators so a scenario runs without a ground station or RC.
#: `SDLOG_PROFILE` 147 is PX4's 131 plus the high-rate set (attitude, rate setpoints and motors at full rate).
pub let COMMON_PARAMS: dict[str, str] = {
    "NAV_DLL_ACT": "0",
    "MIS_TAKEOFF_ALT": "5",
    "SDLOG_PROFILE": "147",
}

#: Overrides that undo what `px4-rc.mavlinksim` changes, so PX4 behaves as it does under gz_x500.
pub let MAVLINK_PARAMS: dict[str, str] = {
    "SIM_GZ_EN": "0",
    "PWM_MAIN_FUNC1": "101",
    "PWM_MAIN_FUNC2": "102",
    "PWM_MAIN_FUNC3": "103",
    "PWM_MAIN_FUNC4": "104",
    "SENS_GNSS0_DELAY": "110",
    "SENS_GNSS1_DELAY": "110",
    "EKF2_MULTI_IMU": "0",
    "SENS_IMU_MODE": "1",
}

#: The same overrides as parameters set over MAVLink on a first boot: `param set` skips a value equal
#: to the current one, so the environment cannot hold `SENS_IMU_MODE` at its firmware default of 1.
pub let PRIMED_PARAMS: list[tuple[str, float, bool]] = [
    ("SENS_IMU_MODE", 1.0, true),
    ("EKF2_MULTI_IMU", 0.0, true),
    ("SENS_GNSS0_DELAY", 110.0, true),
    ("SENS_GNSS1_DELAY", 110.0, true),
]

#: The PX4-Autopilot checkout: `$PX4_ROOT`, else `~/Developer/forks/PX4-Autopilot`.
pub fn root() -> str {
    return os.env("PX4_ROOT") ?? f"{os.home_dir()}/Developer/forks/PX4-Autopilot"
}

#: The SITL build directory holding `bin/px4` and `etc`.
pub fn build_dir() -> str { return f"{root()}/build/px4_sitl_default" }

#: Environment variables that select the simulator: `jaizebo` (TCP 127.0.0.1:4560) or `gz` on `world`,
#: for the PX4 gz vehicle `vehicle` (see `vehicles.jai`).
pub fn environment(
    simulator: str,
    world: str = "default",
    vehicle: str = "x500"
) -> dict[str, str] {
    let v = vehicles.get(vehicle)
    let env: dict[str, str] = {"PX4_SYS_AUTOSTART": f"{v.autostart}"}
    for (k, val) in COMMON_PARAMS.items() { env[f"PX4_PARAM_{k}"] = val }
    for (k, val) in v.scenario_params.items() { env[f"PX4_PARAM_{k}"] = val }
    if simulator == "gz" {
        env["PX4_SIMULATOR"] = "gz"
        env["PX4_SIM_MODEL"] = f"gz_{v.model}"
        env["PX4_GZ_WORLD"] = world
        env["HEADLESS"] = "1"
        env["GZ_IP"] = "127.0.0.1"
    } else {
        env["PX4_SIMULATOR"] = "jaizebo"
        env["PX4_SIM_HOST_ADDR"] = "127.0.0.1"
        let params = if vehicle == "x500" { MAVLINK_PARAMS } else { v.mavlink_params() }
        for (k, val) in params.items() { env[f"PX4_PARAM_{k}"] = val }
    }
    return env
}

#: The shell lines that start PX4 against jaiZebo by hand.
pub fn command_text(workdir: str) -> str {
    var lines: list[str] = [f"mkdir -p {workdir} && cd {workdir} && env \\"]
    let env = environment("jaizebo")
    for k in env.keys().sorted() { lines.push(f"  {k}={env[k]} \\") }
    lines.push(f"  {build_dir()}/bin/px4 -d -i 0 -w {workdir} {build_dir()}/etc")
    return "\n".join(lines)
}

#: Start PX4 for `simulator` in the empty directory `workdir`, writing its console to `workdir/px4.log`.
#: For gz the world file is copied into `workdir/worlds` so the Gazebo server's command line names
#: this run alone (`stop` kills by it), and `GZ_PARTITION` keeps its transport apart from other runs.
pub fn launch(
    simulator: str,
    workdir: str,
    world: str = "default",
    vehicle: str = "x500"
) -> Process {
    let _made = os.run_checked(["mkdir", "-p", f"{workdir}/worlds"])
    let env = os.environ()
    for (k, v) in environment(simulator, world, vehicle).items() { env[k] = v }
    if simulator == "gz" {
        let worlds = f"{workdir}/worlds"
        let _copied = os.run_checked(
            [
                "cp",
                f"{root()}/Tools/simulation/gz/worlds/{world}.sdf",
                f"{worlds}/{world}.sdf",
            ]
        )
        write_file(
            f"{workdir}/gz_env.sh",
            f". {build_dir()}/gz_env.sh\nexport PX4_GZ_WORLDS={worlds}\n"
        )
        env["GZ_PARTITION"] = f"jaizebo{os.pid()}"
    }
    env["JAIZEBO_PX4_LOG"] = f"{workdir}/px4.log"
    let px4 = f"{build_dir()}/bin/px4"
    let script = "ulimit -n 2048; exec \"$0\" \"$@\" > \"$JAIZEBO_PX4_LOG\" 2>&1 < /dev/null"
    return os.spawn(
        ["/bin/sh", "-c", script, px4, "-d", "-i", "0", "-w", workdir, f"{build_dir()}/etc"],
        workdir,
        env
    )
}

#: Stop PX4 and, for gz, the Gazebo server it started for `workdir`.
pub fn stop(p: Process, simulator: str, workdir: str) -> void {
    if p.poll() is null {
        p.terminate()
        var waited = 0
        while p.poll() is null and waited < 50 {
            let _r = os.run(["sleep", "0.1"])
            waited += 1
        }
        if p.poll() is null { p.kill() }
    }
    let _done = p.wait()
    if simulator == "gz" {
        let _killed = os.run(["pkill", "-f", f"{workdir}/worlds/"])
        let _r = os.run(["sleep", "1"])
    }
}
