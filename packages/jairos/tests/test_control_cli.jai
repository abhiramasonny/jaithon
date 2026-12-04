#: The ros2_control example as a separate process (an arm on mock hardware, the controller manager in a
#: real-time isolate, a trajectory run through the action), then `jros control` and `jros diagnostics` on it.
import std.os as os
from std.os import Completed, Process
from jairos.testing import claim_test_domain
from std.io import Path
from std.time import monotonic_ns, sleep_until_ns
from std.test import assert_eq, assert_true

let DOMAIN: int = claim_test_domain()

fn tests_dir() -> str {
    for line in __prim__.traceback() {
        let at = line.find("test_control_cli.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = os.cwd() + "/" + dir }
            return dir
        }
    }
    return Path(os.cwd()).join("packages", "jairos", "tests").to_str() + "/"
}

fn env() -> dict[str, str] {
    var e = os.environ()
    e["ROS_DOMAIN_ID"] = str(DOMAIN)
    e["ROS_LOG_DIR"] = f"{os.temp_dir()}/jairos_control_cli_{os.pid()}"
    e.remove("JROS_TRACEBACK")
    return e
}

fn jros(args: list[str]) -> Completed {
    let main = Path(tests_dir()).join("..", "src", "jairos", "cli", "main.jai").normalize().to_str()
    return os.run([os.exe_path(), "run", main, "--"] + args, environment: env())
}

fn wait_for(want: str, seconds: float) -> str {
    let deadline = monotonic_ns() + int(seconds * 1e9)
    var last = ""
    while monotonic_ns() < deadline {
        let r = jros(["control", "list_controllers"])
        last = r.stdout + r.stderr
        if r.stdout.contains(want) { return r.stdout }
        sleep_until_ns(monotonic_ns() + 200_000_000)
    }
    return last
}

fn test_example_and_control_verbs() -> void {
    let example = Path(tests_dir()).join("..", "examples", "control_arm", "control_arm.jai").normalize().to_str()
    let app = os.spawn([os.exe_path(), "run", example, "--", "hold:=true"], environment: env())
    app.close_stdin()
    try {
        let listed = wait_for("arm_controller", 60.0)
        let ready = wait_for("joint_trajectory_controller/JointTrajectoryController  active", 30.0)
        let lines = ready.strip().split("\n")
        assert_eq(lines.len(), 2, ready)
        assert_true(
            lines[0].starts_with(
                "joint_state_broadcaster joint_state_broadcaster/JointStateBroadcaster"
            ),
            ready
        )
        assert_true(lines[1].starts_with("arm_controller "), ready)
        let hi = jros(["control", "list_hardware_interfaces"])
        assert_true(
            hi.stdout.contains("command interfaces\n\tjoint1/position [available] [claimed]"),
            hi.stdout
        )
        assert_true(
            hi.stdout.contains("state interfaces\n\tjoint1/position\n\tjoint1/velocity"),
            hi.stdout
        )
        let hc = jros(["control", "list_hardware_components"])
        assert_true(
            hc.stdout.contains(
                "\tname: RRBotSystem\n\ttype: system\n\tplugin name: mock_components/GenericSystem\n\tstate: id=3 label=active"
            ),
            hc.stdout
        )
        let types = jros(["control", "list_controller_types"])
        assert_true(
            types.stdout.contains("diff_drive_controller/DiffDriveController"),
            types.stdout
        )
        let sw = jros(
            ["control", "switch_controllers", "--deactivate", "arm_controller", "--strict"]
        )
        assert_eq(sw.stdout.strip(), "Successfully switched controllers", sw.stderr)
        assert_true(
            jros(["control", "list_controllers"]).stdout.contains(
                "JointTrajectoryController  inactive"
            )
        )
        let busy = jros(["control", "unload_controller", "joint_state_broadcaster"])
        assert_eq(busy.exit_code, 1)
        let act = jros(["control", "set_controller_state", "arm_controller", "active"])
        assert_eq(act.stdout.strip(), "Successfully activated arm_controller", act.stderr)
        let bad = jros(["control", "switch_controllers", "--activate", "nope", "--strict"])
        assert_eq(bad.exit_code, 1)
        let hw = jros(["control", "set_hardware_component_state", "RRBotSystem", "inactive"])
        assert_eq(hw.stdout.strip(), "Successfully set RRBotSystem to state inactive", hw.stderr)
        assert_true(
            jros(["control", "list_controllers"]).stdout.contains(
                "JointTrajectoryController  inactive"
            )
        )
        let diag = jros(["diagnostics", "show", "--once", "--values", "-d", "5"])
        assert_true(
            diag.stdout.contains(
                "controller_manager: Hardware Components Activity: 1 hardware components are not active"
            ),
            diag.stdout
        )
        assert_true(diag.stdout.contains("    RRBotSystem: inactive"), diag.stdout)
        let names = jros(["diagnostics", "list", "-d", "2"])
        assert_true(names.stdout.contains("controller_manager: Controllers Activity"), names.stdout)
    } finally {
        app.terminate()
        app.wait()
        __prim__.shm_unlink(f"/jairos.{DOMAIN}.registry")
    }
}
