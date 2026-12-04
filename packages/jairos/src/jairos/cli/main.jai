#: The `jros` command: every `ros2` verb, each in its own module under `jairos.cli`, imported only
#: when its verb runs so `jros topic list` starts fast.
import std.os as os
from std.io import stderr

let VERBS: dict[str, (str, str, str)] = {
    "launch": (
        "jairos.cli.launch_cmd",
        "main_launch",
        "Run a launch file or a jaiROS app"
    ),
    "pkg": (
        "jairos.cli.launch_cmd",
        "main_pkg",
        "Various package related sub-commands"
    ),
    "run": (
        "jairos.cli.launch_cmd",
        "main_run",
        "Run a package specific executable"
    ),
    "action": (
        "jairos.cli.action_cmd",
        "main_action",
        "Various action related sub-commands"
    ),
    "bag": (
        "jairos.cli.bag_cmd",
        "main_bag",
        "Various rosbag related sub-commands"
    ),
    "component": (
        "jairos.cli.component_cmd",
        "main_component",
        "Various component related sub-commands"
    ),
    "control": (
        "jairos.cli.control_cmd",
        "main_control",
        "Various control related sub-commands"
    ),
    "diagnostics": (
        "jairos.cli.diagnostics_cmd",
        "main_diagnostics",
        "Show the robot's diagnostics"
    ),
    "daemon": (
        "jairos.cli.misc_cmd",
        "main_daemon",
        "Various daemon related sub-commands"
    ),
    "doctor": (
        "jairos.cli.doctor",
        "main_doctor",
        "Check jaiROS setup and other potential issues"
    ),
    "interface": (
        "jairos.cli.interface_cmd",
        "main_interface",
        "Show information about jaiROS interfaces"
    ),
    "lifecycle": (
        "jairos.cli.lifecycle_cmd",
        "main_lifecycle",
        "Various lifecycle related sub-commands"
    ),
    "multicast": (
        "jairos.cli.misc_cmd",
        "main_multicast",
        "Various multicast related sub-commands"
    ),
    "node": (
        "jairos.cli.node_cmd",
        "main_node",
        "Various node related sub-commands"
    ),
    "param": (
        "jairos.cli.param_cmd",
        "main_param",
        "Various param related sub-commands"
    ),
    "rqt": (
        "jairos.cli.rqt_cmd",
        "main_rqt",
        "rqt tools rendered headless to PNG"
    ),
    "security": (
        "jairos.cli.misc_cmd",
        "main_security",
        "Various security related sub-commands"
    ),
    "service": (
        "jairos.cli.service_cmd",
        "main_service",
        "Various service related sub-commands"
    ),
    "topic": (
        "jairos.cli.topic",
        "main_topic",
        "Various topic related sub-commands"
    ),
    "wtf": (
        "jairos.cli.doctor",
        "main_doctor",
        "Use `wtf` as alias to `doctor`"
    ),
}

fn _args() -> list[str] {
    let all = os.argv()
    for (k, a) in all.enumerate() {
        if a.ends_with("cli/main.jai") { return all[k + 1:] }
    }
    return all
}

fn _usage() -> str {
    var lines: list[str] = [
        "usage: jros [-h] Call `jros <command> -h` for more detailed usage. ...",
        "",
        "jros is an extensible command-line tool for jaiROS.",
        "",
        "Commands:",
    ]
    for verb in sorted(VERBS.keys()) {
        let pad = " " * (11 - verb.len())
        lines.push(f"  {verb}{pad}{VERBS[verb][2]}")
    }
    lines.push("")
    lines.push("  Call `jros <command> -h` for more detailed usage.")
    return "\n".join(lines)
}

#: Run `jros` with `args` (the words after `jros`); returns the exit code.
pub fn main(args: list[str]) -> int {
    if args.len() == 0 or args[0] == "-h" or args[0] == "--help" {
        print(_usage())
        return if args.len() == 0 { 2 } else { 0 }
    }
    let entry = VERBS.get(args[0])
    if entry == null {
        print(_usage())
        print(
            f"jros: error: argument Call `jros <command> -h` for more detailed usage.: invalid choice: '{args[0]}'"
        )
        return 2
    }
    let m = __prim__.import_module(entry[0])
    let f = __prim__.obj_get_field(m, entry[1])
    try {
        return f(args[1:])
    } catch e: Error {
        if (os.env("JROS_TRACEBACK") ?? "") != "" { throw e }
        if e is RuntimeError and e.message == "interrupted" { return 2 }
        stderr.write(f"jros {args[0]}: {type_of(e)}: {e.message}\n")
        return 1
    }
}

os.exit(main(_args()))
