#: The `jros` command: every `ros2` verb, each in its own module under `jairos.cli`, imported only
#: when its verb runs so `jros topic list` starts fast.
import std.os as os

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
    return f(args[1:])
}

os.exit(main(_args()))
