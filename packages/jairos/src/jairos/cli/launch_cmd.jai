#: `jros launch`, `jros run` and `jros pkg`: launch files and apps, package executables and the
#: package index.
import std.os as os
from std.io import read_file, write_file, stderr
from std.io.path import Path
from jairos.launch.model import LaunchError, Description, Action
from jairos.launch.packages import package_index, Package, Executable, jairos_root
from jairos.launch.files import load_launch_file
from jairos.launch.plan import make_plan, PlanOptions, Plan, split_words
from jairos.launch.runner import Launcher, RunOptions
from std.re import Regex

fn _err(text: str) -> void {
    stderr.write(text + "\n")
    stderr.flush()
}

fn _usage_error(prog: str, usage: str, message: str) -> int {
    _err(usage)
    _err(f"{prog}: error: {message}")
    return 2
}

fn _pump(cmd: list[str], environment: dict[str, str]? = null) -> int {
    let p = os.spawn(["/bin/sh", "-c", "exec \"$@\" 2>&1", "sh"] + cmd, environment: environment)
    for line in p.lines() { print(line) }
    return p.wait()
}

fn _main_script() -> str { return f"{jairos_root()}/src/jairos/cli/main.jai" }

let RUN_USAGE = "usage: jros run [-h] [--prefix PREFIX] package_name executable_name ..."

#: `jros run <package> <executable> [args ...] [--prefix PREFIX]`: run a package executable
#: (components run in this process, scripts and programs as child processes).
pub fn main_run(args: list[str]) -> int {
    var prefix = ""
    var rest: list[str] = []
    var i = 0
    while i < args.len() {
        let a = args[i]
        if rest.len() < 2 and (a == "-h" or a == "--help") {
            print(RUN_USAGE)
            print(
                "\nRun a package specific executable\n\npositional arguments:\n  package_name     Name of the ROS package\n  executable_name  Name of the executable\n  argv             Pass arbitrary arguments to the executable\n\noptions:\n  -h, --help       show this help message and exit\n  --prefix PREFIX  Prefix command, which should go before the executable. Command must be wrapped in quotes if it contains spaces (e.g. --prefix 'gdb -ex run --args')."
            )
            return 0
        }
        if rest.len() < 2 and a == "--prefix" and i + 1 < args.len() {
            prefix = args[i + 1]
            i += 2
            continue
        }
        if rest.len() < 2 and a.starts_with("--prefix=") {
            prefix = a[9:]
            i += 1
            continue
        }
        rest.push(a)
        i += 1
    }
    if rest.len() < 2 {
        return _usage_error(
            "jros run",
            RUN_USAGE,
            "the following arguments are required: package_name, executable_name, argv"
        )
    }
    let index = package_index()
    if index.find(rest[0]) == null {
        _err("Package not found")
        return 1
    }
    let pkg = index.get(rest[0])
    let exe = pkg.executables.get(rest[1])
    if exe == null {
        _err("No executable found")
        return 1
    }
    let extra = rest[2:]
    if prefix != "" {
        let inner = if exe.kind == "program" {
            [exe.target]
        } elif exe.kind == "script" {
            [os.exe_path(), "run", exe.target, "--"]
        } else {
            [os.exe_path(), "run", _main_script(), "--", "run", rest[0], rest[1]]
        }
        return _pump(split_words(prefix) + inner + extra)
    }
    if exe.kind == "program" { return _pump([exe.target] + extra) }
    if exe.kind == "script" { return _pump([os.exe_path(), "run", exe.target, "--"] + extra) }
    return run_component(exe, extra)
}

#: Whether `package` is an rclpy package (`<build_type>ament_python</build_type>`): rclpy prints
#: nothing on SIGINT where rclcpp logs its signal handler.
fn _is_python_package(package: str) -> bool {
    let pkg = package_index().find(package)
    if pkg == null or pkg.manifest == "" { return false }
    return read_file(pkg.manifest).contains("<build_type>ament_python</build_type>")
}

#: Run a component executable (or a container) standalone in this process until its context
#: shuts down; `argv` may hold `--ros-args`.
pub fn run_component(exe: Executable, argv: list[str]) -> int {
    let ros = __prim__.import_module("jairos")
    let ctx = ros.Context(args: argv)
    ros.init(context: ctx)
    if exe.kind == "container" {
        let container = ros.ComponentContainer(
            "ComponentManager",
            context: ctx,
            isolated: exe.target == "isolated"
        )
        try {
            container.spin()
        } catch e: RuntimeError {
            if e.message != "interrupted" { throw e }
            ros.get_logger("rclcpp").info("signal_handler(SIGINT/SIGTERM)")
        }
        container.destroy()
        if ctx.ok() { ctx.shutdown("jros run finished") }
        return 0
    }
    var node: any = null
    try {
        let factory = ros.find_component(exe.target, exe.plugin)
        node = ros.with_node_options(ros.NodeOptions([], {}, ctx), factory)
    } catch e: Error {
        _err(f"jros run: cannot start {exe.package} {exe.name}: {e.message}")
        return 1
    }
    let ex = ros.SingleThreadedExecutor(ctx)
    ex.add_node(node)
    try {
        if not node.spin_driver(ex) { ex.spin() }
    } catch e: RuntimeError {
        if e.message != "interrupted" { throw e }
        if not _is_python_package(exe.package) {
            ros.get_logger("rclcpp").info("signal_handler(SIGINT/SIGTERM)")
        }
    }
    if not node.is_destroyed() { node.destroy_node() }
    if ctx.ok() { ctx.shutdown("jros run finished") }
    return 0
}

let LAUNCH_USAGE = "usage: jros launch [-h] [-n] [-d] [-p | -s] [-a] [--launch-prefix LAUNCH_PREFIX] [--launch-prefix-filter LAUNCH_PREFIX_FILTER] [--timeout SECONDS] [--check] package_name [launch_file_name] [launch_arguments ...]"

#: Find launch file `name` in package `pkg`'s share directory (searched recursively, as ros2
#: launch does).
pub fn find_launch_file(pkg: Package, name: str) -> str? {
    var found: list[str] = []
    for p in Path(pkg.share).walk() {
        if p.name() == name and p.is_file() { found.push(p.text) }
    }
    if found.len() == 0 { return null }
    if found.len() > 1 {
        throw LaunchError(
            [
                f"file '{name}' was found more than once in the share directory of package '{pkg.name}': {found}",
            ]
        )
    }
    return found[0]
}

#: The `--show-args` text for the arguments `desc` declares.
pub fn show_args(desc: Description) -> str {
    let head = "Arguments (pass arguments as '<name>:=<value>'):\n\n"
    let args = desc.arguments()
    if args.len() == 0 { return head + "  No arguments." }
    var entries: list[str] = []
    for a in args {
        let d: str = a.get("description") ?? ""
        var text = if d == "" { "no description given" } else { d }
        let choices = a.get("choices")
        if choices != null {
            text = text +
                ". Valid choices are: [" +
                ", ".join(choices.map(|c| "'" + c.source() + "'")) +
                "]"
        }
        var lines: list[str] = [f"    '{a.get("name")}':", f"        {text}"]
        let dflt = a.get("default")
        if dflt != null { lines.push(f"        (default: '{dflt.source()}')") }
        entries.push("\n".join(lines))
    }
    return head + "\n\n".join(entries)
}

fn _describe(p: Plan) -> str {
    var lines: list[str] = [f"<launch plan: {p.units.len()} units>"]
    for u in p.units {
        let what = if u.kind == "process" {
            " ".join(u.cmd)
        } elif u.plugin != "" {
            f"component {u.plugin} ({u.module_name})"
        } else {
            f"class {u.cls_name} ({u.module_name})"
        }
        lines.push(f"  {u.name}: {u.kind} {u.node} {what}")
        if u.after.len() > 0 { lines.push(f"    after: {', '.join(u.after)}") }
    }
    for s in p.steps { _describe_step(s, "  ", lines) }
    return "\n".join(lines)
}

fn _describe_step(s: any, pad: str, lines: list[str]) -> void {
    if s.kind == "start" { return }
    var what = s.kind
    if s.kind == "timer" { what = f"timer {s.period} s" }
    if s.kind == "handler" {
        what = f"on {s.event} of {if s.target == "" { "any" } else { s.target }}"
    }
    if s.kind == "log" { what = f"log '{s.text}'" }
    if s.kind == "load" { what = f"load {s.composables.len()} components into {s.target}" }
    if s.kind == "change_state" { what = f"change_state {s.target} {s.text}" }
    lines.push(pad + what)
    for inner in s.steps { _describe_step(inner, pad + "  ", lines) }
}

#: `jros launch [options] <package> <file> [name:=value ...]` or `jros launch <path> [...]`.
pub fn main_launch(args: list[str]) -> int {
    var show = false
    var print_desc = false
    var check = false
    var show_all = false
    var timeout = 0.0
    var prefix = ""
    var prefix_filter = ""
    var positional: list[str] = []
    var launch_args: dict[str, str] = {}
    var i = 0
    while i < args.len() {
        let a = args[i]
        if a == "-h" or a == "--help" {
            print(LAUNCH_USAGE)
            print(
                "\nRun a launch file\n\npositional arguments:\n  package_name          Name of the ROS package which contains the launch file\n  launch_file_name      Name of the launch file\n  launch_arguments      Arguments to the launch file; '<name>:=<value>' (for duplicates, last one wins)\n\noptions:\n  -h, --help            show this help message and exit\n  -n, --noninteractive  Run the launch system non-interactively, with no terminal associated\n  -d, --debug           Put the launch system in debug mode, provides more verbose output.\n  -p, --print, --print-description\n                        Print the launch description to the console without launching it.\n  -s, --show-args, --show-arguments\n                        Show arguments that may be given to the launch file.\n  -a, --show-all-subprocesses-output\n                        Show all launched subprocesses' output by overriding their output configuration\n  --launch-prefix LAUNCH_PREFIX\n                        Prefix command, which should go before all executables.\n  --launch-prefix-filter LAUNCH_PREFIX_FILTER\n                        Regex pattern for filtering which executables the --launch-prefix is applied to\n  --timeout SECONDS     (jaiROS) shut down after SECONDS\n  --check               (jaiROS) validate the launch file and print the plan without starting it"
            )
            return 0
        }
        if a == "-s" or a == "--show-args" or a == "--show-arguments" {
            show = true
        } elif a == "-p" or a == "--print" or a == "--print-description" {
            print_desc = true
        } elif a == "--check" {
            check = true
        } elif a == "-a" or a == "--show-all-subprocesses-output" {
            show_all = true
        } elif a == "-n" or a == "--noninteractive" or a == "-d" or a == "--debug" {
        } elif (a == "--launch-prefix" or a == "--launch-prefix-filter" or a == "--timeout") and
            i + 1 < args.len() {
            if a == "--launch-prefix" {
                prefix = args[i + 1]
            } elif a == "--launch-prefix-filter" {
                prefix_filter = args[i + 1]
            } else {
                timeout = args[i + 1].to_float() ?? 0.0
            }
            i += 1
        } elif a.contains(":=") {
            let at = a.find(":=")
            launch_args[a[:at]] = a[at + 2:]
        } elif a.starts_with("-") and positional.len() == 0 {
            return _usage_error("jros launch", LAUNCH_USAGE, f"unrecognized arguments: {a}")
        } else {
            positional.push(a)
        }
        i += 1
    }
    if positional.len() == 0 {
        return _usage_error(
            "jros launch",
            LAUNCH_USAGE,
            "the following arguments are required: package_name"
        )
    }
    var path = ""
    try {
        if positional.len() == 1 or Path(positional[0]).is_file() {
            path = positional[0]
            if positional.len() > 1 {
                return _usage_error(
                    "jros launch",
                    LAUNCH_USAGE,
                    f"unrecognized arguments: {' '.join(positional[1:])}"
                )
            }
            if not Path(path).is_file() {
                _err(
                    f"jros launch: error: file '{path}' does not exist; give a path or `jros launch <package> <file>`"
                )
                return 1
            }
        } else {
            let index = package_index()
            let pkg = index.find(positional[0])
            if pkg == null {
                _err(
                    f"Package '{positional[0]}' not found: \"package '{positional[0]}' not found, searching: {index.names()}\""
                )
                return 1
            }
            let found = find_launch_file(pkg, positional[1])
            if found == null {
                _err(
                    f"file '{positional[1]}' was not found in the share directory of package '{positional[0]}' which is at '{pkg.share}'"
                )
                return 1
            }
            path = found
            if positional.len() > 2 {
                return _usage_error(
                    "jros launch",
                    LAUNCH_USAGE,
                    f"unrecognized arguments: {' '.join(positional[2:])}"
                )
            }
        }
        path = Path(path).normalize().text
        if not path.starts_with("/") { path = Path(os.cwd()).join(path).normalize().text }
        if path.ends_with(".jai") { return run_app_file(path, args) }
        let desc = load_launch_file(path)
        if show {
            print(show_args(desc))
            return 0
        }
        let plan = make_plan(desc, launch_args, PlanOptions(loader: load_launch_file))
        if prefix != "" { _apply_prefix(plan, prefix, prefix_filter) }
        if print_desc or check {
            print(_describe(plan))
            return 0
        }
        return Launcher(plan, RunOptions(timeout: timeout, show_all: show_all)).run()
    } catch e: LaunchError {
        _err(f"[ERROR] [launch]: {e.message}")
        return 1
    }
}

fn _apply_prefix(plan: Plan, prefix: str, filter: str) -> void {
    let pattern = if filter == "" { null } else { Regex.compile(filter) }
    for u in plan.units {
        if u.kind != "process" { continue }
        if pattern != null and not pattern.is_match(" ".join(u.cmd)) { continue }
        u.cmd = split_words(prefix) + u.cmd
    }
}

#: Run the jaiROS app script at `path` (a `.jai` file using `ros.App`) with its directory on
#: `JAITHON_PATH`, so its node classes can be imported into isolates; `args` are passed on.
pub fn run_app_file(path: str, args: list[str]) -> int {
    var env = os.environ()
    let dir = Path(path).parent().text
    let old = env.get("JAITHON_PATH") ?? ""
    env["JAITHON_PATH"] = if old == "" { dir } else { dir + ":" + old }
    var passed: list[str] = []
    for a in args {
        if a != path and not Path(a).is_file() { passed.push(a) }
    }
    return _pump([os.exe_path(), "run", path, "--"] + passed, env)
}

let PKG_USAGE = "usage: jros pkg [-h] Call `jros pkg <command> -h` for more detailed usage. ..."

#: `jros pkg <create|executables|list|prefix|xml>`.
pub fn main_pkg(args: list[str]) -> int {
    if args.len() == 0 or args[0] == "-h" or args[0] == "--help" {
        print(PKG_USAGE)
        print(
            "\nVarious package related sub-commands\n\noptions:\n  -h, --help            show this help message and exit\n\nCommands:\n  create       Create a new jaiROS package\n  executables  Output a list of package specific executables\n  list         Output a list of available packages\n  prefix       Output the prefix path of a package\n  xml          Output the XML of the package manifest or a specific tag\n\n  Call `jros pkg <command> -h` for more detailed usage."
        )
        return if args.len() == 0 { 2 } else { 0 }
    }
    let verb = args[0]
    let rest = args[1:]
    let index = package_index()
    if verb == "list" {
        for n in index.names() { print(n) }
        return 0
    }
    if verb == "prefix" {
        let share = rest.contains("--share")
        let names = rest.filter(|x| not x.starts_with("-"))
        if names.len() != 1 {
            return _usage_error(
                "jros pkg prefix",
                "usage: jros pkg prefix [-h] [--share] package_name",
                "the following arguments are required: package_name"
            )
        }
        let p = index.find(names[0])
        if p == null {
            _err("Package not found")
            return 1
        }
        print(if share { p.share } else { p.prefix })
        return 0
    }
    if verb == "executables" {
        let full = rest.contains("--full-path")
        let names = rest.filter(|x| not x.starts_with("-"))
        var pkgs: list[str] = names
        if names.len() == 0 { pkgs = index.names() }
        var lines: list[str] = []
        for n in pkgs {
            let p = index.find(n)
            if p == null {
                _err("Package not found")
                return 1
            }
            for e in sorted(p.executables.keys()) {
                lines.push(if full { p.executables[e].full_path(p) } else { f"{n} {e}" })
            }
        }
        for l in sorted(lines) { print(l) }
        return 0
    }
    if verb == "xml" {
        var tag = ""
        var names: list[str] = []
        var i = 0
        while i < rest.len() {
            if (rest[i] == "-t" or rest[i] == "--tag") and i + 1 < rest.len() {
                tag = rest[i + 1]
                i += 2
                continue
            }
            names.push(rest[i])
            i += 1
        }
        if names.len() != 1 {
            return _usage_error(
                "jros pkg xml",
                "usage: jros pkg xml [-h] [-t TAG] package_name",
                "the following arguments are required: package_name"
            )
        }
        let p = index.find(names[0])
        if p == null {
            _err("Package not found")
            return 1
        }
        if p.manifest == "" {
            _err(f"Package '{p.name}' has no package.xml")
            return 1
        }
        let text = read_file(p.manifest)
        if tag == "" {
            print(text.rstrip("\n"))
            return 0
        }
        let root = __prim__.import_module("std.xml").parse(text)
        var found = false
        for e in root.iter(tag) {
            print(e.text_content().strip())
            found = true
        }
        return if found { 0 } else { 1 }
    }
    if verb == "create" { return pkg_create(rest) }
    return _usage_error(
        "jros pkg",
        PKG_USAGE,
        f"argument Call `jros pkg <command> -h` for more detailed usage.: invalid choice: '{verb}' (choose from 'create', 'executables', 'list', 'prefix', 'xml')"
    )
}

#: `jros pkg create <name> [--destination-directory D] [--node-name N] [--description T]
#: [--license L] [--maintainer-email E] [--maintainer-name M] [--dependencies ...]
#: [--build-type T] [--library-name L]`: a jaiROS package with a `package.xml` and, with
#: `--node-name`, a node script registered as an executable.
pub fn pkg_create(args: list[str]) -> int {
    var opts: dict[str, str] = {
        "destination-directory": os.cwd(),
        "description": "TODO: Package description",
        "license": "TODO: License declaration",
        "maintainer-email": f"{os.username()}@todo.todo",
        "maintainer-name": os.username(),
        "build-type": "ament_python",
    }
    var deps: list[str] = []
    var name = ""
    var i = 0
    while i < args.len() {
        let a = args[i]
        if a == "--dependencies" {
            i += 1
            while i < args.len() and not args[i].starts_with("--") {
                deps.push(args[i])
                i += 1
            }
            continue
        }
        if a.starts_with("--") and i + 1 < args.len() {
            opts[a[2:]] = args[i + 1]
            i += 2
            continue
        }
        name = a
        i += 1
    }
    if name == "" {
        return _usage_error(
            "jros pkg create",
            "usage: jros pkg create [-h] [--package-format {2,3}] [--description DESCRIPTION] [--license LICENSE] [--destination-directory DESTINATION_DIRECTORY] [--build-type {cmake,ament_cmake,ament_python}] [--dependencies DEPENDENCIES [DEPENDENCIES ...]] [--maintainer-email MAINTAINER_EMAIL] [--maintainer-name MAINTAINER_NAME] [--node-name NODE_NAME] [--library-name LIBRARY_NAME] package_name",
            "the following arguments are required: package_name"
        )
    }
    let dir = Path(opts["destination-directory"]).join(name)
    if dir.exists() {
        _err(
            f"\nAborted!\nThe directory already exists: {dir.text}\nEither remove the directory or choose a different destination directory or package name"
        )
        return 1
    }
    dir.mkdir(parents: true)
    var exports = ""
    let node = opts.get("node-name") ?? ""
    if node != "" {
        exports = f"      <executable name=\"{node}\" script=\"{node}.jai\"/>\n"
        write_file(
            dir.join(f"{node}.jai").text,
            f"#: The {node} node of package {name}.\nimport jairos as ros\nfrom jairos import Node\n\nclass {_camel(node)} extends Node {{\n    pub fn init(self) {{\n        super.init(\"{node}\")\n        self.get_logger().info(\"Hello world from the {node} node of {name}.\")\n    }}\n}}\n\nros.init()\nros.run({_camel(node)}())\n"
        )
    }
    var depends = ""
    for d in deps { depends = depends + f"  <depend>{d}</depend>\n" }
    let xml = f"<?xml version=\"1.0\"?>\n<package format=\"3\">\n  <name>{name}</name>\n  <version>0.0.0</version>\n  <description>{opts["description"]}</description>\n  <maintainer email=\"{opts["maintainer-email"]}\">{opts["maintainer-name"]}</maintainer>\n  <license>{opts["license"]}</license>\n{depends}  <export>\n    <build_type>jairos</build_type>\n    <jairos>\n{exports}    </jairos>\n  </export>\n</package>\n"
    write_file(dir.join("package.xml").text, xml)
    print("going to create a new package")
    print(f"package name: {name}")
    print(f"destination directory: {opts["destination-directory"]}")
    print(f"package format: 3")
    print(f"version: 0.0.0")
    print(f"description: {opts["description"]}")
    print(f"maintainer: ['{opts["maintainer-name"]} <{opts["maintainer-email"]}>']")
    print(f"licenses: ['{opts["license"]}']")
    print(f"build type: jairos")
    print(f"dependencies: {deps}")
    if node != "" { print(f"node_name: {node}") }
    print(f"creating folder {dir.text}")
    print(f"creating {dir.join("package.xml").text}")
    if node != "" { print(f"creating {dir.join(node + ".jai").text}") }
    return 0
}

fn _camel(name: str) -> str {
    var out = ""
    for part in name.split("_") {
        if part != "" { out = out + part[0].upper() + part[1:] }
    }
    return out
}
