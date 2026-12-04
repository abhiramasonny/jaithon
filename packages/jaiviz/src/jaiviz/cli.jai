#: The `jaiviz` command: open a config (`.jaiviz.yaml` or `.rviz`) in a window, or render it headless to
#: a video, PNG and contact sheet for a given duration.
import jairos as ros
from std.os import argv, exit
from jaiviz.app import VizApp
from jaiviz.registry import KINDS

let _USAGE: str = """usage: jaiviz [-d CONFIG] [--fixed-frame FRAME] [--display KIND[:TOPIC]]...
              [--size WxH] [--headless] [--duration SECONDS] [--fps N]
              [--video OUT.mp4] [--png OUT.png] [--sheet SHEET.png] [--save-config OUT.jaiviz.yaml]

Opens a window with the 3D view, displays panel, tool bar and time panel. With --headless it
renders offscreen for --duration seconds instead (default 5) and writes the requested files.
CONFIG is a .jaiviz.yaml file or an RViz2 .rviz file. Display kinds:
"""

fn _value(args: list[str], i: int, flag: str) -> str {
    if i + 1 >= args.len() {
        print(f"jaiviz: {flag} needs a value")
        exit(2)
    }
    return args[i + 1]
}

fn _args() -> list[str] {
    let all = argv()
    for (k, a) in all.enumerate() {
        if a.ends_with("jaiviz/cli.jai") {
            let rest = all[k + 1:]
            return if rest.len() > 0 and rest[0] == "--" { rest[1:] } else { rest }
        }
    }
    return all
}

fn main() -> void {
    let args = _args()
    var config = ""
    var fixed = ""
    var headless = false
    var duration = 5.0
    var fps = 30.0
    var width = 1280
    var height = 720
    var video = ""
    var png = ""
    var sheet = ""
    var save = ""
    var extra: list[str] = []
    var i = 0
    while i < args.len() {
        let a = args[i]
        if a == "-h" or a == "--help" {
            print(_USAGE + "  " + ", ".join(KINDS))
            return
        } elif a == "-d" or a == "--config" {
            config = _value(args, i, a)
            i += 1
        } elif a == "--fixed-frame" or a == "-f" {
            fixed = _value(args, i, a)
            i += 1
        } elif a == "--display" {
            extra.push(_value(args, i, a))
            i += 1
        } elif a == "--size" {
            let parts = _value(args, i, a).lower().split("x")
            width = int(parts[0])
            height = int(parts[1])
            i += 1
        } elif a == "--headless" {
            headless = true
        } elif a == "--duration" {
            duration = float(_value(args, i, a))
            i += 1
        } elif a == "--fps" {
            fps = float(_value(args, i, a))
            i += 1
        } elif a == "--video" {
            video = _value(args, i, a)
            i += 1
        } elif a == "--png" {
            png = _value(args, i, a)
            i += 1
        } elif a == "--sheet" {
            sheet = _value(args, i, a)
            i += 1
        } elif a == "--save-config" {
            save = _value(args, i, a)
            i += 1
        } elif a == "--ros-args" {
            break
        } else {
            print(f"jaiviz: unknown argument {a}\n{_USAGE}")
            exit(2)
        }
        i += 1
    }
    ros.init()
    let app = VizApp(width, height)
    if config.len() > 0 {
        let skipped = app.load(config)
        for s in skipped { print(f"jaiviz: skipped display {s} (not supported)") }
    } else {
        app.add_display("Grid")
        app.add_display("TF")
    }
    if fixed.len() > 0 { app.set_fixed_frame(fixed) }
    for e in extra {
        let colon = e.find(":")
        if colon >= 0 {
            app.add_display(e.slice(0, colon), props: {"topic": e.slice(colon + 1, e.len())})
        } else {
            app.add_display(e)
        }
    }
    if save.len() > 0 { app.save(save) }
    if headless {
        let n = app.record(duration, fps, video, png, null, sheet)
        print(
            f"jaiviz: rendered {n} frames, last frame {app.stats.frame_ms:.2f} ms (gpu {app.stats.gpu_ms:.2f} ms)"
        )
        for d in app.displays {
            for line in d.status_lines() { print(f"  {d.name}: {line}") }
        }
    } else {
        app.run_window("jaiviz")
    }
    app.close()
    ros.shutdown()
}
