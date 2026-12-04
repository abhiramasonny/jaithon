#: A quadcopter mission flown entirely in Jaithon: JaiPX4 (the PX4 flight stack ported to Jaithon,
#: EKF2 bit-exact with PX4) flies the x500 in jaiZebo (Gazebo's x500 physics and sensors) through
#: arm, takeoff, a waypoint mission and landing, then the flight log is plotted.
#:
#:     jaithon run examples/drone_mission/main.jai -- [--out flight] [--seed 1]
#:
#: For a live link, `packages/jaipx4/bin/jaipx4 serve` speaks MAVLink to QGroundControl on the
#: same ports PX4 SITL uses, so you can plan and fly missions from the QGroundControl app.
import std.os as os
from std.io import read_file
from std.math import sqrt
from jaiplot import Figure, save
from jaipx4.cli import fly

#: PX4's local frame is NED: x north, y east, z down.
fn load_track(path: str) -> list[list[float]] {
    var rows: list[list[float]] = []
    for line in read_file(path).split("\n").slice(1) {
        if line.strip() == "" { continue }
        rows.push(line.split(",").map(|x| x.to_float() ?? 0.0))
    }
    return rows
}

fn column(rows: list[list[float]], k: int) -> list[float] { return rows.map(|r| r[k]) }

fn main() -> int {
    let args = os.argv()
    var out = "flight"
    var seed = 1
    for k in 0..args.len() - 1 {
        if args[k] == "--out" { out = args[k + 1] }
        if args[k] == "--seed" { seed = args[k + 1].to_int() ?? 1 }
    }

    print("flying the mission with JaiPX4 on jaiZebo (no PX4 binary, no Gazebo)")
    if not fly("mission", out, seed) {
        print("the mission did not complete; see the events log")
        return 1
    }
    let rows = load_track(f"{out}/track.csv")
    let t = column(rows, 0)
    let north = column(rows, 1)
    let east = column(rows, 2)
    let up = column(rows, 3).map(|z| -z)
    let speed = rows.map(|r| sqrt(r[4] * r[4] + r[5] * r[5] + r[6] * r[6]))
    let roll = column(rows, 7).map(|a| a * 57.29578)
    let pitch = column(rows, 8).map(|a| a * 57.29578)

    let figure = Figure(width: 1400, height: 900)
    let grid = figure.subplots(rows: 2, cols: 2)
    let track = grid[0][0].set_title("Ground track").set_xlabel("east (m)").set_ylabel("north (m)")
    track.set_aspect(true).line(east, north, label: "path")
    grid[0][1].set_title("Altitude").set_xlabel("time (s)").set_ylabel("m").line(
        t,
        up,
        label: "altitude"
    )
    grid[1][0].set_title("Speed").set_xlabel("time (s)").set_ylabel("m/s").line(
        t,
        speed,
        label: "speed"
    )
    let attitude = grid[1][1].set_title("Attitude").set_xlabel("time (s)").set_ylabel("deg")
    attitude.line(t, roll, label: "roll")
    attitude.line(t, pitch, label: "pitch")
    attitude.legend()
    save(figure, f"{out}/flight.png")

    var top = 0.0
    var fastest = 0.0
    for k in 0..rows.len() {
        top = max(top, up[k])
        fastest = max(fastest, speed[k])
    }
    let home = sqrt(east[east.len() - 1] ** 2 + north[north.len() - 1] ** 2)
    print(f"peak altitude {top:.2f} m, top speed {fastest:.2f} m/s, landed {home:.2f} m from home")
    print(f"ULog for PX4's tools (Flight Review, pyulog): {out}/log/jaipx4.ulg")
    print(f"plots: {out}/flight.png")
    return 0
}
