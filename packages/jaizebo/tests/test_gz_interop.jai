#: Interop with real Gazebo Harmonic tools. Live (loopback, multicast) only with JAIZEBO_GZ_INTEROP=1 and PX4's pixi gz;
#: JAIZEBO_GZ_RECORD=1 also rewrites the golden. The golden checks run always, without sockets.
from std.io import Path, read_file, write_file
from std.json import parse as parse_json, stringify
from std.os import env, home_dir, spawn, temp_dir, Process
from std.test import assert_eq, assert_true
from jaizebo.gz.server import SimServer
from jaizebo.gz.gzbus import GzBus
from jaizebo.gz.gzwire import GzWire, zmtp_handshake, unqualify
from jaizebo.gz.gzmsgs import decode

let _WORLD = "packages/jaizebo/tests/golden/gz/worlds/diff_drive.sdf"
let _GOLDEN = "packages/jaizebo/tests/golden/gz/interop.json"
let _GZ_ENV = home_dir() + "/Developer/forks/PX4-Autopilot/Tools/setup/macos/.pixi/envs/default"

fn _enabled() -> bool {
    return env("JAIZEBO_GZ_INTEROP") == "1" and Path(_GZ_ENV + "/bin/gz").exists()
}

fn _gz(args: list[str], out: str, partition: str) -> Process {
    let e: dict[str, str] = {
        "PATH": _GZ_ENV + "/bin:/usr/bin:/bin",
        "GZ_CONFIG_PATH": _GZ_ENV + "/share/gz",
        "GZ_IP": "127.0.0.1",
        "GZ_PARTITION": partition,
        "HOME": home_dir(),
    }
    let cmd = ["/bin/sh", "-c", "exec \"$0\" \"$@\" > \"$JZ_OUT\" 2>&1", _GZ_ENV + "/bin/gz"] + args
    e["JZ_OUT"] = out
    return spawn(cmd, null, e)
}

fn _drive(p: Process, s: SimServer, w: GzWire, seconds: float) -> void {
    let steps = int(seconds * 1000.0)
    var k = 0
    while k < steps and p.poll() is null {
        s.step_once()
        w.poll()
        let _w = __prim__.time_sleep_until_ns(__prim__.time_monotonic_ns() + 1000000)
        k += 1
    }
    if p.poll() is null { p.kill() }
    let _r = p.wait()
}

fn _lines(path: str) -> list[str] {
    return read_file(path).split("\n").map(|x| x.strip()).filter(|x| x != "")
}

fn test_live_with_real_gz_tools() -> void {
    if not _enabled() { return }
    let part = "jzit" + __prim__.bytes_random(4).hex()
    let dir = Path(temp_dir()).join("jaizebo-gz-interop")
    if not dir.exists() { dir.mkdir(parents: true) }
    let d = dir.to_str()
    let s = SimServer(_WORLD, bus: GzBus(part), paused: false)
    let w = GzWire(s.bus, "127.0.0.1")
    w.capture = true
    _drive(_gz(["topic", "-l"], d + "/topics.txt", part), s, w, 15.0)
    _drive(_gz(["service", "-l"], d + "/services.txt", part), s, w, 15.0)
    _drive(
        _gz(["topic", "-e", "-t", "/world/diff_drive/stats", "-n", "1"], d + "/stats.txt", part),
        s,
        w,
        15.0
    )
    _drive(
        _gz(
            [
                "topic",
                "-t",
                "/model/vehicle_blue/cmd_vel",
                "-m",
                "gz.msgs.Twist",
                "-p",
                "linear: {x: 0.25}",
            ],
            d + "/pub.txt",
            part
        ),
        s,
        w,
        15.0
    )
    _drive(
        _gz(
            [
                "service",
                "-s",
                "/world/diff_drive/control",
                "--reqtype",
                "gz.msgs.WorldControl",
                "--reptype",
                "gz.msgs.Boolean",
                "--timeout",
                "3000",
                "--req",
                "pause: true",
            ],
            d + "/control.txt",
            part
        ),
        s,
        w,
        15.0
    )
    for _k in 0..50 {
        s.step_once()
        w.poll()
    }
    let topics = _lines(d + "/topics.txt")
    let services = _lines(d + "/services.txt")
    let stats = read_file(d + "/stats.txt")
    let control = read_file(d + "/control.txt")
    assert_true(topics.contains("/world/diff_drive/stats"), str(topics))
    assert_true(topics.contains("/model/vehicle_blue/odometry"), str(topics))
    assert_true(topics.contains("/model/vehicle_blue/cmd_vel"), str(topics))
    assert_true(services.contains("/world/diff_drive/control"), str(services))
    assert_true(stats.contains("iterations:"), stats)
    assert_true(control.contains("data: true"), control)
    assert_true(s.paused())
    let dd: any = s.system("diff-drive") ?? (throw RuntimeError("no diff drive"))
    assert_eq(dd.target_lin, 0.25)
    if env("JAIZEBO_GZ_RECORD") == "1" {
        let disc: list[str] = []
        for raw in w.captured {
            let m = decode("gz.msgs.Discovery", raw.slice(2, raw.len()))
            let t: str = m.get("pub").get("topic") + m.get("sub").get("topic")
            if m.get("process_uuid") != w.process_uuid and
                t.contains("@/" + part + "@") and
                disc.len() < 12 {
                disc.push(raw.hex())
            }
        }
        let hs: list[list[str]] = []
        for (role, raw) in w.peer_handshakes() {
            if raw.len() >= 66 { hs.push([role, raw.hex()]) }
        }
        let rec: dict[str, any] = {
            "partition": part,
            "topics": topics,
            "services": services,
            "discovery": disc,
            "handshakes": hs,
        }
        write_file(_GOLDEN, stringify(rec))
    }
    w.close()
}

fn _golden() -> dict[str, any] { return parse_json(read_file(_GOLDEN)) }

fn test_surface_matches_what_gz_listed() -> void {
    let g = _golden()
    let s = SimServer(_WORLD)
    let ours: list[str] = s.bus.topic_list() + s.bus.subs.keys()
    for t in g["topics"] {
        assert_true(ours.contains(t), f"gz listed {t}, jaiZebo no longer offers it")
    }
    let svc = s.bus.service_list()
    for t in g["services"] {
        assert_true(svc.contains(t), f"gz listed service {t}, jaiZebo no longer offers it")
    }
}

fn test_gz_discovery_datagrams_decode() -> void {
    let g = _golden()
    let part: str = g["partition"]
    var kinds: list[int] = []
    for h in g["discovery"] {
        let raw = __prim__.bytes_from_hex(h)
        let n = raw[0] | raw[1] << 8
        assert_eq(n + 2, raw.len())
        let m = decode("gz.msgs.Discovery", raw.slice(2, raw.len()))
        assert_eq(m.get("version"), 10)
        let t: str = if m.has("pub") {
            m.get("pub").get("topic")
        } else {
            m.get("sub").get("topic")
        }
        let u = unqualify(t)
        assert_true(u is not null, t)
        assert_eq((u ?? ("", ""))[0], part)
        if not kinds.contains(m.get("type")) { kinds.push(m.get("type")) }
    }
    assert_true(g["discovery"].len() > 0)
}

fn test_gz_zmtp_handshakes_parse() -> void {
    let g = _golden()
    let roles: list[str] = []
    for pair in g["handshakes"] {
        let role: str = pair[0]
        let hs = zmtp_handshake(__prim__.bytes_from_hex(pair[1]))
        assert_true(hs is not null, role)
        let (minor, props) = hs ?? (0, {})
        assert_true(minor >= 0)
        let peer = props.get("socket-type") ?? ""
        if role == "PUB" { assert_eq(peer, "SUB") }
        if role == "ROUTER" { assert_eq(peer, "ROUTER") }
        roles.push(role)
    }
    assert_true(roles.contains("PUB"))
    assert_true(roles.contains("ROUTER"))
}
