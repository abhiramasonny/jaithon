#: Fly the Phase 2 scenario (takeoff to 5 m, 20 s hover, 10 m square, land) with JaiPX4's flight core
#: against jaiZebo in lockstep, either in-process on the host or on the STM32H743 firmware in Renode.
#:   jaithon run fly.jai host <out.csv>
#:   jaithon run fly.jai hil <out.csv> <firmware.elf> <work dir>
from std.io import write_file, read_file
from std.os import argv, exit, spawn, env, Process
from std.net import TcpListener, TcpStream
from std.time import monotonic_ns
from std.time.precise import sleep_until_ns

fn sleep(seconds: float) -> void { let _r = sleep_until_ns(monotonic_ns() + int(seconds * 1.0e9)) }
from std.math import sqrt
from jaizebo.sim import Sim
import jaizebo.mavlink as mav
import jaizebo.sensors as sensors
from jaizebo.mavlink import Parser
from jaipx4.fc import FlightCore
import jaipx4.flight as flight

const MAX_SECONDS: float = 240.0
const PORT: int = 4660

class Run {
    pub var sim: Sim
    pub var rows: list[str]
    pub var parser: Parser
    pub var armed_seen: bool
    pub var disarmed_at: int
    pub var max_up: float
    pub var corners: list[float]
    pub var steps: int
    pub var wall_ns: int
    pub var hover: list[float]

    pub fn init(self) {
        self.sim = Sim(1)
        self.rows = [
            "t_us,x_n,y_e,z_d,vn,ve,vd,m0,m1,m2,m3,armed,phase,est_n,est_e,est_d,est_vn,est_ve,est_vd,qw,qx,qy,qz",
        ]
        self.parser = Parser()
        self.armed_seen = false
        self.disarmed_at = 0
        self.max_up = 0.0
        self.corners = [1.0e9, 1.0e9, 1.0e9, 1.0e9]
        self.steps = 0
        self.wall_ns = 0
        self.hover = [0.0, 1.0e9, -1.0e9, 0.0, 0.0, 0.0]
    }

    pub fn frames(self) -> bytes {
        var data = bytes([])
        for fr in self.sim.messages() { data = data.concat(fr) }
        return data
    }

    #: Apply the actuator message for time `t` among `msgs`; true when it was there.
    pub fn apply(self, msgs: list[mav.Message], t: int) -> bool {
        for m in msgs {
            if m.msgid != mav.HIL_ACTUATOR_CONTROLS { continue }
            let mt: int = m.get("time_usec")
            if mt != t { continue }
            let controls: list[float] = m.get("controls")
            let mode: int = m.get("mode")
            let armed = mode & 128 != 0
            let phase: int = m.get("flags")
            self.sim.set_controls(controls, armed)
            self.record(t, controls, armed, phase)
            return true
        }
        return false
    }

    #: Log the truth state after the controls for `t`; hover slots: samples, min and max height,
    #: start north and east, largest horizontal drift.
    pub fn record(self, t: int, c: list[float], armed: bool, phase: int) -> void {
        let p = sensors.sensor_position(self.sim.state)
        let v = sensors.sensor_velocity(self.sim.state)
        let n = p[1]
        let e = p[0]
        let dn = -p[2]
        self.rows.push(
            f"{t},{n},{e},{dn},{v[1]},{v[0]},{-v[2]},{c[0]},{c[1]},{c[2]},{c[3]},{if armed { 1 } else { 0 }},{phase},{c[4]},{c[5]},{c[6]},{c[7]},{c[8]},{c[9]},{c[10]},{c[11]},{c[12]},{c[13]}"
        )
        if armed { self.armed_seen = true }
        if self.armed_seen and not armed and self.disarmed_at == 0 { self.disarmed_at = t }
        if p[2] > self.max_up { self.max_up = p[2] }
        if phase == flight.HOVER {
            let h = self.hover
            if h[0] == 0.0 {
                h[3] = n
                h[4] = e
            }
            h[0] += 1.0
            h[1] = min(h[1], p[2])
            h[2] = max(h[2], p[2])
            let dn2 = n - h[3]
            let de2 = e - h[4]
            h[5] = max(h[5], sqrt(dn2 * dn2 + de2 * de2))
        }
        if armed and p[2] > 3.0 {
            let side = flight.SIDE
            let targets = [[side, 0.0], [side, side], [0.0, side], [0.0, 0.0]]
            for k in 0..4 {
                let dx = n - targets[k][0]
                let dy = e - targets[k][1]
                let r = sqrt(dx * dx + dy * dy)
                if r < self.corners[k] { self.corners[k] = r }
            }
        }
    }

    pub fn finished(self) -> bool {
        let limit = env("FLY_MAX_STEPS")
        if limit is not null and self.steps >= int(limit ?? "0") { return true }
        return self.disarmed_at > 0 and self.sim.time_us > self.disarmed_at + 2000000 or
            self.sim.time_us > int(MAX_SECONDS * 1.0e6)
    }

    pub fn summary(self) -> str {
        let p = sensors.sensor_position(self.sim.state)
        let ok = self.armed_seen and
            self.disarmed_at > 0 and
            self.max_up > 4.5 and
            self.max_up < 5.8 and
            self.corners[0] < 1.5 and
            self.corners[1] < 1.5 and
            self.corners[2] < 1.5 and
            self.corners[3] < 1.5 and
            self.hover[0] * 0.004 > 19.0 and
            self.hover[1] > 4.7 and
            self.hover[2] < 5.7 and
            self.hover[5] < 0.5 and
            p[2] < 0.3
        let verdict = if ok {
            "flew"
        } elif env("FLY_MAX_STEPS") is not null {
            "stopped early (FLY_MAX_STEPS)"
        } else {
            "FAILED"
        }
        return f"result {verdict} steps {self.steps} sim {self.sim.time_us / 1.0e6:.3f} s wall {self.wall_ns / 1.0e9:.1f} s max alt {self.max_up:.3f} m hover {self.hover[0] * 0.004:.1f} s height {self.hover[1]:.3f} to {self.hover[2]:.3f} m drift {self.hover[5]:.3f} m corners {self.corners[0]:.3f} {self.corners[1]:.3f} {self.corners[2]:.3f} {self.corners[3]:.3f} m disarmed at {self.disarmed_at / 1.0e6:.3f} s final {p[1]:.3f} {p[0]:.3f} {p[2]:.3f}"
    }
}

fn _fb(core: FlightCore, name: str, k: int) -> float {
    let v: list[float] = core.bufs[name]
    return v[k]
}

fn fly_host(run: Run) -> void {
    let core = FlightCore()
    let t0 = monotonic_ns()
    while not run.finished() {
        let t = run.sim.time_us
        let reply = core.feed(run.frames())
        if not run.apply(run.parser.feed(reply), t) {
            throw ValueError(f"no actuator reply at {t}")
        }
        if env("FLY_DEBUG") is not null and t % 1000000 == 0 {
            print(
                f"t {t / 1.0e6:.0f} phase {core.istate(flight.FI_PHASE)} est {core.state(flight.FS_POS):.2f} {core.state(flight.FS_POS + 1):.2f} {core.state(flight.FS_POS + 2):.2f} vz {core.state(flight.FS_VEL + 2):.2f} sp {core.state(flight.FS_POS_SP):.2f} {core.state(flight.FS_POS_SP + 1):.2f} {core.state(flight.FS_POS_SP + 2):.2f} home {core.state(flight.FS_HOME + 2):.2f} gnss {core.istate(flight.FI_GNSS)} upd {core.istate(flight.FI_UPDATES)} alt {_fb(core, "f", 2494):.2f} st789 {_fb(core, "f", 7):.2f} {_fb(core, "f", 8):.2f} {_fb(core, "f", 9):.2f} op {_fb(core, "f", 1497):.2f} {_fb(core, "f", 1498):.2f} {_fb(core, "f", 1499):.2f}"
            )
        }
        run.sim.step()
        run.steps += 1
    }
    run.wall_ns = monotonic_ns() - t0
}

fn _wait_file(path: str, seconds: float) -> bool {
    let t0 = monotonic_ns()
    while (monotonic_ns() - t0) / 1.0e9 < seconds {
        let r = spawn(["test", "-e", path])
        if r.wait() == 0 { return true }
        sleep(0.2)
    }
    return false
}

fn _wait_line(path: str, line: str, seconds: float) -> bool {
    let t0 = monotonic_ns()
    while (monotonic_ns() - t0) / 1.0e9 < seconds {
        let r = spawn(["grep", "-q", "-F", line, path])
        if r.wait() == 0 { return true }
        sleep(0.2)
    }
    return false
}

fn fly_hil(run: Run, elf: str, work: str) -> void {
    let renode = env("RENODE") ?? (env("HOME") ?? "") + "/Developer/envs/renode/Renode.app/Contents/MacOS/renode"
    let pty = work + "/link.pty"
    let console = work + "/console.txt"
    let script = [
        "using sysbus",
        "mach create \"h7\"",
        "machine LoadPlatformDescription @platforms/cpus/stm32h743.repl",
        "cpu PerformanceInMips 480",
        "logLevel 3",
        "emulation SetGlobalAdvanceImmediately true",
        f"emulation CreateUartPtyTerminal \"link\" \"{pty}\" true",
        "connector Connect usart2 link",
        f"usart3 CreateFileBackend @{console} true",
        env("FLY_RESC_EXTRA") ?? "",
        f"sysbus LoadELF @{elf}",
        "start",
    ]
    write_file(work + "/hil.resc", "\n".join(script) + "\n")
    let _cleared = spawn(["rm", "-f", pty, console]).wait()
    let listener = TcpListener.bind("127.0.0.1", PORT)
    let rdir = renode[:renode.len() - "/renode".len()]
    let rp = spawn(
        [
            "sh",
            "-c",
            f"cd '{rdir}' && exec ./renode --disable-xwt --console --plain '{work}/hil.resc' > '{work}/renode.log' 2>&1",
        ]
    )
    var sp: Process? = null
    try {
        if not _wait_file(pty, 60.0) { throw OSError("Renode did not create the UART pty") }
        sp = spawn(
            [
                "sh",
                "-c",
                f"exec socat -d0 FILE:{pty},raw,echo=0 TCP:127.0.0.1:{PORT} > '{work}/socat.log' 2>&1",
            ]
        )
        let s = listener.try_accept(30.0)
        if s is null { throw OSError("socat did not connect") }
        let stream = s ?? (throw ValueError("unreachable"))
        stream.set_nodelay(true)
        if not _wait_line(console, "jaipx4 hil: link up", 120.0) {
            throw OSError("the firmware did not come up")
        }
        let t0 = monotonic_ns()
        while not run.finished() {
            let t = run.sim.time_us
            stream.send_all(run.frames())
            var got = false
            while not got {
                let data = stream.try_recv(65536, 30.0)
                if data is null { throw OSError(f"no actuator reply from the firmware at {t} us") }
                let chunk = data ?? bytes([])
                if chunk.len() == 0 { throw OSError("the HIL link closed") }
                got = run.apply(run.parser.feed(chunk), t)
            }
            run.sim.step()
            run.steps += 1
            if run.steps % 2500 == 0 {
                print(
                    f"hil step {run.steps} sim {run.sim.time_us / 1.0e6:.1f} s wall {(monotonic_ns() - t0) / 1.0e9:.1f} s"
                )
            }
        }
        run.wall_ns = monotonic_ns() - t0
        stream.close()
    } finally {
        let q = sp
        if q is not null { (q ?? rp).kill() }
        rp.kill()
        rp.wait()
        listener.close()
    }
}

fn main() -> void {
    let args = argv()
    if args.len() < 3 {
        print("usage: fly.jai host <out.csv> | fly.jai hil <out.csv> <firmware.elf> <work dir>")
        exit(2)
    }
    let run = Run()
    if args[1] == "host" {
        fly_host(run)
    } elif args[1] == "hil" and args.len() == 5 {
        fly_hil(run, args[3], args[4])
    } else {
        print("unknown mode")
        exit(2)
    }
    write_file(args[2], "\n".join(run.rows) + "\n")
    print(run.summary())
}
