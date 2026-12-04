#: PX4 SITL on jaiZebo paced to real time for the QGC-role script: `px4_serve.jai -- <workdir> <seconds>`. PX4 runs as
#: instance 4 (system id 5; its onboard MAVLink link sends to UDP 14544), primed like the reference flights.
import std.os as os
from std.time import monotonic_ns, sleep_until_ns
from jaizebo.bridge import Bridge
import jaizebo.px4 as px4
from jaipx4.px4sitl import make_sim, prime, launch

const INSTANCE: int = 4

fn main() {
    let args = os.argv().filter(|a| a != "--")
    var k = 0
    for (i, a) in args.enumerate() {
        if a.ends_with("px4_serve.jai") { k = i + 1 }
    }
    let out = args[k]
    let seconds = args[k + 1].to_float() ?? 300.0
    let _rm = os.run(["rm", "-rf", out])
    if not prime(out, 1, INSTANCE) { os.exit(1) }
    let sim = make_sim("mission", 1)
    let bridge = Bridge(sim, INSTANCE)
    let proc = launch(out, INSTANCE)
    if not bridge.accept(60.0) {
        px4.stop(proc, "jaizebo", out)
        os.exit(1)
    }
    print(f"PX4 instance {INSTANCE} up; onboard link sends to UDP 127.0.0.1:{14540 + INSTANCE}")
    let t0 = monotonic_ns()
    let s0 = sim.time_us
    let n = int(seconds * 250.0)
    for _i in 0..n {
        bridge.step()
        let ahead = (sim.time_us - s0) * 1000 - (monotonic_ns() - t0)
        if ahead > 1000000 { let _late = sleep_until_ns(monotonic_ns() + ahead) }
    }
    px4.stop(proc, "jaizebo", out)
    bridge.close()
}
