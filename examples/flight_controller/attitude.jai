#: A 1 kHz quadrotor attitude controller (attitude P, rate PID, X mixer) closing the loop around a
#: rigid-body model, written once in typed Jaithon and run three ways with identical output: on the
#: Mac, as Cortex-M7 firmware in QEMU, and as STM32H743 firmware in Renode. `run.sh` does all three.
#:
#:     jaithon run examples/flight_controller/attitude.jai      # on the Mac
#:     examples/flight_controller/run.sh                         # Mac, QEMU, Renode, and a diff
#:
#: The firmware has no allocator and no garbage collector: `@compile` code over fixed lists goes
#: through the typed tier's C backend to arm-none-eabi-gcc. `wait_tick` paces the loop on SysTick
#: and `cycles` reads the core's cycle counter, so the emulators report a real cycle budget.
from std.baremetal import wait_tick, cycles, ticks, overruns
from std.math import sqrt

const ITERS: int = 1000
const DT: float = 0.001

@compile
fn control(
    st: list[float],
    sp: list[float],
    pid: list[float],
    motors: list[float],
    dt: float
) -> void {
    let qw: float = st[0]
    let qx: float = st[1]
    let qy: float = st[2]
    let qz: float = st[3]
    let ew: float = qw * sp[0] + qx * sp[1] + qy * sp[2] + qz * sp[3]
    let ex: float = qw * sp[1] - qx * sp[0] - qy * sp[3] + qz * sp[2]
    let ey: float = qw * sp[2] + qx * sp[3] - qy * sp[0] - qz * sp[1]
    let ez: float = qw * sp[3] - qx * sp[2] + qy * sp[1] - qz * sp[0]
    let flip: float = if ew < 0.0 { -1.0 } else { 1.0 }
    for axis in 0..3 {
        var e: float = ex
        if axis == 1 { e = ey }
        if axis == 2 { e = ez }
        let rate_sp: float = min(max(8.0 * flip * e, -3.0), 3.0)
        let w: float = st[4 + axis]
        let err: float = rate_sp - w
        pid[axis] = min(max(pid[axis] + 0.9 * err * dt, -0.3), 0.3)
        let d_raw: float = -(w - pid[6 + axis]) / dt
        pid[3 + axis] = pid[3 + axis] + 0.2 * (d_raw - pid[3 + axis])
        pid[6 + axis] = w
        motors[axis] = 0.12 * err + pid[axis] + 0.0008 * pid[3 + axis]
    }
}

@compile
fn mix(motors: list[float], hover: float) -> void {
    let r: float = motors[0]
    let p: float = motors[1]
    let y: float = motors[2]
    motors[0] = min(max(hover - r + p + y, 0.0), 1.0)
    motors[1] = min(max(hover + r + p - y, 0.0), 1.0)
    motors[2] = min(max(hover + r - p + y, 0.0), 1.0)
    motors[3] = min(max(hover - r - p - y, 0.0), 1.0)
}

@compile
fn plant(st: list[float], motors: list[float], dt: float) -> void {
    let tx: float = 0.375 * (-motors[0] + motors[1] + motors[2] - motors[3])
    let ty: float = 0.375 * (motors[0] + motors[1] - motors[2] - motors[3])
    let tz: float = 0.05 * (motors[0] - motors[1] + motors[2] - motors[3])
    let wx: float = st[4]
    let wy: float = st[5]
    let wz: float = st[6]
    let ixx: float = 0.0075
    let iyy: float = 0.0075
    let izz: float = 0.0135
    let ax: float = (tx - (izz - iyy) * wy * wz) / ixx
    let ay: float = (ty - (ixx - izz) * wz * wx) / iyy
    let az: float = (tz - (iyy - ixx) * wx * wy) / izz
    let nx: float = wx + ax * dt
    let ny: float = wy + ay * dt
    let nz: float = wz + az * dt
    let qw: float = st[0]
    let qx: float = st[1]
    let qy: float = st[2]
    let qz: float = st[3]
    let h: float = 0.5 * dt
    let w2: float = qw - h * (qx * nx + qy * ny + qz * nz)
    let x2: float = qx + h * (qw * nx + qy * nz - qz * ny)
    let y2: float = qy + h * (qw * ny + qz * nx - qx * nz)
    let z2: float = qz + h * (qw * nz + qx * ny - qy * nx)
    let inv: float = 1.0 / sqrt(w2 * w2 + x2 * x2 + y2 * y2 + z2 * z2)
    st[0] = w2 * inv
    st[1] = x2 * inv
    st[2] = y2 * inv
    st[3] = z2 * inv
    st[4] = nx
    st[5] = ny
    st[6] = nz
}

fn main() -> void {
    var st: list[float] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var sp: list[float] = [0.98877107793604, 0.14943813247359, 0.0, 0.0]
    var pid: list[float] = [0.0] * 9
    var motors: list[float] = [0.0] * 4
    var total: int = 0
    var worst: int = 0
    var sum: float = 0.0
    for k in 0..ITERS {
        wait_tick()
        let t0 = cycles()
        control(st, sp, pid, motors, DT)
        mix(motors, 0.5)
        plant(st, motors, DT)
        let spent = cycles() - t0 & 0xffffffff
        total += spent
        if spent > worst { worst = spent }
        sum += motors[0] + 2.0 * motors[1] + 4.0 * motors[2] + 8.0 * motors[3]
        if k % 100 == 99 {
            let ms: int = k + 1
            let roll_deg: float = 114.59156 * st[1]
            let rate: float = st[4]
            print(f"t {ms} ms roll {roll_deg:.3f} deg rate {rate:.4f} rad/s")
        }
    }
    print(f"state {st[0]:.9f} {st[1]:.9f} {st[2]:.9f} {st[3]:.9f}")
    print(f"rates {st[4]:.9f} {st[5]:.9f} {st[6]:.9f}")
    print(f"motors {motors[0]:.9f} {motors[1]:.9f} {motors[2]:.9f} {motors[3]:.9f} {sum:.9f}")
    print(f"cycles per iteration {total // ITERS} worst {worst}")
    print(f"ticks {ticks()} overruns {overruns()}")
}
