# jaipx4

PX4's multicopter flight core in typed Jaithon: gyro filters, rate controller, control allocation and motor outputs (`jaipx4.inner`), position and attitude controllers (`jaipx4.outer`), with PX4's parameter names and x500 defaults (`jaipx4.params`). Every output matches PX4's C++ bit for bit when PX4 is built with IEEE float and correctly rounded libm.

```
from jaipx4 import InnerLoop, x500
from std.linalg import vec3
let fc = InnerLoop(x500(), 250.0)
fc.step(1000000, vec3(0.0, 0.0, 0.0), vec3(0.5, 0.0, 0.0), vec3(0.0, 0.0, -0.6))
fc.motors()
```

Equivalence against PX4 (needs a PX4 checkout with a SITL build, `PX4_ROOT`):

```
packages/jaipx4/harness/build.sh $OUT
$OUT/px4ref_crlibm gen $OUT/crlibm 20000
./jaithon run packages/jaipx4/harness/compare.jai $OUT/crlibm
./jaithon run packages/jaipx4/harness/bench.jai $OUT/crlibm 200000
```

Tests: `./jaithon test packages/jaipx4/tests` (unit tests plus recorded PX4 fixtures).

## EKF2

`jaipx4.ekf` is PX4's EKF2 (24-state error-state filter with GNSS, barometer, magnetometer with WMM declination, gravity, zero-velocity, zero-gyro and fake position/height fusion, the EKF-GSF yaw estimator, IMU downsampling, delayed-horizon buffers and the output predictor) on four flat buffers. `jaipx4.estimator.Estimator` wraps them with PX4's parameter names and the x500 SITL defaults, and `jaipx4.gnss_checks` is the sensors module's GNSS quality checks that produce each sample's `usable` flag.

```
from jaipx4.estimator import Estimator
let e = Estimator()
e.set_imu(5000, [0.0, 0.0, 0.0], [0.0, 0.0, -0.049], 0.005, 0.005, [false, false, false])
e.update()
```

Equivalence against PX4's EKF2 library and its own sensor simulator (`PX4_ROOT` with a SITL build):

```
packages/jaipx4/harness/ekf/build.sh $OUT crlibm bench
$OUT/ekfref_crlibm gen sim_flight $OUT                 # or a replay CSV (harness/ekf/ulog2csv.py makes one from a ULog)
./jaithon run packages/jaipx4/harness/ekf/compare.jai -- $OUT sim_flight
./jaithon run packages/jaipx4/harness/ekf/bench.jai -- $OUT/sim_flight.tape
$OUT/ekfref_bench bench $OUT/sim_flight.tape 5
```
