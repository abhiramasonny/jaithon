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
