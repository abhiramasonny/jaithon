#: JaiPX4: PX4's multicopter flight core in typed Jaithon, matching PX4's C++ bit for bit.
#:
#: `jaipx4.inner` holds the gyro filters, rate controller and control allocator, `jaipx4.outer` the
#: position and attitude controllers; both are allocation-free float32 code the typed tier compiles.
#: `InnerLoop` and `OuterLoop` configure them from PX4 parameters (`x500()` for the gz x500).
#:
#: ```
#: from jaipx4 import InnerLoop, x500
#: from std.linalg import vec3
#: let fc = InnerLoop(x500(), 250.0)
#: fc.step(1000000, vec3(0.0, 0.0, 0.0), vec3(0.5, 0.0, 0.0), vec3(0.0, 0.0, -0.6))
#: fc.motors()     # actuator_motors for the four rotors, in [0, 1]
#: ```
from .params import Params, generic_quad, x500
from .loops import InnerLoop, OuterLoop

export { Params, generic_quad, x500 }
export { InnerLoop, OuterLoop }
