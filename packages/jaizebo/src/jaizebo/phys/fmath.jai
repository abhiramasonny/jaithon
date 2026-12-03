#: Float64 sine and cosine the typed tier can compile: Cody-Waite reduction by pi/2 and fdlibm's kernels.
#: Accurate to about 1 ulp for |x| below 1e5; joint angles and half angles stay far inside that.
from std.math import floor

@compile
fn _kcos(x: float) -> float {
    let z: float = x * x
    let r: float = z *
        (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))))
    return 1.0 - (0.5 * z - z * r)
}

@compile
fn _ksin(x: float) -> float {
    let z: float = x * x
    let v: float = z * x
    let r: float = 8.33333333332248946124e-03 +
        z * (-1.98412698298579493134e-04 + z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))
    return x + v * (-1.66666666666666324348e-01 + z * r)
}

#: sin(x) in float64.
@compile
pub fn fsin(x: float) -> float {
    let fn_: float = floor(x * 6.36619772367581382433e-01 + 0.5)
    let y: float = (x - fn_ * 1.57079632673412561417e+00) - fn_ * 6.07710050650619224932e-11
    let q: int = int(fn_) & 3
    if q == 0 { return _ksin(y) }
    if q == 1 { return _kcos(y) }
    if q == 2 { return -_ksin(y) }
    return -_kcos(y)
}

#: cos(x) in float64.
@compile
pub fn fcos(x: float) -> float {
    let fn_: float = floor(x * 6.36619772367581382433e-01 + 0.5)
    let y: float = (x - fn_ * 1.57079632673412561417e+00) - fn_ * 6.07710050650619224932e-11
    let q: int = int(fn_) & 3
    if q == 0 { return _kcos(y) }
    if q == 1 { return -_ksin(y) }
    if q == 2 { return -_kcos(y) }
    return _ksin(y)
}
