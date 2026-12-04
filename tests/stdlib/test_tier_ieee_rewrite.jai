#: The `@ieee` semantic rewrite: nested helpers on one span, float32 rounding around a helper,
#: and helpers reached only through compound assignments must still give a module that checks.
from jaithon.tier.mod import semantic_text
from std.test import assert_true

let _SRC: str = "from std.math import sqrt, sin\nfrom std.linalg import float32\n\n@compile\n@ieee\nfn f0(p0: float) -> float {\n    var v2: float32 = 2.0\n    var v3: float32 = (sqrt((sin(p0))) / (v2 / (0.5 / 1.0)))\n    var d = p0 + 1.0\n    d /= p0\n    return v3 + d\n}\n"

fn test_nested_div_under_float32_binding_checks() -> void {
    let out = semantic_text("ieee_rewrite_case.jai", _SRC)
    assert_true("__prim__.f32_round(float(__jai_ieee_div(" in out)
    assert_true("fn __jai_ieee_div(" in out)
    assert_true("fn __jai_ieee_sqrt(" in out)
}
