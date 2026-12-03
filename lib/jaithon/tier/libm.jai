#: `std.math` functions the typed tier runs as calls into the platform libm (the functions the
#: interpreter's natives call, so results are bit-identical), with each one's domain check.
from .ir import H_SIN, H_COS, H_TAN, H_ASIN, H_ACOS, H_ATAN, H_ATAN2, H_EXP, H_LOG

#: Domain checks: the argument must be finite, positive, or within [-1, 1]; or none.
pub const D_NONE: int = 0
pub const D_FINITE: int = 1
pub const D_POSITIVE: int = 2
pub const D_UNIT: int = 3
#: The `S_MATH` code for `sqrt`, which raises on NaN by comparing it; it has no helper.
pub const M_SQRT: int = 10

let _ONE: dict[str, tuple[int, int]] = {
    "sin": (H_SIN, D_FINITE),
    "cos": (H_COS, D_FINITE),
    "tan": (H_TAN, D_FINITE),
    "asin": (H_ASIN, D_UNIT),
    "acos": (H_ACOS, D_UNIT),
    "atan": (H_ATAN, D_NONE),
    "exp": (H_EXP, D_NONE),
    "ln": (H_LOG, D_POSITIVE),
    "log": (H_LOG, D_POSITIVE),
}

#: The helper and domain check of one-argument function `name`, or `(-1, 0)`.
pub fn unary_helper(name: str) -> tuple[int, int] { return _ONE.get(name, (-1, 0)) }

#: The helper of two-argument function `name`, or -1.
pub fn binary_helper(name: str) -> int { return if name == "atan2" { H_ATAN2 } else { -1 } }
