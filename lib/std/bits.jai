#: Bit operations on ints as 64-bit two's complement patterns, and 32-bit wrapping helpers.
#: The typed tier compiles each one to one or a few instructions (CNT, CLZ, RBIT+CLZ, ROR, LSR).

#: Return the number of set bits in the 64-bit two's complement pattern of `x`.
#:
#: ```
#: popcount(255)   # 8
#: popcount(-1)    # 64
#: ```
pub fn popcount(x: int) -> int { return __prim__.i64_popcount(x) }

#: Return the number of set bits in the low 32 bits of `x`.
pub fn popcount32(x: int) -> int { return __prim__.i64_popcount(x & 0xFFFFFFFF) }

#: Return the number of leading zero bits in the 64-bit pattern of `x`; `clz(0)` is 64.
#:
#: ```
#: clz(1)    # 63
#: clz(-1)   # 0
#: ```
pub fn clz(x: int) -> int { return __prim__.i64_clz(x) }

#: Return the number of trailing zero bits in the 64-bit pattern of `x`; `ctz(0)` is 64.
#:
#: ```
#: ctz(8)   # 3
#: ```
pub fn ctz(x: int) -> int { return __prim__.i64_ctz(x) }

#: Rotate the 64-bit pattern of `x` left by `k` bits; `k` is taken modulo 64.
#:
#: ```
#: rotl(1, 65)   # 2
#: ```
pub fn rotl(x: int, k: int) -> int { return __prim__.i64_rotr(x, 0 -% k) }

#: Rotate the 64-bit pattern of `x` right by `k` bits; `k` is taken modulo 64.
pub fn rotr(x: int, k: int) -> int { return __prim__.i64_rotr(x, k) }

#: Rotate the low 32 bits of `x` left by `k` bits (modulo 32); the result is in `[0, 2**32)`.
#:
#: ```
#: rotl32(0x80000001, 1)   # 3
#: ```
pub fn rotl32(x: int, k: int) -> int { return __prim__.i32_rotr(x, 0 -% k) }

#: Rotate the low 32 bits of `x` right by `k` bits (modulo 32); the result is in `[0, 2**32)`.
pub fn rotr32(x: int, k: int) -> int { return __prim__.i32_rotr(x, k) }

#: Shift the 64-bit pattern of `x` right by `k` bits, filling with zeros (`>>` copies the sign).
#:
#: Raises `ValueError` for a negative `k`; `k >= 64` gives 0.
#:
#: ```
#: ushr(-1, 60)   # 15
#: ```
pub fn ushr(x: int, k: int) -> int { return __prim__.i64_ushr(x, k) }

#: The low 32 bits of `x` as an unsigned value in `[0, 2**32)`.
#:
#: ```
#: wrap_u32(-1)   # 4294967295
#: ```
pub fn wrap_u32(x: int) -> int { return x & 0xFFFFFFFF }

#: The low 32 bits of `x` as a signed value in `[-2**31, 2**31)`.
#:
#: ```
#: wrap_i32(0xFFFFFFFF)   # -1
#: ```
pub fn wrap_i32(x: int) -> int {
    let low = x & 0xFFFFFFFF
    return if low >= 0x80000000 { low - 0x100000000 } else { low }
}
