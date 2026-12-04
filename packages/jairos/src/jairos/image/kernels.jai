#: Typed-tier kernels for image codecs on flat byte lists: channel swaps, 16-bit byte swaps, PNG
#: unfiltering of all five scanline filters, and the RVL depth codec.
@compile
fn swap_channels(px: list[int], stride: int) -> void {
    var i: int = 0
    let n: int = px.len() - stride + 1
    while i < n {
        let t: int = px[i]
        px[i] = px[i + 2]
        px[i + 2] = t
        i += stride
    }
}

@compile
fn swap_bytes16(px: list[int]) -> void {
    var i: int = 0
    while i + 1 < px.len() {
        let t: int = px[i]
        px[i] = px[i + 1]
        px[i + 1] = t
        i += 2
    }
}

@compile
fn unfilter(raw: list[int], out: list[int], rows: int, row_bytes: int, bpp: int) -> int {
    for y in 0..rows {
        let f: int = raw[y * (row_bytes + 1)]
        let r: int = y * (row_bytes + 1) + 1
        let o: int = y * row_bytes
        for x in 0..row_bytes {
            var a: int = 0
            var b: int = 0
            var c: int = 0
            if x >= bpp { a = out[o + x - bpp] }
            if y > 0 { b = out[o - row_bytes + x] }
            if x >= bpp and y > 0 { c = out[o - row_bytes + x - bpp] }
            var p: int = 0
            if f == 1 {
                p = a
            } elif f == 2 {
                p = b
            } elif f == 3 {
                p = a + b >> 1
            } elif f == 4 {
                let pa0: int = b - c
                let pb0: int = a - c
                let pc0: int = a + b - 2 * c
                var pa: int = pa0
                var pb: int = pb0
                var pc: int = pc0
                if pa < 0 { pa = -pa }
                if pb < 0 { pb = -pb }
                if pc < 0 { pc = -pc }
                if pa <= pb and pa <= pc {
                    p = a
                } elif pb <= pc {
                    p = b
                } else {
                    p = c
                }
            } elif f != 0 {
                return -1
            }
            out[o + x] = raw[r + x] + p & 255
        }
    }
    return 0
}

@compile
fn depth_to_inverse(
    depth: list[float],
    out: list[int],
    qa: float,
    qb: float,
    depth_max: float
) -> void {
    for i in 0..depth.len() {
        let d: float = depth[i]
        var v: int = 0
        if d < depth_max {
            let q: float = qa / d + qb
            if q >= 65535.0 {
                v = 65535
            } elif q > 0.0 {
                v = int(q)
            }
        }
        out[i] = v
    }
}

@compile
fn inverse_to_depth(inv: list[int], out: list[float], qa: float, qb: float, nan: float) -> void {
    for i in 0..inv.len() {
        if inv[i] != 0 {
            out[i] = qa / (float(inv[i]) - qb)
        } else {
            out[i] = nan
        }
    }
}

@compile
fn clip_depth16(values: list[int], limit: int) -> void {
    for i in 0..values.len() {
        if values[i] > limit { values[i] = 0 }
    }
}

@compile
fn rvl_put(value: int, state: list[int], out: list[int]) -> void {
    var v: int = value
    var more: bool = true
    while more {
        var nibble: int = v & 7
        v = v >> 3
        if v != 0 { nibble = nibble | 8 }
        state[0] = (state[0] << 4 | nibble) & 0xFFFFFFFF
        state[1] = state[1] + 1
        if state[1] == 8 {
            out[state[2]] = state[0]
            state[2] = state[2] + 1
            state[1] = 0
            state[0] = 0
        }
        more = v != 0
    }
}

@compile
fn rvl_encode(px: list[int], out: list[int], state: list[int]) -> int {
    let n: int = px.len()
    var i: int = 0
    var previous: int = 0
    state[0] = 0
    state[1] = 0
    state[2] = 0
    while i < n {
        var zeros: int = 0
        while i < n and px[i] == 0 {
            zeros += 1
            i += 1
        }
        rvl_put(zeros, state, out)
        var nonzeros: int = 0
        var j: int = i
        while j < n and px[j] != 0 {
            nonzeros += 1
            j += 1
        }
        rvl_put(nonzeros, state, out)
        for k in 0..nonzeros {
            let current: int = px[i]
            let delta: int = current - previous
            var positive: int = delta * 2
            if delta < 0 { positive = -delta * 2 - 1 }
            rvl_put(positive, state, out)
            previous = current
            i += 1
        }
    }
    if state[1] != 0 {
        out[state[2]] = state[0] << 4 * (8 - state[1]) & 0xFFFFFFFF
        state[2] = state[2] + 1
    }
    return state[2]
}

@compile
fn rvl_get(words: list[int], state: list[int]) -> int {
    var value: int = 0
    var shift: int = 0
    var more: bool = true
    while more {
        if state[1] == 0 {
            if state[2] < words.len() {
                state[0] = words[state[2]]
            } else {
                state[0] = 0
            }
            state[2] = state[2] + 1
            state[1] = 8
        }
        let nibble: int = state[0] >> 28 & 15
        if shift > 30 {
            state[2] = words.len() + 1
            return 0
        }
        value = value | (nibble & 7) << shift
        state[0] = state[0] << 4 & 0xFFFFFFFF
        state[1] = state[1] - 1
        shift += 3
        more = nibble & 8 != 0
    }
    return value
}

@compile
fn rvl_decode(words: list[int], out: list[int], state: list[int]) -> bool {
    let n: int = out.len()
    var left: int = n
    var o: int = 0
    var previous: int = 0
    state[0] = 0
    state[1] = 0
    state[2] = 0
    while left > 0 {
        let zeros: int = rvl_get(words, state)
        left -= zeros
        if left < 0 { return false }
        for k in 0..zeros {
            out[o] = 0
            o += 1
        }
        let nonzeros: int = rvl_get(words, state)
        left -= nonzeros
        if left < 0 { return false }
        for k in 0..nonzeros {
            let positive: int = rvl_get(words, state)
            var delta: int = positive >> 1
            if positive & 1 != 0 { delta = -delta - 1 }
            previous = previous + delta & 0xFFFF
            out[o] = previous
            o += 1
        }
        if state[2] > words.len() { return false }
    }
    return true
}
