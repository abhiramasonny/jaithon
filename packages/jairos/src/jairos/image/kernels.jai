#: Typed-tier kernels for image codecs on flat byte lists: channel swaps, 16-bit byte swaps, PNG
#: unfiltering of all five scanline filters.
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
