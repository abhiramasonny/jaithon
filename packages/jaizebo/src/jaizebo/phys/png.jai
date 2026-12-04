#: PNG decoding to 8-bit grey the way MuJoCo reads height field images (lodepng LCT_GREY: the red channel of
#: color pixels, the high byte of 16-bit samples).
fn _u32(d: list[int], i: int) -> int {
    return d[i] << 24 | d[i + 1] << 16 | d[i + 2] << 8 | d[i + 3]
}

fn _paeth(a: int, b: int, c: int) -> int {
    let p = a + b - c
    let pa = abs(p - a)
    let pb = abs(p - b)
    let pc = abs(p - c)
    if pa <= pb and pa <= pc { return a }
    if pb <= pc { return b }
    return c
}

#: `(width, height, grey)` for PNG `data`, `grey` row-major from the top row, one 0-255 value per pixel.
pub fn png_grey(data: bytes) -> (int, int, list[int]) {
    let d: list[int] = list(data)
    let sig = [137, 80, 78, 71, 13, 10, 26, 10]
    if d.len() < 8 or d[0:8] != sig { throw ValueError("PNG: bad signature") }
    var width = 0
    var height = 0
    var depth = 0
    var ctype = 0
    var palette: list[int] = []
    var idat: list[int] = []
    var i = 8
    while i + 8 <= d.len() {
        let n = _u32(d, i)
        let kind = bytes(d[i + 4:i + 8]).decode()
        let at = i + 8
        if kind == "IHDR" {
            width = _u32(d, at)
            height = _u32(d, at + 4)
            depth = d[at + 8]
            ctype = d[at + 9]
            if d[at + 12] != 0 { throw ValueError("PNG: interlaced images are not supported") }
        } elif kind == "PLTE" {
            palette = d[at:at + n]
        } elif kind == "IDAT" {
            idat.extend(d[at:at + n])
        } elif kind == "IEND" {
            break
        }
        i = at + n + 4
    }
    let channels = if ctype == 0 or ctype == 3 {
        1
    } elif ctype == 2 {
        3
    } elif ctype == 4 {
        2
    } else {
        4
    }
    if depth != 8 and depth != 16 { throw ValueError(f"PNG: bit depth {depth} is not supported") }
    if ctype == 3 and depth != 8 { throw ValueError("PNG: palette images need bit depth 8") }
    let bpp = channels * depth // 8
    let stride = width * bpp
    let raw: list[int] = list(__prim__.inflate(bytes(idat)))
    if raw.len() < height * (stride + 1) { throw ValueError("PNG: image data is truncated") }
    var prev: list[int] = [0] * stride
    var cur: list[int] = [0] * stride
    let grey: list[int] = [0] * (width * height)
    for r in 0..height {
        let o = r * (stride + 1)
        let f = raw[o]
        for x in 0..stride {
            let v = raw[o + 1 + x]
            let a = if x >= bpp { cur[x - bpp] } else { 0 }
            let b = prev[x]
            let c = if x >= bpp { prev[x - bpp] } else { 0 }
            let p = if f == 0 {
                0
            } elif f == 1 {
                a
            } elif f == 2 {
                b
            } elif f == 3 {
                (a + b) // 2
            } elif f == 4 {
                _paeth(a, b, c)
            } else {
                throw ValueError(f"PNG: unknown filter {f}")
            }
            cur[x] = v + p & 255
        }
        for x in 0..width {
            let s = cur[x * bpp]
            grey[r * width + x] = if ctype == 3 { palette[3 * s] } else { s }
        }
        let t = prev
        prev = cur
        cur = t
    }
    return (width, height, grey)
}
