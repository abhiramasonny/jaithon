#: Materials and textures for rendering: MJCF/SDF material specs to std.render PBR materials, MuJoCo's builtin
#: textures, and procedural surface images (concrete, asphalt, grass, landing pad) made on the CPU.
from std.gpu.launch import CPU, U32, array
from std.io import read_bytes
from std.render import Material, Texture, encode_rgba
from std.render.data import MeshData
from .phys.appearance import MaterialSpec, TextureSpec

#: A display-space (sRGB) channel in linear light.
pub fn srgb_to_linear(c: float) -> float {
    if c <= 0.04045 { return c / 12.92 }
    return ((c + 0.055) / 1.055) ** 2.4
}

#: An RGBA color with its RGB converted from display space to linear light.
pub fn linear_rgba(c: list[float]) -> list[float] {
    let a = if c.len() > 3 { c[3] } else { 1.0 }
    return [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]), a]
}

#: PBR roughness for MuJoCo's Phong `specular` and `shininess` (explicit `roughness` wins).
pub fn spec_roughness(m: MaterialSpec) -> float {
    if m.roughness >= 0.0 { return m.roughness }
    var r = 0.2 + 0.55 * (1.0 - m.shininess) - 0.3 * (m.specular - 0.5)
    if m.reflectance > 0.0 { r = r * (1.0 - 0.6 * m.reflectance) }
    return min(1.0, max(0.08, r))
}

@compile
fn _builtin_pixels(
    kind: int,
    w: int,
    h: int,
    c1: list[int],
    c2: list[int],
    mark: int,
    cm: list[int],
    out: list[int]
) -> void {
    let edge = max(1, w // 128)
    for y in 0..h {
        for x in 0..w {
            var r = c1[0]
            var g = c1[1]
            var b = c1[2]
            if kind == 1 {
                if (x < w // 2) != (y < h // 2) {
                    r = c2[0]
                    g = c2[1]
                    b = c2[2]
                }
            } elif kind == 2 {
                let t = float(y) / float(max(1, h - 1))
                r = int(c1[0] + (c2[0] - c1[0]) * t)
                g = int(c1[1] + (c2[1] - c1[1]) * t)
                b = int(c1[2] + (c2[2] - c1[2]) * t)
            }
            var marked = false
            if mark == 1 {
                marked = x < edge or y < edge or x >= w - edge or y >= h - edge
            } elif mark == 2 {
                marked = x >= w // 2 - edge and x < w // 2 + edge or
                    y >= h // 2 - edge and y < h // 2 + edge
            }
            if marked {
                r = cm[0]
                g = cm[1]
                b = cm[2]
            }
            out[y * w + x] = 0xFF000000 | b << 16 | g << 8 | r
        }
    }
}

fn _bytes3(c: list[float]) -> list[int] {
    return [
        int(min(1.0, max(0.0, c[0])) * 255.0 + 0.5),
        int(min(1.0, max(0.0, c[1])) * 255.0 + 0.5),
        int(min(1.0, max(0.0, c[2])) * 255.0 + 0.5),
    ]
}

#: PNG bytes of packed RGBA8 `pixels` (red in the low byte), `w` by `h`.
pub fn png_of(pixels: list[int], w: int, h: int) -> bytes {
    return encode_rgba(array.of(U32, pixels, device: CPU), w, h)
}

#: PNG bytes of a MuJoCo builtin texture (checker, gradient or flat, with edge or cross marks).
pub fn builtin_png(t: TextureSpec) -> bytes {
    let size = min(512, max(64, if t.width > 0 { t.width } else { 256 }))
    let kind = if t.builtin == "checker" { 1 } elif t.builtin == "gradient" { 2 } else { 0 }
    let mark = if t.mark == "edge" { 1 } elif t.mark == "cross" { 2 } else { 0 }
    let px: list[int] = [0] * (size * size)
    _builtin_pixels(
        kind,
        size,
        size,
        _bytes3(t.rgb1),
        _bytes3(t.rgb2),
        mark,
        _bytes3(t.markrgb),
        px
    )
    return png_of(px, size, size)
}

#: Caches textures by key so each image is decoded and uploaded once.
pub class TextureCache {
    var _tex: dict[str, Texture?]

    pub fn init(self) { self._tex = {} }

    #: The texture for an image file, or null when it cannot be read or decoded.
    pub fn file(self, path: str) -> Texture? {
        if self._tex.has(path) { return self._tex[path] }
        var t: Texture? = null
        try {
            t = Texture(read_bytes(path))
        } catch e {
            t = null
        }
        self._tex[path] = t
        return t
    }

    #: The texture made by `make` under `key`.
    pub fn made(self, key: str, make: fn() -> bytes) -> Texture? {
        if self._tex.has(key) { return self._tex[key] }
        var t: Texture? = null
        try {
            t = Texture(make())
        } catch e {
            t = null
        }
        self._tex[key] = t
        return t
    }

    #: The texture of MJCF texture `t` (a builtin pattern or its file).
    pub fn of_spec(self, t: TextureSpec) -> Texture? {
        if t.file != "" { return self.file(t.file) }
        if t.builtin == "none" { return null }
        return self.made(f"builtin|{t.name}", || builtin_png(t))
    }
}

#: The std.render material for `spec` (display-space colors converted to linear), textured from `textures`.
pub fn material_of(
    spec: MaterialSpec,
    textures: dict[str, TextureSpec],
    cache: TextureCache,
    rgba: list[float]? = null
) -> Material {
    let base = linear_rgba(rgba ?? spec.rgba)
    var tex: Texture? = null
    if spec.texture_file != "" { tex = cache.file(spec.texture_file) }
    let ts = textures.get(spec.texture)
    if ts is not null and tex is null { tex = cache.of_spec(ts ?? TextureSpec("")) }
    let e = spec.emission
    let metallic = if spec.metallic >= 0.0 { spec.metallic } else { 0.0 }
    return Material(
        base,
        metallic,
        spec_roughness(spec),
        [base[0] * e, base[1] * e, base[2] * e],
        texture: tex,
        cast_shadows: spec.cast_shadows
    )
}

@compile
fn _hash(x: int, y: int, seed: int) -> float {
    var h = x * 374761393 + y * 668265263 + seed * 1442695041 & 0xFFFFFFFF
    h = (h ^ h >> 13) * 1274126177 & 0xFFFFFFFF
    h = h ^ h >> 16
    return float(h & 0xFFFF) / 65535.0
}

@compile
fn _vnoise(x: float, y: float, period: int, seed: int) -> float {
    let xi = int(x)
    let yi = int(y)
    let fx = x - xi
    let fy = y - yi
    let ux = fx * fx * (3.0 - 2.0 * fx)
    let uy = fy * fy * (3.0 - 2.0 * fy)
    let x0 = xi % period
    let y0 = yi % period
    let x1 = (xi + 1) % period
    let y1 = (yi + 1) % period
    let a = _hash(x0, y0, seed)
    let b = _hash(x1, y0, seed)
    let c = _hash(x0, y1, seed)
    let d = _hash(x1, y1, seed)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
}

@compile
fn _fbm(x: float, y: float, base: int, octaves: int, seed: int) -> float {
    var sum = 0.0
    var amp = 0.5
    var f = 1
    for o in 0..octaves {
        sum += amp * _vnoise(x * f, y * f, base * f, seed + o)
        amp *= 0.5
        f *= 2
    }
    return sum
}

@compile
fn _surface_pixels(
    kind: int,
    size: int,
    seed: int,
    c1: list[float],
    c2: list[float],
    out: list[int]
) -> void {
    let cells = 8
    for y in 0..size {
        for x in 0..size {
            let u = float(x) * cells / size
            let v = float(y) * cells / size
            let n = _fbm(u, v, cells, 5, seed)
            let fine = _hash(x, y, seed + 17)
            var t = n
            var spot = 0.0
            if kind == 0 {
                t = 0.65 * n + 0.35 * fine
                let s = _fbm(u * 0.5, v * 0.5, cells // 2, 3, seed + 5)
                if s > 0.62 { spot = (s - 0.62) * 1.6 }
            } elif kind == 1 {
                t = 0.8 * n + 0.2 * fine
                if fine > 0.985 { spot = -0.6 }
            } elif kind == 3 {
                let rib = x * 16 % size * 1.0 / size
                t = 0.55 + 0.35 * (if rib < 0.5 { rib * 2.0 } else { 2.0 - rib * 2.0 }) + 0.1 * n
            } else {
                let blades = _hash(x, y // 3, seed + 3)
                t = 0.55 * n + 0.45 * blades
                let patch = _fbm(u * 0.5, v * 0.5, cells // 2, 3, seed + 9)
                if patch > 0.58 { spot = (patch - 0.58) * 1.5 }
            }
            var r = c1[0] + (c2[0] - c1[0]) * t
            var g = c1[1] + (c2[1] - c1[1]) * t
            var b = c1[2] + (c2[2] - c1[2]) * t
            if kind == 3 {
                spot = 0.0
            } elif kind == 2 {
                r += spot * 0.35
                g += spot * 0.12
            } else {
                r -= spot * 0.25
                g -= spot * 0.25
                b -= spot * 0.22
            }
            let ri = int(min(1.0, max(0.0, r)) * 255.0)
            let gi = int(min(1.0, max(0.0, g)) * 255.0)
            let bi = int(min(1.0, max(0.0, b)) * 255.0)
            out[y * size + x] = 0xFF000000 | bi << 16 | gi << 8 | ri
        }
    }
}

#: PNG bytes of a seamless procedural surface: "concrete", "asphalt", "grass" or "siding" (ribbed metal), `size` pixels square.
pub fn surface_png(kind: str, size: int = 512, seed: int = 7) -> bytes {
    let k = if kind == "concrete" {
        0
    } elif kind == "asphalt" {
        1
    } elif kind == "siding" {
        3
    } else {
        2
    }
    let (c1, c2) = if k == 0 {
        ([0.47, 0.46, 0.43], [0.70, 0.69, 0.66])
    } elif k == 1 {
        ([0.12, 0.12, 0.13], [0.3, 0.3, 0.31])
    } elif k == 3 {
        ([0.35, 0.37, 0.4], [0.85, 0.87, 0.9])
    } else {
        ([0.17, 0.21, 0.09], [0.36, 0.42, 0.2])
    }
    let px: list[int] = [0] * (size * size)
    _surface_pixels(k, size, seed, c1, c2, px)
    return png_of(px, size, size)
}

@compile
fn _pad_pixels(size: int, seed: int, out: list[int]) -> void {
    let c = size / 2.0
    for y in 0..size {
        for x in 0..size {
            let dx = (x + 0.5 - c) / c
            let dy = (y + 0.5 - c) / c
            let r = (dx * dx + dy * dy) ** 0.5
            let grit = 0.85 + 0.15 * _hash(x, y, seed)
            var cr = 0.16 * grit
            var cg = 0.17 * grit
            var cb = 0.18 * grit
            var white = false
            if r > 0.80 and r < 0.88 { white = true }
            if r > 0.96 { white = r < 1.0 }
            let ax = if dx < 0.0 { -dx } else { dx }
            let ay = if dy < 0.0 { -dy } else { dy }
            if ax > 0.22 and ax < 0.34 and ay < 0.42 { white = true }
            if ax <= 0.22 and ay < 0.06 { white = true }
            if white {
                cr = 0.92 * grit
                cg = 0.92 * grit
                cb = 0.90 * grit
            }
            if r >= 1.0 {
                cr = 0.85 * grit
                cg = 0.66 * grit
                cb = 0.08 * grit
            }
            let ri = int(min(1.0, cr) * 255.0)
            let gi = int(min(1.0, cg) * 255.0)
            let bi = int(min(1.0, cb) * 255.0)
            out[y * size + x] = 0xFF000000 | bi << 16 | gi << 8 | ri
        }
    }
}

#: PNG bytes of a helipad marking: dark disc, white ring and H, yellow surround in the corners.
pub fn pad_png(size: int = 512) -> bytes {
    let px: list[int] = [0] * (size * size)
    _pad_pixels(size, 11, px)
    return png_of(px, size, size)
}

@compile
fn _terrain_height(x: float, y: float, flat: float, rise: float, peak: float) -> float {
    let r = (x * x + y * y) ** 0.5
    if r <= flat { return 0.0 }
    var s = (r - flat) / (rise - flat)
    if s > 1.0 { s = 1.0 }
    s = s * s * (3.0 - 2.0 * s)
    let n = _fbm(x / 160.0 + 50.0, y / 160.0 + 50.0, 64, 5, 21)
    return s * peak * (0.25 + n * n * 1.6)
}

#: The terrain's height at `(x, y)` for the shape `terrain` builds with the same `flat`, `rise` and `peak`.
pub fn terrain_height(
    x: float,
    y: float,
    flat: float = 90.0,
    rise: float = 420.0,
    peak: float = 32.0
) -> float {
    return _terrain_height(x, y, flat, rise, peak)
}

@compile
fn _terrain_fill(
    n: int,
    extent: float,
    tile: float,
    flat: float,
    rise: float,
    peak: float,
    r_in: float,
    r_out: float,
    pos: list[float],
    nrm: list[float],
    uv: list[float],
    idx: list[int]
) -> int {
    let step = extent / (n - 1)
    for j in 0..n {
        for i in 0..n {
            let x = -extent / 2.0 + i * step
            let y = -extent / 2.0 + j * step
            let v = j * n + i
            let h = _terrain_height(x, y, flat, rise, peak)
            pos[3 * v] = x
            pos[3 * v + 1] = y
            pos[3 * v + 2] = h
            let e = step * 0.5
            let dx = _terrain_height(x + e, y, flat, rise, peak) -
                _terrain_height(x - e, y, flat, rise, peak)
            let dy = _terrain_height(x, y + e, flat, rise, peak) -
                _terrain_height(x, y - e, flat, rise, peak)
            var nx = -dx / (2.0 * e)
            var ny = -dy / (2.0 * e)
            let l = (nx * nx + ny * ny + 1.0) ** 0.5
            nrm[3 * v] = nx / l
            nrm[3 * v + 1] = ny / l
            nrm[3 * v + 2] = 1.0 / l
            uv[2 * v] = x / tile
            uv[2 * v + 1] = y / tile
        }
    }
    var t = 0
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let a = j * n + i
            let cx = -extent / 2.0 + (i + 0.5) * step
            let cy = -extent / 2.0 + (j + 0.5) * step
            let cr = (cx * cx + cy * cy) ** 0.5
            if cr < r_in or cr >= r_out { continue }
            idx[t] = a
            idx[t + 1] = a + 1
            idx[t + 2] = a + n + 1
            idx[t + 3] = a
            idx[t + 4] = a + n + 1
            idx[t + 5] = a + n
            t += 6
        }
    }
    return t
}

#: A square terrain `extent` meters wide on an `n` by `n` grid: flat within `flat` meters of the origin, rising
#: smoothly into noise hills up to about `peak` meters by `rise` meters out; uvs repeat every `tile` meters. Only
#: the cells whose centers lie between `r_in` and `r_out` meters from the origin are kept (rings share their edges).
pub fn terrain(
    extent: float = 1600.0,
    n: int = 241,
    tile: float = 4.0,
    flat: float = 90.0,
    rise: float = 420.0,
    peak: float = 32.0,
    r_in: float = 0.0,
    r_out: float = 1e9
) -> MeshData {
    let pos: list[float] = [0.0] * (3 * n * n)
    let nrm: list[float] = [0.0] * (3 * n * n)
    let uv: list[float] = [0.0] * (2 * n * n)
    let idx: list[int] = [0] * (6 * (n - 1) * (n - 1))
    let used = _terrain_fill(n, extent, tile, flat, rise, peak, r_in, r_out, pos, nrm, uv, idx)
    return MeshData(pos, idx[:used], nrm, uv)
}
