#: Ready-made photoreal surroundings for std.render scenes: an outdoor field, a photo studio and a
#: warehouse, each lighting the scene (environment plus sun) and adding a textured ground.
from std.io import Path, read_bytes
from std.linalg import quat, transform, vec3
from std.render.data import MeshData
from std.render.scene import EnvironmentMap, Material, Mesh, Node, SKY_PHYSICAL, SKY_STUDIO, SKY_WAREHOUSE
from std.render.scene import SURFACE_ASPHALT, SURFACE_BLADE, SURFACE_CONCRETE, SURFACE_DIRT, SURFACE_GRASS, SURFACE_RIM
from std.render.scene import Scene, SpotLight
from std.render.scene import Texture, procedural_textures
from std.render.shapes import plane
import std.math as math

#: A PBR material from a texture set on disk: `<dir>/<name>_diff*.jpg|png` (sRGB albedo), `_nor_gl*`
#: (OpenGL normal map) and `_arm*` (occlusion, roughness, metallic), tiled every `tile` meters by a mesh
#: whose uvs are in meters. Returns null when the albedo is missing.
pub fn texture_set(
    dir: str,
    tile: float = 1.0,
    roughness: float = 1.0,
    normal_scale: float = 1.0
) -> Material? {
    let d = Path(dir)
    if not d.is_dir() { return null }
    var diff: Texture? = null
    var nor: Texture? = null
    var arm: Texture? = null
    for f in d.list() {
        let name = f.name()
        if not (name.ends_with(".jpg") or name.ends_with(".png")) { continue }
        if name.contains("_diff") {
            diff = Texture(read_bytes(f.to_str()))
        } elif name.contains("_nor_gl") {
            nor = Texture(read_bytes(f.to_str()), false)
        } elif name.contains("_arm") {
            arm = Texture(read_bytes(f.to_str()), false)
        }
    }
    if diff is null { return null }
    return Material(
        [1.0, 1.0, 1.0, 1.0],
        1.0,
        roughness,
        texture: diff,
        normal_texture: nor,
        metallic_roughness_texture: arm,
        occlusion_texture: arm,
        normal_scale: normal_scale,
        uv_scale: [1.0 / tile, 1.0 / tile]
    )
}

#: A tiled material from GPU-generated textures of `kind` (`SURFACE_*`), repeating every `tile` meters.
pub fn procedural_material(
    kind: int,
    tile: float = 2.0,
    size: int = 1024,
    seed: int = 1
) -> Material {
    let t = procedural_textures(kind, size, seed)
    return Material(
        [1.0, 1.0, 1.0, 1.0],
        1.0,
        1.0,
        texture: t[0],
        normal_texture: t[1],
        metallic_roughness_texture: t[2],
        occlusion_texture: t[2],
        uv_scale: [1.0 / tile, 1.0 / tile]
    )
}

#: Rolling hills: a `size` meter square heightfield of `resolution` squared vertices, fractal noise of
#: `height` meters amplitude and `scale` meter wavelength, flat (height 0) within `flat_radius` of `center`
#: and blending to full hills over `flat_blend` meters. `height_at` is exact and works without a GPU.
pub class Terrain {
    pub let size: float
    pub let resolution: int
    pub let seed: int
    pub let height: float
    pub let scale: float
    pub let flat_radius: float
    pub let flat_blend: float
    pub let center: vec3

    #: Describe the terrain; nothing is built until `mesh`.
    pub fn init(
        self,
        size: float = 600.0,
        resolution: int = 512,
        height: float = 6.0,
        scale: float = 120.0,
        flat_radius: float = 25.0,
        flat_blend: float = 70.0,
        seed: int = 7,
        center: vec3 = vec3(0.0, 0.0, 0.0)
    ) {
        self.size = size
        self.resolution = resolution
        self.seed = seed
        self.height = height
        self.scale = scale
        self.flat_radius = flat_radius
        self.flat_blend = flat_blend
        self.center = center
    }

    #: The 9 numbers the ground primitives take.
    pub fn record(self) -> list[float] {
        return [
            self.size,
            float(self.resolution),
            float(self.seed),
            self.height,
            self.scale,
            self.flat_radius,
            self.flat_blend,
            self.center.x,
            self.center.y,
        ]
    }

    #: Ground height in meters at world `(x, y)`.
    pub fn height_at(self, x: float, y: float) -> float {
        return __prim__.render_terrain_height(self.record(), x, y)
    }

    #: Upload the heightfield (uvs in meters, so tile materials with `uv_scale`).
    pub fn mesh(self) -> Mesh {
        let r = __prim__.render_terrain_mesh(self.record())
        return Mesh(null, handle: r[0], triangles: r[1])
    }
}

#: Real-world grass dimensions for `GrassField`: blade `height` (meters, varied by `height_var`), blade
#: `width`, `density` in blades per square meter, curve `segments`, `clumping` (0 even, 1 tight tufts of
#: `clump_size` meters), the fractions of tufts that are broadleaf `weeds` and `clover`, `dryness` (0 green
#: to 1 straw), the `edge` meters over which grass thins, shortens and browns toward exclusions, and the
#: level of detail: full density within `near` meters of the camera, `mid_density` (a fraction, with wider
#: blades) out to `mid` meters, and `far_density` out to `radius`.
pub class GrassPreset {
    pub var height: float
    pub var height_var: float
    pub var width: float
    pub var density: float
    pub var segments: int
    pub var clumping: float
    pub var clump_size: float
    pub var weeds: float
    pub var clover: float
    pub var dryness: float
    pub var edge: float
    pub var near: float
    pub var far_density: float
    pub var radius: float
    pub var mid: float
    pub var mid_density: float

    #: A preset; see the named constructors for real ones.
    pub fn init(
        self,
        height: float,
        width: float,
        density: float,
        height_var: float = 0.35,
        segments: int = 2,
        clumping: float = 0.4,
        clump_size: float = 0.2,
        weeds: float = 0.02,
        clover: float = 0.04,
        dryness: float = 0.15,
        edge: float = 0.7,
        near: float = 10.0,
        far_density: float = 0.2,
        radius: float = 35.0,
        mid: float = 12.0,
        mid_density: float = 0.3
    ) {
        self.height = height
        self.height_var = height_var
        self.width = width
        self.density = density
        self.segments = segments
        self.clumping = clumping
        self.clump_size = clump_size
        self.weeds = weeds
        self.clover = clover
        self.dryness = dryness
        self.edge = edge
        self.near = near
        self.far_density = far_density
        self.radius = radius
        self.mid = mid
        self.mid_density = mid_density
    }

    #: A mowed lawn: 4 to 8 cm fine blades with clover.
    pub static fn lawn() -> GrassPreset {
        return GrassPreset(
            0.06,
            0.0035,
            2200.0,
            height_var: 0.3,
            segments: 1,
            clumping: 0.2,
            clump_size: 0.12,
            weeds: 0.02,
            clover: 0.12,
            dryness: 0.05,
            edge: 0.4,
            near: 4.0,
            far_density: 0.06,
            radius: 22.0,
            mid: 10.0,
            mid_density: 0.25
        )
    }

    #: Rough, unmowed grass: 15 to 30 cm tufts with weeds.
    pub static fn rough() -> GrassPreset {
        return GrassPreset(
            0.22,
            0.005,
            700.0,
            height_var: 0.4,
            segments: 2,
            clumping: 0.55,
            clump_size: 0.22,
            weeds: 0.05,
            clover: 0.04,
            dryness: 0.2,
            edge: 0.8,
            near: 10.0,
            far_density: 0.18,
            radius: 35.0
        )
    }

    #: A meadow: 40 to 60 cm grass gone partly to straw.
    pub static fn meadow() -> GrassPreset {
        return GrassPreset(
            0.5,
            0.007,
            300.0,
            height_var: 0.25,
            segments: 3,
            clumping: 0.6,
            clump_size: 0.3,
            weeds: 0.06,
            clover: 0.0,
            dryness: 0.4,
            edge: 1.0,
            near: 12.0,
            far_density: 0.25,
            radius: 40.0
        )
    }

    #: An airfield: mowed 4 to 9 cm grass with clover and a few weeds, the default outdoors.
    pub static fn airfield() -> GrassPreset {
        return GrassPreset(
            0.06,
            0.0026,
            2800.0,
            height_var: 0.3,
            segments: 1,
            clumping: 0.3,
            clump_size: 0.18,
            weeds: 0.04,
            clover: 0.08,
            dryness: 0.0,
            edge: 0.6,
            near: 4.0,
            far_density: 0.03,
            radius: 25.0,
            mid: 10.0,
            mid_density: 0.2
        )
    }
}

#: Grass that follows the camera: square tiles of `tile` meters generated on demand around the last
#: `update` position, dense within `preset.near` and sparser out to `preset.radius`, beyond which the ground
#: texture carries on; only the near tiles cast sun shadows. Blades sit on `terrain`, sway with `Sky.wind`,
#: let light through and are seen by every ray. `exclude` holds x, y, half x, half y rectangles (half y 0
#: makes a circle of radius half x) kept bare with a soft worn edge. Tiles are deterministic in world position, so they never seam or change.
#:
#: ```
#: let field = GrassField(scene, terrain, GrassPreset.airfield(), exclude: [0.0, 0.0, 1.6, 1.6])
#: field.update(camera.pose.p, wait: true)
#: ```
pub class GrassField {
    pub let scene: Scene
    pub let terrain: Terrain
    pub let preset: GrassPreset
    pub let tile: float
    pub var exclude: list[float]
    pub var seed: int
    pub let material: Material
    pub let far_material: Material
    var _tiles: dict[str, tuple[Node?, Mesh?, int]]
    var _jobs: dict[str, tuple[int, int]]

    #: A field on `terrain` in `scene`; nothing is generated until `update`.
    pub fn init(
        self,
        scene: Scene,
        terrain: Terrain,
        preset: GrassPreset = GrassPreset.airfield(),
        exclude: list[float] = [],
        tile: float = 6.0,
        seed: int = 3
    ) {
        self.scene = scene
        self.terrain = terrain
        self.preset = preset
        self.tile = tile
        self.exclude = exclude
        self.seed = seed
        let t = procedural_textures(SURFACE_BLADE, 64, seed)
        self.material = Material(
            [1.0, 1.0, 1.0, 1.0],
            0.0,
            1.0,
            texture: t[0],
            metallic_roughness_texture: t[2],
            occlusion_texture: t[2],
            translucency: 0.5,
            wind: 1.0,
            specular: 0.5
        )
        self.far_material = Material(
            [1.0, 1.0, 1.0, 1.0],
            0.0,
            1.0,
            texture: t[0],
            metallic_roughness_texture: t[2],
            occlusion_texture: t[2],
            translucency: 0.5,
            wind: 1.0,
            specular: 0.5,
            cast_shadows: false
        )
        self._tiles = {}
        self._jobs = {}
    }

    fn _params(self, x0: float, y0: float, lod: int) -> list[float] {
        let p = self.preset
        let frac = if lod == 0 { 1.0 } elif lod == 1 { p.mid_density } else { p.far_density }
        let far = lod > 0
        let d = p.density * frac
        let ws = (1.0 / frac) ** 0.5 * 0.6 + (if lod == 0 { 0.4 } else { 0.0 })
        return [x0, y0, x0 + self.tile, y0 + self.tile, d, p.height, p.height_var, p.width, float(if far {
            1
        } else {
            p.segments
        }), float(self.seed), p.clumping, p.clump_size, if far {
            0.0
        } else {
            p.weeds
        }, if far {
            0.0
        } else {
            p.clover
        }, p.dryness, p.edge, ws]
    }

    #: Bring the field to `radius` around `at`: tiles that are missing or need another level of detail are
    #: built on background threads, nearest first, and swapped in by later calls as they finish, so a moving
    #: camera never waits; the old tile stays drawn until its replacement arrives. With `wait` every tile is
    #: finished before returning (stills). Returns the tiles swapped in by this call.
    pub fn update(self, at: vec3, wait: bool = false) -> int {
        let p = self.preset
        let r = p.radius
        let i0 = int(math.floor((at.x - r) / self.tile))
        let i1 = int(math.floor((at.x + r) / self.tile))
        let j0 = int(math.floor((at.y - r) / self.tile))
        let j1 = int(math.floor((at.y + r) / self.tile))
        var want: dict[str, int] = {}
        var order: list[tuple[float, str, float, float]] = []
        for j in j0..=j1 {
            for i in i0..=i1 {
                let x0 = i * self.tile
                let y0 = j * self.tile
                let dx = max(0.0, max(x0 - at.x, at.x - (x0 + self.tile)))
                let dy = max(0.0, max(y0 - at.y, at.y - (y0 + self.tile)))
                let d = (dx * dx + dy * dy) ** 0.5
                if d > r { continue }
                let key = f"{i},{j}"
                want[key] = if d <= p.near { 0 } elif d <= p.mid { 1 } else { 2 }
                order.push((d, key, x0, y0))
            }
        }
        order.sort(|entry| entry[0])
        for (_, key, x0, y0) in order {
            let lod = want[key]
            let have = self._tiles.get(key)
            if have is not null and have[2] == lod { continue }
            let job = self._jobs.get(key)
            if job is not null {
                if job[1] == lod { continue }
                __prim__.render_grass_cancel(job[0])
            }
            let id = __prim__.render_grass_tile_async(
                self.terrain.record(),
                self._params(x0, y0, lod),
                self.exclude
            )
            self._jobs[key] = (id, lod)
        }
        for key in [k for k in self._jobs.keys()] {
            if key not in want {
                __prim__.render_grass_cancel(self._jobs[key][0])
                self._jobs.remove(key)
            }
        }
        var swapped = 0
        for key in [k for k in self._jobs.keys()] {
            let job = self._jobs[key]
            let res = __prim__.render_grass_poll(job[0], wait)
            if res is null { continue }
            self._jobs.remove(key)
            let have = self._tiles.get(key)
            if have is not null { self._drop(have) }
            if res == false {
                self._tiles[key] = (null, null, job[1])
            } else {
                let mesh = Mesh(null, handle: res[0], triangles: res[1])
                let n = self.scene.add(mesh, if job[1] == 0 {
                    self.material
                } else {
                    self.far_material
                })
                n.set_ids(0, 0)
                self._tiles[key] = (n, mesh, job[1])
            }
            swapped += 1
        }
        for key in [k for k in self._tiles.keys()] {
            if key not in want {
                self._drop(self._tiles[key])
                self._tiles.remove(key)
            }
        }
        return swapped
    }

    #: Carry this field's colors on to the horizon over `ground` (the terrain node): beyond `preset.mid` meters
    #: from the camera its surface blends into the grass canopy's color field, fully so by `preset.radius`.
    pub fn cover(self, ground: Node) -> void {
        let m = ground.material
        m.canopy = [
            self.preset.mid,
            self.preset.radius * 0.95,
            float(self.seed),
            self.preset.dryness,
        ]
        ground.set_material(m)
    }

    #: Tiles still being built in the background.
    pub fn pending(self) -> int { return self._jobs.len() }

    fn _drop(self, entry: tuple[Node?, Mesh?, int]) -> void {
        let n = entry[0]
        if n is not null { n.remove() }
        let m = entry[1]
        if m is not null { m.free() }
    }

    #: Number of grass triangles currently in the scene.
    pub fn triangle_count(self) -> int {
        var total = 0
        for (_, e) in self._tiles.items() {
            let m = e[1]
            if m is not null { total += m.triangle_count }
        }
        return total
    }

    #: Remove every tile and cancel the builds in flight.
    pub fn clear(self) -> void {
        for (_, e) in self._tiles.items() { self._drop(e) }
        for (_, j) in self._jobs.items() { __prim__.render_grass_cancel(j[0]) }
        self._tiles = {}
        self._jobs = {}
    }
}

#: A worn dirt band `width` meters wide around the rectangle of half sizes `hx`, `hy` centered at `at`,
#: fading from bare earth at the edge into the ground: the soft transition between a pad and grass.
pub fn rim(
    scene: Scene,
    terrain: Terrain,
    at: vec3,
    hx: float,
    hy: float,
    width: float = 0.5
) -> Node {
    let t = procedural_textures(SURFACE_RIM, 512, 5)
    let dirt = procedural_textures(SURFACE_DIRT, 512, 5)
    let m = Material(
        [1.0, 1.0, 1.0, 1.0],
        0.0,
        1.0,
        texture: t[0],
        normal_texture: dirt[1],
        metallic_roughness_texture: t[2],
        alpha_mode: "blend",
        cast_shadows: false
    )
    var pos: list[float] = []
    var uv: list[float] = []
    var idx: list[int] = []
    let corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    let outs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    var along = 0.0
    for k in 0..4 {
        let a = corners[k]
        let b = corners[(k + 1) % 4]
        let oa = outs[k]
        let ob = outs[(k + 1) % 4]
        let len = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
        let base = pos.len() // 3
        for (c, o, u) in [(a, oa, along), (b, ob, along + len)] {
            for (s, v) in [(0.0, 0.0), (1.0, 1.0)] {
                let x = at.x + c[0] + o[0] * width * s
                let y = at.y + c[1] + o[1] * width * s
                pos.extend([x, y, terrain.height_at(x, y) + 0.006])
                uv.extend([u / 1.5, v])
            }
        }
        idx.extend([base, base + 2, base + 3, base, base + 3, base + 1])
        along += len
    }
    let nrm = [0.0, 0.0, 1.0] * (pos.len() // 3)
    let n = scene.add_mesh(MeshData(pos, idx, nrm, uv), m)
    n.set_ids(0, 0)
    return n
}

#: A field of grass around `center` on `terrain` from `preset`, built once (use `GrassField.update` to
#: follow a moving camera). `exclude` holds x, y, radius circles. Returns the field.
pub fn grass(
    scene: Scene,
    terrain: Terrain,
    preset: GrassPreset = GrassPreset.airfield(),
    exclude: list[float] = [],
    center: vec3 = vec3(0.0, 0.0, 0.0),
    seed: int = 3
) -> GrassField {
    var quads: list[float] = []
    var i = 0
    while i + 2 < exclude.len() {
        quads.extend([exclude[i], exclude[i + 1], exclude[i + 2], 0.0])
        i += 3
    }
    let field = GrassField(scene, terrain, preset, quads, seed: seed)
    let _built = field.update(center, wait: true)
    return field
}

fn _ground(scene: Scene, material: Material, size: float) -> Node {
    let n = scene.add_mesh(plane(size, size, 1.0), material)
    n.set_ids(0, 0)
    return n
}

#: An outdoor field: a physically based sky with the sun `elevation` radians up at `azimuth`, or the HDR
#: image at `hdr` (its sun clipped into a shadow-casting light), over `size` meters of grass (`ground`, or
#: procedural grass), or over `terrain` with distance-blended detail. Returns the ground node.
pub fn outdoor(
    scene: Scene,
    elevation: float = 0.75,
    azimuth: float = -2.2,
    hdr: str? = null,
    ground: Material? = null,
    size: float = 400.0,
    sun: float = 4.0,
    terrain: Terrain? = null
) -> Node {
    let sky = scene.sky
    if hdr is not null {
        let env = EnvironmentMap(read_bytes(hdr))
        sky.use_map(env, 1.0)
        sky.intensity = 1.0
    } else {
        sky.model = SKY_PHYSICAL
        sky.set_sun(elevation, azimuth)
        sky.sun_intensity = sun
        sky.sun_color = [1.0, 1.0, 1.0]
        sky.turbidity = 2.0
    }
    sky.sun_radius = 0.0047
    sky.ground_albedo = [0.08, 0.1, 0.05]
    sky.fog = 0.0012
    sky.fog_height = 60.0
    sky.wind = [1.6, 0.7]
    sky.shadow_distance = 40.0
    sky.cascades = 3
    scene.update_sky()
    let mat = ground ?? procedural_material(SURFACE_GRASS, 3.0)
    if terrain is null { return _ground(scene, mat, size) }
    mat.detail = if mat.detail > 0.0 { mat.detail } else { 0.13 }
    let n = scene.add((terrain ?? Terrain()).mesh(), mat)
    n.set_ids(0, 0)
    return n
}

fn _cyclorama(width: float, depth: float, height: float, radius: float, steps: int) -> MeshData {
    var prof: list[tuple[float, float, float, float]] = [
        (-depth, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0, 1.0),
    ]
    for i in 1..steps {
        let a = math.PI / 2.0 * i / steps
        prof.push((radius * math.sin(a), radius * (1.0 - math.cos(a)), -math.sin(a), math.cos(a)))
    }
    prof.push((radius, radius, -1.0, 0.0))
    prof.push((radius, height, -1.0, 0.0))
    var pos: list[float] = []
    var nrm: list[float] = []
    var uv: list[float] = []
    var idx: list[int] = []
    var along = 0.0
    for (k, p) in prof.enumerate() {
        if k > 0 {
            let q = prof[k - 1]
            along += ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5
        }
        for y in [-width / 2.0, width / 2.0] {
            pos.extend([p[0], y, p[1]])
            nrm.extend([p[2], 0.0, p[3]])
            uv.extend([y, along])
        }
        if k > 0 {
            let b = 2 * k
            idx.extend([b - 2, b - 1, b + 1, b - 2, b + 1, b])
        }
    }
    return MeshData(pos, idx, nrm, uv)
}

#: A photo studio: soft boxes in the environment, a large soft key spot light from `key_azimuth` aimed at
#: the origin, a faint top fill, and a seamless curved backdrop (`color`, matte) behind the origin facing
#: -X; or the HDR studio image at `hdr` as the environment. Returns the backdrop node.
pub fn studio(
    scene: Scene,
    hdr: str? = null,
    color: list[float] = [0.2, 0.2, 0.21, 1.0],
    distance: float = 3.0,
    key_azimuth: float = 2.3,
    key: float = 3.0
) -> Node {
    let sky = scene.sky
    if hdr is not null {
        let env = EnvironmentMap(read_bytes(hdr), 0.0)
        sky.use_map(env)
    } else {
        sky.model = SKY_STUDIO
    }
    sky.set_sun(1.3, key_azimuth)
    sky.sun_color = [1.0, 0.98, 0.96]
    sky.sun_intensity = 0.35
    sky.sun_radius = 0.2
    sky.blur = 0.0
    sky.intensity = 0.25
    sky.shadow_distance = 12.0
    sky.cascades = 3
    scene.update_sky()
    let r = 3.2
    let at = vec3(r * math.cos(key_azimuth) * 0.8, r * math.sin(key_azimuth) * 0.8, 2.4)
    let aim = vec3(-at.x, -at.y, 0.4 - at.z)
    let _k = scene.add_light(
        SpotLight(at, aim, [1.0, 0.97, 0.93], key * r * r, 0.0, 0.5, 0.95, 0.45)
    )
    let mesh = _cyclorama(14.0, 12.0, 7.0, 2.5, 24)
    let m = Material(color, 0.0, 0.62)
    let n = scene.add_mesh(mesh, m, transform(quat(), vec3(distance, 0.0, 0.0)))
    n.set_ids(0, 0)
    return n
}

#: An indoor warehouse lit by rows of ceiling strips and windows (or the HDR image at `hdr`), over a
#: concrete floor (`ground`, or procedural concrete). Returns the floor node.
pub fn warehouse(
    scene: Scene,
    hdr: str? = null,
    ground: Material? = null,
    size: float = 60.0
) -> Node {
    let sky = scene.sky
    if hdr is not null {
        let env = EnvironmentMap(read_bytes(hdr))
        sky.use_map(env)
    } else {
        sky.model = SKY_WAREHOUSE
        sky.set_sun(1.2, 0.6)
        sky.sun_intensity = 1.2
        sky.sun_color = [1.0, 0.96, 0.9]
    }
    sky.sun_radius = 0.06
    sky.shadow_distance = 20.0
    scene.update_sky()
    return _ground(scene, ground ?? procedural_material(SURFACE_CONCRETE, 2.5), size)
}

#: A tiled asphalt (or `ground`) pad of `size` meters centered at `at`, a few millimeters above the ground.
pub fn pad(
    scene: Scene,
    size: float = 3.0,
    at: vec3 = vec3(0.0, 0.0, 0.0),
    ground: Material? = null
) -> Node {
    let m = ground ?? procedural_material(SURFACE_ASPHALT, 2.0)
    let n = scene.add_mesh(
        plane(size, size, 1.0),
        m,
        transform(quat(), vec3(at.x, at.y, at.z + 0.004))
    )
    n.set_ids(0, 0)
    return n
}
