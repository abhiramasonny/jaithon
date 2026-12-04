#: Ready-made photoreal surroundings for std.render scenes: an outdoor field, a photo studio and a
#: warehouse, each lighting the scene (environment plus sun) and adding a textured ground.
from std.io import Path, read_bytes
from std.linalg import quat, transform, vec3
from std.render.data import MeshData
from std.render.scene import EnvironmentMap, Material, Mesh, Node, SKY_PHYSICAL, SKY_STUDIO, SKY_WAREHOUSE
from std.render.scene import SURFACE_ASPHALT, SURFACE_BLADE, SURFACE_CONCRETE, SURFACE_GRASS, Scene, SpotLight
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

#: A field of individual grass blades on `terrain` around `center`: `near_density` blades per square meter
#: within `near_radius`, `far_density` (wider blades) out to `radius`, thinning in patches and fading out at
#: the edge into the ground texture. `exclude` holds x, y, radius triples kept bare (pads, robot feet).
#: Blades sway with `Sky.wind` and let light through. Returns the node.
pub fn grass(
    scene: Scene,
    terrain: Terrain,
    radius: float = 30.0,
    near_radius: float = 6.0,
    near_density: float = 700.0,
    far_density: float = 80.0,
    blade_height: float = 0.1,
    blade_width: float = 0.012,
    exclude: list[float] = [],
    center: vec3 = vec3(0.0, 0.0, 0.0),
    patchiness: float = 0.45,
    seed: int = 3
) -> Node {
    let params = [
        radius,
        near_radius,
        near_density,
        far_density,
        blade_height,
        blade_width,
        float(seed),
        center.x,
        center.y,
        patchiness,
    ]
    let r = __prim__.render_grass_mesh(terrain.record(), params, exclude)
    let t = procedural_textures(SURFACE_BLADE, 64, seed)
    let m = Material(
        [1.0, 1.0, 1.0, 1.0],
        0.0,
        1.0,
        texture: t[0],
        metallic_roughness_texture: t[2],
        occlusion_texture: t[2],
        translucency: 0.6,
        wind: 1.0,
        specular: 0.5
    )
    let n = scene.add(Mesh(null, handle: r[0], triangles: r[1]), m)
    n.set_ids(0, 0)
    return n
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
    sky.fog = 0.0035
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
