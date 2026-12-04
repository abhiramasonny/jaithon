#: GPU scenes for std.render: meshes, textures, metallic-roughness materials, nodes placed by
#: `std.linalg` transforms, instanced and point-cloud nodes over `std.gpu` arrays, lights and the sky.
from std.gpu.launch import array
from std.linalg import transform, vec3
from std.render.camera import pose16
from std.render.data import MaterialData, MeshData, ModelData, mul16
import std.math

#: Instance arrays of `mat44` (row-major 4x4 per instance).
pub const INSTANCE_MAT44: int = 1
#: Instance arrays of `transform` (rotation then translation per instance).
pub const INSTANCE_TRANSFORM: int = 2

#: Whether this machine can render (a Metal GPU is present).
pub fn is_available() -> bool { return __prim__.render_available() }

#: Whether the GPU can ray trace (needed by `Lidar`).
pub fn has_raytracing() -> bool { return __prim__.render_raytracing() }

#: Geometry uploaded to the GPU.
pub class Mesh {
    pub let handle: int
    pub let triangle_count: int
    pub let primitive: int

    #: Upload `data`, filling missing normals first; with `handle` 0 or above, wrap that native triangle
    #: mesh of `triangles` triangles instead.
    pub fn init(self, data: MeshData?, handle: int = -1, triangles: int = 0) {
        if handle >= 0 {
            self.handle = handle
            self.triangle_count = triangles
            self.primitive = 0
        } else {
            let d = data ?? MeshData([], [])
            d.ensure_normals()
            self.handle = __prim__.render_mesh_new(
                d.positions,
                d.normals,
                d.uvs,
                d.indices,
                d.primitive
            )
            self.triangle_count = d.triangle_count()
            self.primitive = d.primitive
        }
    }

    #: Release the GPU buffers; nodes already using the mesh keep it alive.
    pub fn free(self) -> void { __prim__.render_mesh_free(self.handle) }

    #: The axis-aligned bounds of the vertices as `[min x, min y, min z, max x, max y, max z]`.
    pub fn bounds(self) -> list[float] { return __prim__.render_mesh_bounds(self.handle) }
}

#: Sky models for `Sky.model`: the legacy three-color gradient, a physically based atmosphere lit by the
#: sun, an equirectangular HDR map (`Sky.map`), a photo studio with soft boxes and an indoor warehouse.
pub const SKY_GRADIENT: int = 0
#: See `SKY_GRADIENT`.
pub const SKY_PHYSICAL: int = 1
#: See `SKY_GRADIENT`.
pub const SKY_MAP: int = 2
#: See `SKY_GRADIENT`.
pub const SKY_STUDIO: int = 3
#: See `SKY_GRADIENT`.
pub const SKY_WAREHOUSE: int = 4

#: Kinds of GPU-generated surface textures for `procedural_textures`.
pub const SURFACE_GRASS: int = 0
#: See `SURFACE_GRASS`.
pub const SURFACE_ASPHALT: int = 1
#: See `SURFACE_GRASS`.
pub const SURFACE_CONCRETE: int = 2
#: See `SURFACE_GRASS`.
pub const SURFACE_DIRT: int = 3
#: See `SURFACE_GRASS`.
pub const SURFACE_CARBON: int = 4
#: See `SURFACE_GRASS`: a 1 by 1 strip of grass blade colors (u picks one of 8 variants, v runs root to tip).
pub const SURFACE_BLADE: int = 5
#: See `SURFACE_GRASS`: bare worn dirt whose alpha fades across v, for soft rims around pads and paths.
pub const SURFACE_RIM: int = 6

#: A mipmapped GPU texture: sRGB color decoded from PNG or JPEG bytes, or linear data (normal,
#: metallic-roughness, occlusion maps) when `srgb` is false.
pub class Texture {
    pub let handle: int

    #: Decode `data` (a PNG or JPEG file's bytes) into a mipmapped texture; a negative `handle` wraps an
    #: existing native texture instead.
    pub fn init(self, data: bytes?, srgb: bool = true, handle: int = -1) {
        self.handle = if handle >= 0 {
            handle
        } else {
            __prim__.render_texture_new(data ?? bytes([]), if srgb {
                0
            } else {
                1
            })
        }
    }

    #: Release the texture.
    pub fn free(self) -> void { __prim__.render_texture_free(self.handle) }
}

#: An HDR environment image (Radiance `.hdr` or OpenEXR) for `Sky.map`, with its sun split out: pixels
#: brighter than `clip_sun` become an analytic sun (`sun_direction`, `sun_irradiance`) that casts shadows.
pub class EnvironmentMap {
    pub let texture: Texture
    pub let width: int
    pub let height: int
    pub let sun_direction: vec3
    pub let sun_irradiance: list[float]

    #: Decode `data`; `clip_sun` 0 keeps the image as it is.
    pub fn init(self, data: bytes, clip_sun: float = 50.0) {
        let r = __prim__.render_texture_hdr(data, clip_sun)
        self.texture = Texture(null, handle: r[0])
        self.width = int(r[1])
        self.height = int(r[2])
        self.sun_direction = vec3(r[3], r[4], r[5])
        self.sun_irradiance = [r[6], r[7], r[8]]
    }

    #: Whether a sun was found and clipped.
    pub fn has_sun(self) -> bool {
        return self.sun_irradiance[0] + self.sun_irradiance[1] + self.sun_irradiance[2] > 0.0
    }
}

#: Albedo, normal and occlusion-roughness-metallic textures of a tileable surface generated on the GPU:
#: one of the `SURFACE_*` kinds at `size` pixels square. `bump` scales the normal map, `tint` the albedo.
pub fn procedural_textures(
    kind: int,
    size: int = 1024,
    seed: int = 1,
    bump: float = 2.0,
    tint: float = 1.0
) -> list[Texture] {
    let hs = __prim__.render_texture_procedural(kind, size, seed, [bump, tint, 0.0, 0.0])
    return [Texture(null, handle: h) for h in hs]
}

#: Surface parameters: glTF 2.0 metallic-roughness with every texture map (base color, tangent-space
#: normal, metallic-roughness in G and B, occlusion in R, emissive), alpha modes ("auto", "opaque",
#: "mask", "blend"), clearcoat and transmission, plus flags for unlit markers, shadow casting, lidar return
#: strength (`retro`) and point size in pixels. `uv_scale` and `uv_offset` transform texture coordinates.
#: In the photoreal modes `detail` (a uv ratio such as 0.13) blends in a coarser copy of every map with
#: distance and adds macro variation (kills tiling on large ground), `translucency` lets light through
#: thin foliage, `wind` sways vertices by their uv v (0 at the root, 1 at the tip), and `fade` (meters)
#: dissolves the surface between 70% of that distance from the camera and the full distance. `canopy` (start
#: and end meters, grass seed, dryness; set by `GrassField.cover`) blends the surface with distance into the
#: color field of a grass canopy, carrying a grass field on to the horizon.
pub class Material {
    pub var base_color: list[float]
    pub var metallic: float
    pub var roughness: float
    pub var emissive: list[float]
    pub var texture: Texture?
    pub var unlit: bool
    pub var cast_shadows: bool
    pub var retro: float
    pub var point_size: float
    pub var normal_texture: Texture?
    pub var metallic_roughness_texture: Texture?
    pub var occlusion_texture: Texture?
    pub var emissive_texture: Texture?
    pub var normal_scale: float
    pub var occlusion_strength: float
    pub var alpha_mode: str
    pub var alpha_cutoff: float
    pub var double_sided: bool
    pub var clearcoat: float
    pub var clearcoat_roughness: float
    pub var transmission: float
    pub var ior: float
    pub var specular: float
    pub var uv_scale: list[float]
    pub var uv_offset: list[float]
    pub var detail: float
    pub var translucency: float
    pub var wind: float
    pub var fade: float
    pub var canopy: list[float]

    #: A material with linear RGBA `base_color`.
    pub fn init(
        self,
        base_color: list[float] = [0.8, 0.8, 0.8, 1.0],
        metallic: float = 0.0,
        roughness: float = 0.5,
        emissive: list[float] = [0.0, 0.0, 0.0],
        texture: Texture? = null,
        unlit: bool = false,
        cast_shadows: bool = true,
        retro: float = 1.0,
        point_size: float = 3.0,
        normal_texture: Texture? = null,
        metallic_roughness_texture: Texture? = null,
        occlusion_texture: Texture? = null,
        emissive_texture: Texture? = null,
        normal_scale: float = 1.0,
        occlusion_strength: float = 1.0,
        alpha_mode: str = "auto",
        alpha_cutoff: float = 0.5,
        double_sided: bool = true,
        clearcoat: float = 0.0,
        clearcoat_roughness: float = 0.05,
        transmission: float = 0.0,
        ior: float = 1.5,
        specular: float = 1.0,
        uv_scale: list[float] = [1.0, 1.0],
        uv_offset: list[float] = [0.0, 0.0],
        detail: float = 0.0,
        translucency: float = 0.0,
        wind: float = 0.0,
        fade: float = 0.0,
        canopy: list[float] = [0.0, 0.0, 0.0, 0.0]
    ) {
        self.base_color = if base_color.len() == 3 {
            [base_color[0], base_color[1], base_color[2], 1.0]
        } else {
            base_color
        }
        self.metallic = metallic
        self.roughness = roughness
        self.emissive = emissive
        self.texture = texture
        self.unlit = unlit
        self.cast_shadows = cast_shadows
        self.retro = retro
        self.point_size = point_size
        self.normal_texture = normal_texture
        self.metallic_roughness_texture = metallic_roughness_texture
        self.occlusion_texture = occlusion_texture
        self.emissive_texture = emissive_texture
        self.normal_scale = normal_scale
        self.occlusion_strength = occlusion_strength
        self.alpha_mode = alpha_mode
        self.alpha_cutoff = alpha_cutoff
        self.double_sided = double_sided
        self.clearcoat = clearcoat
        self.clearcoat_roughness = clearcoat_roughness
        self.transmission = transmission
        self.ior = ior
        self.specular = specular
        self.uv_scale = uv_scale
        self.uv_offset = uv_offset
        self.detail = detail
        self.translucency = translucency
        self.wind = wind
        self.fade = fade
        self.canopy = canopy
    }

    #: The material a loader produced, with its textures decoded (data maps as linear).
    pub static fn from_data(d: MaterialData) -> Material {
        return Material(
            d.base_color,
            d.metallic,
            d.roughness,
            d.emissive,
            _decode(d.base_color_texture, true),
            normal_texture: _decode(d.normal_texture, false),
            metallic_roughness_texture: _decode(d.metallic_roughness_texture, false),
            occlusion_texture: _decode(d.occlusion_texture, false),
            emissive_texture: _decode(d.emissive_texture, true),
            normal_scale: d.normal_scale,
            occlusion_strength: d.occlusion_strength,
            alpha_mode: d.alpha_mode,
            alpha_cutoff: d.alpha_cutoff,
            double_sided: d.double_sided,
            clearcoat: d.clearcoat,
            clearcoat_roughness: d.clearcoat_roughness,
            transmission: d.transmission,
            ior: d.ior
        )
    }

    #: The texture handles in shader order: base color, normal, metallic-roughness, occlusion, emissive.
    pub fn texture_handles(self) -> list[int?] {
        return [
            _handle(self.texture),
            _handle(self.normal_texture),
            _handle(self.metallic_roughness_texture),
            _handle(self.occlusion_texture),
            _handle(self.emissive_texture),
        ]
    }

    #: The 35 floats the render primitives take.
    pub fn record(self) -> list[float] {
        let c = self.base_color
        let e = self.emissive
        return [
            c[0],
            c[1],
            c[2],
            c[3],
            e[0],
            e[1],
            e[2],
            self.metallic,
            self.roughness,
            self.point_size,
            self.retro,
            _flag(self.unlit),
            _flag(self.cast_shadows),
            self.normal_scale,
            self.occlusion_strength,
            self.alpha_cutoff,
            float(_alpha_mode(self.alpha_mode)),
            _flag(self.double_sided),
            self.clearcoat,
            self.clearcoat_roughness,
            self.transmission,
            self.ior,
            self.specular,
            self.uv_scale[0],
            self.uv_scale[1],
            self.uv_offset[0],
            self.uv_offset[1],
            self.detail,
            self.translucency,
            self.wind,
            self.fade,
            self.canopy[0],
            self.canopy[1],
            self.canopy[2],
            self.canopy[3],
        ]
    }
}

fn _flag(b: bool) -> float { return if b { 1.0 } else { 0.0 } }

fn _alpha_mode(mode: str) -> int {
    return match mode.lower() {
        "opaque" => 1,
        "mask" => 2,
        "blend" => 3,
        _ => 0,
    }
}

fn _handle(t: Texture?) -> int? {
    if t is null { return null }
    return t.handle
}

fn _decode(raw: bytes?, srgb: bool) -> Texture? {
    if raw is null { return null }
    try {
        return Texture(raw, srgb)
    } catch e: RuntimeError {
        return null
    }
}

#: A point light: inverse-square falloff, cut to zero at `range` meters (0 means unlimited).
pub class PointLight {
    pub var position: vec3
    pub var color: list[float]
    pub var intensity: float
    pub var range: float
    pub var radius: float
    pub var cast_shadows: bool

    #: A light at `position`; `radius` softens its ray-traced shadows in the photoreal modes.
    pub fn init(
        self,
        position: vec3,
        color: list[float] = [1.0, 1.0, 1.0],
        intensity: float = 10.0,
        range: float = 0.0,
        radius: float = 0.05,
        cast_shadows: bool = true
    ) {
        self.position = position
        self.color = color
        self.intensity = intensity
        self.range = range
        self.radius = radius
        self.cast_shadows = cast_shadows
    }

    #: The 16 floats the render primitives take.
    pub fn record(self) -> list[float] {
        let c = self.color
        let i = self.intensity
        return [
            self.position.x,
            self.position.y,
            self.position.z,
            0.0,
            0.0,
            0.0,
            -1.0,
            self.range,
            c[0] * i,
            c[1] * i,
            c[2] * i,
            _flag(self.cast_shadows),
            1.0,
            0.0,
            self.radius,
            0.0,
        ]
    }
}

#: A spot light along `direction` with a full-strength cone of `inner` and a cutoff of `outer` radians.
pub class SpotLight {
    pub var position: vec3
    pub var direction: vec3
    pub var color: list[float]
    pub var intensity: float
    pub var range: float
    pub var inner: float
    pub var outer: float
    pub var radius: float
    pub var cast_shadows: bool

    #: A spot light at `position` pointing along `direction`.
    pub fn init(
        self,
        position: vec3,
        direction: vec3,
        color: list[float] = [1.0, 1.0, 1.0],
        intensity: float = 20.0,
        range: float = 0.0,
        inner: float = 0.3,
        outer: float = 0.5,
        radius: float = 0.05,
        cast_shadows: bool = true
    ) {
        self.position = position
        self.direction = direction
        self.color = color
        self.intensity = intensity
        self.range = range
        self.inner = inner
        self.outer = outer
        self.radius = radius
        self.cast_shadows = cast_shadows
    }

    #: The 16 floats the render primitives take.
    pub fn record(self) -> list[float] {
        let c = self.color
        let i = self.intensity
        let d = self.direction.normalized()
        return [
            self.position.x,
            self.position.y,
            self.position.z,
            1.0,
            d.x,
            d.y,
            d.z,
            self.range,
            c[0] * i,
            c[1] * i,
            c[2] * i,
            _flag(self.cast_shadows),
            math.cos(self.inner),
            math.cos(self.outer),
            self.radius,
            0.0,
        ]
    }
}

#: The sun and the environment: the sun casts cascaded shadows, the environment lights everything from
#: every direction (image-based light) and fills the background. `model` picks the environment (see
#: `SKY_GRADIENT`); the basic renderer always draws the gradient. `intensity` scales the environment,
#: `rotation` turns it about +Z, `sun_radius` is the sun's angular radius (soft shadow size), `blur`
#: (0 to 1) softens the background, `background` scales only what the camera sees directly, and `fog` (per
#: meter at the ground, thinning with height over `fog_height` meters) fades distant geometry into the
#: horizon haze in the photoreal modes. `wind` (x, y, about meters per second) and `gust` drive foliage.
pub class Sky {
    pub var sun_direction: vec3
    pub var sun_color: list[float]
    pub var sun_intensity: float
    pub var zenith: list[float]
    pub var horizon: list[float]
    pub var ground: list[float]
    pub var ambient: float
    pub var shadow_distance: float
    pub var shadow_bias: float
    pub var cascades: int
    pub var model: int
    pub var intensity: float
    pub var rotation: float
    pub var turbidity: float
    pub var sun_radius: float
    pub var blur: float
    pub var background: float
    pub var ground_albedo: list[float]
    pub var fog: float
    pub var fog_height: float
    pub var wind: list[float]
    pub var gust: float
    pub var map: Texture?

    #: A clear day: sun from the south-west, 45 degrees up.
    pub fn init(self) {
        self.sun_direction = vec3(-0.45, -0.35, -0.82)
        self.sun_color = [1.0, 0.96, 0.9]
        self.sun_intensity = 3.0
        self.zenith = [0.12, 0.3, 0.72]
        self.horizon = [0.55, 0.65, 0.8]
        self.ground = [0.2, 0.18, 0.16]
        self.ambient = 0.5
        self.shadow_distance = 60.0
        self.shadow_bias = 0.0005
        self.cascades = 3
        self.model = SKY_GRADIENT
        self.intensity = 1.0
        self.rotation = 0.0
        self.turbidity = 2.0
        self.sun_radius = 0.0047
        self.blur = 0.0
        self.background = 1.0
        self.ground_albedo = [0.2, 0.2, 0.18]
        self.fog = 0.0
        self.fog_height = 80.0
        self.wind = [0.0, 0.0]
        self.gust = 0.5
        self.map = null
    }

    #: Place the sun `elevation` radians above the horizon at `azimuth` radians from +X toward +Y.
    pub fn set_sun(self, elevation: float, azimuth: float) -> void {
        let c = math.cos(elevation)
        self.sun_direction = vec3(
            -c * math.cos(azimuth),
            -c * math.sin(azimuth),
            -math.sin(elevation)
        )
    }

    #: Light the scene with `env`, using its clipped sun (scaled by `sun_scale`) as the shadow-casting sun.
    pub fn use_map(self, env: EnvironmentMap, sun_scale: float = 1.0) -> void {
        self.model = SKY_MAP
        self.map = env.texture
        if env.has_sun() {
            self.sun_direction = env.sun_direction
            let e = env.sun_irradiance
            self.sun_color = [1.0, 1.0, 1.0]
            let s = (e[0] + e[1] + e[2]) / 3.0
            self.sun_color = [e[0] / s, e[1] / s, e[2] / s]
            self.sun_intensity = s * sun_scale
        } else {
            self.sun_intensity = 0.0
        }
    }

    #: The 34 floats the render primitives take.
    pub fn record(self) -> list[float] {
        let d = self.sun_direction
        let i = self.sun_intensity
        let c = self.sun_color
        var out = [d.x, d.y, d.z, c[0] * i, c[1] * i, c[2] * i]
        out.extend(self.zenith)
        out.extend(self.horizon)
        out.extend(self.ground)
        out.extend([self.ambient, self.shadow_distance, self.shadow_bias, float(self.cascades)])
        out.extend(
            [float(self.model), self.intensity, self.rotation, self.turbidity, self.sun_radius]
        )
        out.extend([self.blur, self.background])
        out.extend(self.ground_albedo)
        out.push(self.fog)
        out.extend([self.wind[0], self.wind[1], self.gust, self.fog_height])
        return out
    }
}

#: One drawable in a `Scene`.
pub class Node {
    pub let scene: int
    pub let index: int
    pub var material: Material

    #: Wrap node `index` of scene handle `scene`.
    pub fn init(self, scene: int, index: int, material: Material) {
        self.scene = scene
        self.index = index
        self.material = material
    }

    #: Place the node at `pose`, scaled per axis by `scale`.
    pub fn set_pose(self, pose: transform, scale: vec3 = vec3(1.0, 1.0, 1.0)) -> void {
        var m = pose16(pose)
        for r in 0..3 {
            m[r * 4] *= scale.x
            m[r * 4 + 1] *= scale.y
            m[r * 4 + 2] *= scale.z
        }
        __prim__.render_node_matrix(self.scene, self.index, m)
    }

    #: Place the node by a row-major 4x4 (16 floats).
    pub fn set_matrix(self, m: list[float]) -> void {
        __prim__.render_node_matrix(self.scene, self.index, m)
    }

    #: Replace the node's material.
    pub fn set_material(self, m: Material) -> void {
        self.material = m
        __prim__.render_node_material(self.scene, self.index, m.record(), m.texture_handles())
    }

    #: Show or hide the node in every view and sensor.
    pub fn set_visible(self, visible: bool) -> void {
        __prim__.render_node_visible(self.scene, self.index, visible)
    }

    #: The ids segmentation reports: `instance` (or `instance + k` for instance `k` when
    #: `per_instance`) and `cls`. The default instance id is the node index plus one.
    pub fn set_ids(self, instance: int, cls: int = 0, per_instance: bool = false) -> void {
        __prim__.render_node_ids(self.scene, self.index, instance, cls, per_instance)
    }

    #: Draw this node once per world in `BatchCamera` renders, posed by body `body` of each world: its own
    #: transform becomes the body-to-node offset. With `random_texture` a randomized render gives it one of the
    #: randomization's textures per world. `body` < 0 makes it shared again.
    pub fn bind_body(self, body: int, random_texture: bool = false) -> void {
        __prim__.render_node_body(self.scene, self.index, body, random_texture)
    }

    #: Remove the node from the scene.
    pub fn remove(self) -> void { __prim__.render_node_remove(self.scene, self.index) }
}

#: Everything a renderer or sensor draws: nodes, lights and the sky.
#:
#: ```
#: from std.render.shapes import box
#: if is_available() {
#:     let scene = Scene()
#:     scene.add_mesh(box(1.0, 1.0, 1.0))
#:     scene.free()
#: }
#: ```
pub class Scene {
    pub let handle: int
    pub var sky: Sky
    pub var nodes: list[Node]
    var _lights: list[any]
    var _instances: list[array[any]]

    #: An empty scene with the default `Sky`.
    pub fn init(self) {
        self.handle = __prim__.render_scene_new()
        self.sky = Sky()
        self.nodes = []
        self._lights = []
        self._instances = []
        self.update_sky()
    }

    #: Set the scene clock in seconds (animates wind); cheaper than `update_sky`.
    pub fn set_time(self, seconds: float) -> void {
        __prim__.render_scene_time(self.handle, seconds)
    }

    #: Send `sky` to the GPU after changing its fields.
    pub fn update_sky(self) -> void {
        let m = self.sky.map
        let h = if m is not null and self.sky.model == SKY_MAP { m.handle } else { null }
        __prim__.render_scene_env(self.handle, self.sky.record(), h)
    }

    fn _node(self, mesh: int?, material: Material) -> Node {
        let index = __prim__.render_node_add(self.handle, mesh)
        let n = Node(self.handle, index, material)
        n.set_material(material)
        self.nodes.push(n)
        return n
    }

    #: Add an uploaded mesh at `pose`.
    pub fn add(
        self,
        mesh: Mesh,
        material: Material = Material(),
        pose: transform = transform(),
        scale: vec3 = vec3(1.0, 1.0, 1.0)
    ) -> Node {
        var m = material
        if mesh.primitive != 0 and not material.unlit {
            m = Material(material.base_color, unlit: true, cast_shadows: false)
        }
        let n = self._node(mesh.handle, m)
        n.set_pose(pose, scale)
        return n
    }

    #: Upload `data` and add it at `pose`.
    pub fn add_mesh(
        self,
        data: MeshData,
        material: Material = Material(),
        pose: transform = transform(),
        scale: vec3 = vec3(1.0, 1.0, 1.0)
    ) -> Node {
        return self.add(Mesh(data), material, pose, scale)
    }

    #: Add every part of a loaded model at `pose`, turning a Y-up file to Z-up and scaling by `scale`.
    pub fn add_model(
        self,
        model: ModelData,
        pose: transform = transform(),
        scale: float = 1.0
    ) -> list[Node] {
        var root = pose16(pose)
        for r in 0..3 {
            for c in 0..3 { root[r * 4 + c] *= scale }
        }
        if model.y_up {
            root = mul16(
                root,
                [
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    -1.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ]
            )
        }
        var sources: list[MeshData] = []
        var meshes: list[Mesh] = []
        var out: list[Node] = []
        for part in model.parts {
            var at = -1
            for (k, src) in sources.enumerate() {
                if src is part.mesh { at = k }
            }
            if at < 0 {
                sources.push(part.mesh)
                meshes.push(Mesh(part.mesh))
                at = meshes.len() - 1
            }
            let n = self._node(meshes[at].handle, Material.from_data(part.material))
            n.set_matrix(mul16(root, part.matrix))
            out.push(n)
        }
        return out
    }

    #: Draw `mesh` once per element of `instances`, an `array` of `mat44` or `transform` (read in
    #: place every frame); `colors`, an `array` of `vec4`, tints each instance.
    pub fn add_instances(
        self,
        mesh: Mesh,
        instances: array[any],
        material: Material = Material(),
        colors: array[any]? = null
    ) -> Node {
        let fmt = if instances.elem.name == "mat44" {
            INSTANCE_MAT44
        } elif instances.elem.name == "transform" {
            INSTANCE_TRANSFORM
        } else {
            0
        }
        if fmt == 0 { throw TypeError("instances must be an array of mat44 or transform") }
        let n = self._node(mesh.handle, material)
        let cs = if colors is not null { colors._storage() } else { null }
        __prim__.render_node_instances(
            self.handle,
            n.index,
            instances._storage(),
            instances.len(),
            fmt,
            cs
        )
        self._instances.push(instances)
        return n
    }

    #: Wait for kernel launches still writing instance arrays; the lidar reads them on the CPU.
    pub fn sync_instances(self) -> void {
        for a in self._instances { a.sync() }
    }

    #: Point the instanced node `n` at the first `count` elements of its arrays (after the arrays change length).
    pub fn set_instance_count(
        self,
        n: Node,
        instances: array[any],
        count: int,
        colors: array[any]? = null
    ) -> void {
        let fmt = if instances.elem.name == "mat44" { INSTANCE_MAT44 } else { INSTANCE_TRANSFORM }
        let cs = if colors is not null { colors._storage() } else { null }
        __prim__.render_node_instances(self.handle, n.index, instances._storage(), count, fmt, cs)
    }

    #: Draw a point cloud straight from a GPU `array` of `vec3`/`vec4` (or `F32` with `stride` floats
    #: per point), optionally colored by an `array` of `vec4`.
    pub fn add_points(
        self,
        points: array[any],
        material: Material = Material([1.0, 1.0, 1.0, 1.0], unlit: true),
        colors: array[any]? = null,
        stride: int = 0
    ) -> Node {
        let n = self._node(null, material)
        self.set_points(n, points, colors, stride)
        return n
    }

    #: Point `n` at new point and color arrays.
    pub fn set_points(
        self,
        n: Node,
        points: array[any],
        colors: array[any]? = null,
        stride: int = 0
    ) -> void {
        let s = if stride > 0 { stride } else { points.elem.stride }
        let count = points.len() * points.elem.stride // s
        let cs = if colors is not null { colors._storage() } else { null }
        let cstride = if colors is not null { colors.elem.stride } else { 0 }
        __prim__.render_node_points(
            self.handle,
            n.index,
            points._storage(),
            count,
            max(s, 3),
            cs,
            cstride
        )
    }

    #: Add a light; returns its index for `set_light`.
    pub fn add_light(self, light: any) -> int {
        self._lights.push(light)
        self._push_lights()
        return self._lights.len() - 1
    }

    #: Replace light `index`.
    pub fn set_light(self, index: int, light: any) -> void {
        self._lights[index] = light
        self._push_lights()
    }

    fn _push_lights(self) -> void {
        var flat: list[float] = []
        for l in self._lights { flat.extend(l.record()) }
        __prim__.render_scene_lights(self.handle, flat)
    }

    #: Release the scene.
    pub fn free(self) -> void { __prim__.render_scene_free(self.handle) }
}
