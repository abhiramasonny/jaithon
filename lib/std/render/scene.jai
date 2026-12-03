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

    #: Upload `data`, filling missing normals first.
    pub fn init(self, data: MeshData) {
        data.ensure_normals()
        self.handle = __prim__.render_mesh_new(
            data.positions,
            data.normals,
            data.uvs,
            data.indices,
            data.primitive
        )
        self.triangle_count = data.triangle_count()
        self.primitive = data.primitive
    }

    #: Release the GPU buffers; nodes already using the mesh keep it alive.
    pub fn free(self) -> void { __prim__.render_mesh_free(self.handle) }
}

#: An sRGB color texture decoded from PNG or JPEG bytes.
pub class Texture {
    pub let handle: int

    #: Decode `data` (a PNG or JPEG file's bytes) into a mipmapped texture.
    pub fn init(self, data: bytes) { self.handle = __prim__.render_texture_new(data) }

    #: Release the texture.
    pub fn free(self) -> void { __prim__.render_texture_free(self.handle) }
}

#: Surface parameters: glTF metallic-roughness plus flags for unlit markers, shadow casting,
#: lidar return strength (`retro`) and point size in pixels.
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
        point_size: float = 3.0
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
    }

    #: The material a loader produced, with its texture decoded.
    pub static fn from_data(d: MaterialData) -> Material {
        var tex: Texture? = null
        let raw = d.base_color_texture
        if raw is not null {
            try {
                tex = Texture(raw)
            } catch e: RuntimeError {
                tex = null
            }
        }
        return Material(d.base_color, d.metallic, d.roughness, d.emissive, tex)
    }

    #: The 13 floats the render primitives take.
    pub fn record(self) -> list[float] {
        let c = self.base_color
        let e = self.emissive
        return [c[0], c[1], c[2], c[3], e[0], e[1], e[2], self.metallic, self.roughness, self.point_size, self.retro, if self.unlit {
            1.0
        } else {
            0.0
        }, if self.cast_shadows {
            1.0
        } else {
            0.0
        }]
    }
}

#: A point light: inverse-square falloff, cut to zero at `range` meters (0 means unlimited).
pub class PointLight {
    pub var position: vec3
    pub var color: list[float]
    pub var intensity: float
    pub var range: float

    #: A light at `position`.
    pub fn init(
        self,
        position: vec3,
        color: list[float] = [1.0, 1.0, 1.0],
        intensity: float = 10.0,
        range: float = 0.0
    ) {
        self.position = position
        self.color = color
        self.intensity = intensity
        self.range = range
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
            0.0,
            1.0,
            0.0,
            0.0,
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

    #: A spot light at `position` pointing along `direction`.
    pub fn init(
        self,
        position: vec3,
        direction: vec3,
        color: list[float] = [1.0, 1.0, 1.0],
        intensity: float = 20.0,
        range: float = 0.0,
        inner: float = 0.3,
        outer: float = 0.5
    ) {
        self.position = position
        self.direction = direction
        self.color = color
        self.intensity = intensity
        self.range = range
        self.inner = inner
        self.outer = outer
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
            0.0,
            math.cos(self.inner),
            math.cos(self.outer),
            0.0,
            0.0,
        ]
    }
}

#: The sun and a procedural sky: the sun casts cascaded shadows, the sky lights everything from
#: every direction (image-based ambient) and fills the background.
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
    }

    #: The 19 floats the render primitives take.
    pub fn record(self) -> list[float] {
        let d = self.sun_direction
        let i = self.sun_intensity
        let c = self.sun_color
        var out = [d.x, d.y, d.z, c[0] * i, c[1] * i, c[2] * i]
        out.extend(self.zenith)
        out.extend(self.horizon)
        out.extend(self.ground)
        out.extend([self.ambient, self.shadow_distance, self.shadow_bias, float(self.cascades)])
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
        let tex = m.texture
        let th = if tex is not null { tex.handle } else { null }
        __prim__.render_node_material(self.scene, self.index, m.record(), th)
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

    #: Send `sky` to the GPU after changing its fields.
    pub fn update_sky(self) -> void { __prim__.render_scene_env(self.handle, self.sky.record()) }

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
