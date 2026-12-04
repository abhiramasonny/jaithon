#: Default worlds for demos and the viewer: textured PBR ground, a sky and sun tuned for outdoor light, a landing
#: pad, painted markings and a few props for scale, all render-only (no physics).
import std.math as math
import std.os as os
from std.io import Path, read_bytes
from std.linalg import quat, transform, vec3
from std.render import Material, Mesh, Node, Scene, Texture, box, cone, cylinder, merged, plane, sphere, transformed
from std.render import EnvironmentMap, SKY_PHYSICAL, SURFACE_ASPHALT, SURFACE_CONCRETE, SURFACE_GRASS
from std.render import Terrain, grass, procedural_material, texture_set, translation16
from std.render.data import MeshData, ModelData
from .looks import TextureCache, pad_png, surface_png, terrain
from .scene_sync import visual_model
from .scatter import Scatter, canopy, conifer, decimate_model

#: Render-only surroundings added to a `Scene`.
pub class Environment {
    pub let scene: Scene
    pub var nodes: list[Node]
    pub var assets: str
    pub var terrain: Terrain?
    var _cache: TextureCache

    #: Add a `kind` world ("airfield": asphalt apron in grass with a pad; "lab": concrete hall floor) to `scene`.
    #: Photographed surfaces and props come from a Polyhaven-layout `assets` folder (`textures/<name>/<name>_diff_2k.jpg`,
    #: `models/<name>/<name>_1k.gltf`; default `$JAIZEBO_ASSETS` or `~/Developer/datasets/polyhaven`), with
    #: procedural stand-ins when files are missing.
    pub fn init(
        self,
        scene: Scene,
        kind: str = "airfield",
        pad: bool = true,
        props: bool = true,
        assets: str? = null
    ) {
        self.scene = scene
        self.nodes = []
        self.assets = (assets ?? os.env("JAIZEBO_ASSETS")) ?? f"{os.home_dir()}/Developer/datasets/polyhaven"
        self._cache = TextureCache()
        self.terrain = null
        self._sky(kind)
        if kind == "lab" {
            self._ground("concrete", 3.0, 0.0, 0.0)
            if props { self._lab_props() }
        } else {
            self._ground("grass", 6.0, 0.0, 30.0)
            self._apron()
            if props {
                self._field_props()
                self._ground_cover()
            }
        }
        if pad { self.add_pad(vec3(0.0, 0.0, 0.0), 2.4) }
    }

    fn _sky(self, kind: str) -> void {
        let sky = self.scene.sky
        let hdr = f"{self.assets}/hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr"
        if kind != "lab" and Path(hdr).is_file() {
            sky.use_map(EnvironmentMap(read_bytes(hdr)), 1.8)
            sky.intensity = 0.75
        } else {
            sky.model = SKY_PHYSICAL
            sky.set_sun(0.75, -2.2)
            sky.sun_intensity = 4.0
            sky.sun_color = [1.0, 1.0, 1.0]
            sky.turbidity = 2.2
        }
        sky.sun_radius = 0.0047
        sky.ground_albedo = [0.1, 0.1, 0.06]
        sky.fog = if kind == "lab" { 0.0 } else { VISIBILITY_FOG }
        sky.shadow_distance = 40.0
        sky.cascades = 4
        self.scene.update_sky()
    }

    fn _field(self) -> Material {
        let m = self._surface("aerial_grass_rock", 6.0, SURFACE_GRASS, GROUND_TINT)
        m.detail = 0.13
        return m
    }

    fn _surface(
        self,
        name: str,
        tile: float,
        fallback: int,
        tint: list[float] = [1.0, 1.0, 1.0, 1.0]
    ) -> Material {
        let set = texture_set(f"{self.assets}/textures/{name}", tile)
        let mat = if set is not null {
            set ?? procedural_material(fallback, tile)
        } else {
            procedural_material(fallback, tile)
        }
        mat.base_color = tint
        return mat
    }

    fn _add(self, mesh: Mesh, mat: Material, m: list[float]) -> Node {
        let n = self.scene.add(mesh, mat)
        n.set_matrix(m)
        n.set_ids(0, 0)
        self.nodes.push(n)
        return n
    }

    #: The Polyhaven glTF model `name` from `assets/models`, or null when it is not on disk.
    pub fn asset_model(self, name: str) -> ModelData? {
        for size in ["1k", "2k"] {
            let path = f"{self.assets}/models/{name}/{name}_{size}.gltf"
            if Path(path).is_file() { return visual_model(path) }
        }
        return null
    }

    #: Place model asset `name` at `(x, y)` turned `yaw` radians and scaled by `scale`; false when it is missing.
    pub fn add_asset(
        self,
        name: str,
        x: float,
        y: float,
        yaw: float = 0.0,
        scale: float = 1.0
    ) -> bool {
        return self.asset_nodes(name, x, y, yaw, scale).len() > 0
    }

    #: Like `add_asset`, returning the nodes it added (empty when the asset is missing).
    pub fn asset_nodes(
        self,
        name: str,
        x: float,
        y: float,
        yaw: float = 0.0,
        scale: float = 1.0
    ) -> list[Node] {
        let model = self.asset_model(name)
        if model is null { return [] }
        let half = yaw / 2.0
        let pose = transform(quat(0.0, 0.0, math.sin(half), math.cos(half)), vec3(x, y, 0.0))
        let added = self.scene.add_model(model ?? ModelData(), pose, scale)
        for n in added {
            n.set_ids(0, 0)
            self.nodes.push(n)
        }
        return added
    }

    fn _ground(self, kind: str, tile: float, z: float, hills: float) -> void {
        let mat = if kind == "grass" {
            self._field()
        } else {
            self._surface("concrete_floor_worn_001", tile, SURFACE_CONCRETE)
        }
        if hills > 0.0 {
            let t = Terrain(1600.0, 512, hills, 260.0, 45.0, 200.0, 7, vec3(5.0, 5.0, 0.0))
            self.terrain = t
            let _t = self._add(t.mesh(), mat, translation16(0.0, 0.0, z))
        } else {
            let _n = self._add(Mesh(terrain(tile: 1.0, peak: 0.0)), mat, translation16(0.0, 0.0, z))
        }
    }

    fn _apron(self) -> void {
        let mat = self._surface("asphalt_02", 4.0, SURFACE_ASPHALT, [0.62, 0.62, 0.64, 1.0])
        let _a = self._add(Mesh(plane(36.0, 36.0, 1.0)), mat, translation16(5.0, 5.0, 0.005))
        let paint = Material([0.82, 0.82, 0.78, 1.0], 0.0, 0.6)
        let yellow = Material([0.85, 0.62, 0.05, 1.0], 0.0, 0.6)
        let edge = Mesh(
            merged(
                [
                    transformed(plane(36.0, 0.15, 1.0), translation16(0.0, 17.7, 0.0)),
                    transformed(plane(36.0, 0.15, 1.0), translation16(0.0, -17.7, 0.0)),
                    transformed(plane(0.15, 36.0, 1.0), translation16(17.7, 0.0, 0.0)),
                    transformed(plane(0.15, 36.0, 1.0), translation16(-17.7, 0.0, 0.0)),
                ]
            )
        )
        let _e = self._add(edge, paint, translation16(5.0, 5.0, 0.007))
        var dashes: list[MeshData] = []
        var x = -12.0
        while x < 20.0 {
            dashes.push(transformed(plane(1.6, 0.12, 1.0), translation16(x, 0.0, 0.0)))
            x += 3.0
        }
        let _d = self._add(Mesh(merged(dashes)), yellow, translation16(5.0, -4.0, 0.007))
        let _d2 = self._add(Mesh(merged(dashes)), yellow, translation16(5.0, 14.0, 0.007))
    }

    #: Add a landing pad decal `size` meters square centered at `at`.
    pub fn add_pad(self, at: vec3, size: float) -> Node {
        let tex = Texture(pad_png(512))
        let mat = Material([1.0, 1.0, 1.0, 1.0], 0.0, 0.7, texture: tex)
        return self._add(
            Mesh(plane(size, size, size)),
            mat,
            translation16(at.x, at.y, at.z + 0.009)
        )
    }

    #: Add a traffic cone at `(x, y)`.
    pub fn add_cone(self, x: float, y: float) -> void {
        let orange = Material([0.9, 0.2, 0.02, 1.0], 0.0, 0.45)
        let white = Material([0.9, 0.9, 0.9, 1.0], 0.0, 0.4)
        let black = Material([0.03, 0.03, 0.03, 1.0], 0.0, 0.8)
        let _b = self._add(Mesh(box(0.38, 0.38, 0.03)), black, translation16(x, y, 0.015))
        let _c = self._add(Mesh(cone(0.15, 0.7, 32)), orange, translation16(x, y, 0.03))
        let _w = self._add(Mesh(cylinder(0.088, 0.1, 32)), white, translation16(x, y, 0.38))
    }

    #: Add a wooden crate of side `s` at `(x, y)` turned by `yaw` radians.
    pub fn add_crate(self, x: float, y: float, s: float, yaw: float) -> void {
        let wood = Material([0.45, 0.28, 0.12, 1.0], 0.0, 0.75)
        let m = _yaw16(x, y, s / 2.0, yaw)
        let _n = self._add(Mesh(box(s, s, s)), wood, m)
        let dark = Material([0.25, 0.15, 0.06, 1.0], 0.0, 0.8)
        let _f = self._add(Mesh(box(s * 1.02, s * 0.12, s * 1.02)), dark, m)
    }

    fn _hangar(self, x: float, y: float, w: float, d: float, h: float, yaw: float) -> void {
        let wall = self._surface(
            "box_profile_metal_sheet",
            2.0,
            SURFACE_CONCRETE,
            [0.8, 0.84, 0.88, 1.0]
        )
        let roof = self._surface(
            "corrugated_iron_02",
            2.0,
            SURFACE_CONCRETE,
            [0.85, 0.87, 0.9, 1.0]
        )
        let trim = Material([0.14, 0.15, 0.17, 1.0], 0.5, 0.45)
        let concrete = self._surface("concrete_floor_worn_001", 3.0, SURFACE_CONCRETE)
        fn at(lx: float, ly: float, lz: float) -> list[float] {
            let c = math.cos(yaw)
            let sn = math.sin(yaw)
            return _yaw16(x + c * lx - sn * ly, y + sn * lx + c * ly, lz, yaw)
        }
        let up = _rot_x(math.PI / 2.0)
        for (rz, len, ox, oy) in [
            (0.0, w, 0.0, -d / 2.0),
            (math.PI, w, 0.0, d / 2.0),
            (-math.PI / 2.0, d, -w / 2.0, 0.0),
            (math.PI / 2.0, d, w / 2.0, 0.0),
        ] {
            let face = transformed(transformed(plane(len, h, 1.0), up), _yaw16(0.0, 0.0, 0.0, rz))
            let _f = self._add(Mesh(face), wall, at(ox, oy, h / 2.0))
        }
        let pitch = 0.22
        let half = d / 2.0 / math.cos(pitch) + 0.4
        let rise = d / 4.0 * math.tan(pitch)
        for side in [-1.0, 1.0] {
            let slab = transformed(
                transformed(plane(w + 0.6, half, 1.0), translation16(0.0, 0.0, 0.06)),
                _rot_x(side * pitch)
            )
            let _r = self._add(Mesh(slab), roof, at(0.0, side * d / 4.0, h + rise))
        }
        let gable_h = d / 2.0 * math.tan(pitch)
        for end in [-1.0, 1.0] {
            let tri = MeshData(
                [0.0, -d / 2.0, 0.0, 0.0, d / 2.0, 0.0, 0.0, 0.0, gable_h],
                [0, 1, 2, 0, 2, 1],
                [end, 0.0, 0.0, end, 0.0, 0.0, end, 0.0, 0.0]
            )
            let _g = self._add(Mesh(tri), wall, at(end * w / 2.0, 0.0, h))
        }
        for (cx, cy) in [(-w / 2.0, -d / 2.0), (w / 2.0, -d / 2.0), (-w / 2.0, d / 2.0), (w / 2.0, d / 2.0)] {
            let _c = self._add(Mesh(box(0.22, 0.22, h + 0.05)), trim, at(cx, cy, h / 2.0))
        }
        let _base = self._add(Mesh(box(w + 0.1, d + 0.1, 0.25)), trim, at(0.0, 0.0, 0.12))
        let _slab = self._add(Mesh(plane(w, 6.0, 1.0)), concrete, at(0.0, -d / 2.0 - 3.0, 0.004))
        let doors = max(1, int(w / 8.0))
        for k in 0..doors {
            let lx = -w / 2.0 + (k + 0.5) * w / doors - 2.0
            let c = math.cos(yaw)
            let sn = math.sin(yaw)
            let ly = -d / 2.0 - 0.02
            for n in self.asset_nodes(
                "rollershutter_door",
                x + c * lx - sn * ly,
                y + sn * lx + c * ly,
                yaw,
                2.0
            ) {
                let m = n.material
                m.texture = null
                m.base_color = [0.33, 0.37, 0.4, 1.0]
                m.metallic = 0.55
                m.roughness = 0.42
                n.set_material(m)
            }
        }
    }

    fn _ground_cover(self) -> void {
        let cover = Scatter(self.scene, [-14.5, 24.5, -14.5, 24.5])
        cover.ground = self.terrain
        let t = self.terrain
        if t is not null {
            var holes: list[float] = []
            var gx = -10.5
            while gx < 21.0 {
                var gy = -10.5
                while gy < 21.0 {
                    holes.extend([gx, gy, 6.6])
                    gy += 9.0
                }
                gx += 9.0
            }
            holes.extend([32.0, -26.0, 15.5, -30.0, 30.0, 11.5])
            let g = grass(
                self.scene,
                t ?? Terrain(),
                radius: 70.0,
                near_radius: 25.0,
                exclude: holes,
                center: vec3(5.0, 5.0, 0.0),
                patchiness: 0.6
            )
            g.material.base_color = BLADE_TINT
            g.set_material(g.material)
            self.nodes.push(g)
        }
        let bark = [0.2, 0.15, 0.1]
        let trunk = transformed(cylinder(0.05, 0.5, 10), translation16(0.0, 0.0, 0.25))
        let crown = transformed(canopy(2), translation16(0.0, 0.0, 0.62))
        let pine_trunk = transformed(cylinder(0.035, 0.3, 8), translation16(0.0, 0.0, 0.15))
        let pine = transformed(conifer(4), translation16(0.0, 0.0, 0.2))
        let pine_full = self.asset_model("pine_tree_01")
        let fir_full = self.asset_model("fir_tree_01")
        let pine_model: ModelData? = if pine_full is not null {
            decimate_model(pine_full ?? ModelData(), 0.05)
        } else {
            null
        }
        let fir_model: ModelData? = if fir_full is not null {
            decimate_model(fir_full ?? ModelData(), 0.05)
        } else {
            null
        }
        var real = false
        if pine_model is not null and fir_model is not null {
            real = true
            let _a = cover.add_model(
                pine_model ?? ModelData(),
                14,
                45.0,
                110.0,
                0.9,
                1.3,
                31,
                0.0,
                false
            )
            let _b = cover.add_model(
                fir_model ?? ModelData(),
                14,
                45.0,
                120.0,
                0.9,
                1.4,
                33,
                0.0,
                false
            )
            let _c = cover.add_model(
                fir_model ?? ModelData(),
                22,
                120.0,
                220.0,
                1.0,
                1.5,
                35,
                0.0,
                false
            )
        }
        if real {
            let far_fir = decimate_model(fir_full ?? ModelData(), 0.14)
            let far_pine = decimate_model(pine_full ?? ModelData(), 0.14)
            let _d = cover.add_model(far_fir, 160, 220.0, 460.0, 1.0, 1.6, 37, 0.0, false)
            let _e = cover.add_model(far_pine, 90, 220.0, 460.0, 0.9, 1.4, 39, 0.0, false)
        }
        let bands = if real {
            []
        } else {
            [(85.0, 150.0, 90, 60), (150.0, 260.0, 160, 140), (260.0, 420.0, 220, 220)]
        }
        for (i, band) in bands.enumerate() {
            let (r0, r1, broad, pines) = band
            let f = 0.0
            let salt = 20 + 4 * i
            let _t = cover.add(
                trunk,
                broad,
                r0,
                r1,
                6.0,
                11.0,
                bark,
                0.9,
                0.2,
                0.06,
                -0.02,
                salt,
                true,
                f
            )
            let _c = cover.add(
                crown,
                broad,
                r0,
                r1,
                6.0,
                11.0,
                [0.12, 0.21, 0.07],
                0.85,
                0.3,
                0.06,
                -0.02,
                salt,
                true,
                f
            )
            let _p = cover.add(
                pine_trunk,
                pines,
                r0,
                r1,
                9.0,
                15.0,
                bark,
                0.9,
                0.2,
                0.04,
                -0.02,
                salt + 1,
                true,
                f
            )
            let _q = cover.add(
                pine,
                pines,
                r0,
                r1,
                9.0,
                15.0,
                [0.06, 0.14, 0.08],
                0.85,
                0.25,
                0.04,
                -0.02,
                salt + 1,
                true,
                f
            )
        }
        for n in cover.nodes { self.nodes.push(n) }
    }

    fn _field_props(self) -> void {
        for (x, y) in [(-4.0, -4.0), (4.5, -4.0), (-4.0, 13.0), (14.0, -4.0), (14.0, 14.0), (5.0, 15.5)] {
            self.add_cone(x, y)
        }
        if not self.add_asset("wooden_crate_01", -8.0, 9.0, 0.3) {
            self.add_crate(-8.0, 9.0, 0.9, 0.3)
        }
        if not self.add_asset("wooden_crate_01", -7.0, 9.5, -0.2, 0.9) {
            self.add_crate(-7.1, 9.4, 0.7, -0.2)
        }
        let _b1 = self.add_asset("barrel_03", -6.2, 8.4, 0.0)
        let _b2 = self.add_asset("barrel_03", -6.0, 9.3, 1.0)
        let _b3 = self.add_asset("barrel_03", -8.9, 10.2, 2.0)
        let _u = self.add_asset("utility_box_01", 21.5, -12.0, 1.57)
        for k in 0..6 {
            let _w = self.add_asset("concrete_road_barrier", -16.0 + 1.9 * k, -15.2, 0.0)
        }
        for (x, y) in [(-13.5, -13.5), (23.5, -13.5), (23.5, 23.5), (-13.5, 23.5)] {
            let _l = self.add_asset("street_lamp_01", x, y, 0.785, 1.3)
        }
        let spots = [
            (-19.0, 4.0, 0.4, 1.2),
            (-24.0, -9.0, 1.9, 0.9),
            (30.0, 8.0, 2.5, 1.4),
            (28.0, 21.0, 0.9, 1.0),
            (6.0, 31.0, 3.1, 1.6),
            (-9.0, 33.0, 1.2, 0.8),
            (14.0, -24.0, 2.2, 1.1),
            (-20.0, 26.0, 0.1, 1.3),
            (40.0, -3.0, 1.0, 2.0),
            (-35.0, 12.0, 2.7, 1.7),
        ]
        for (i, spot) in spots.enumerate() {
            let (x, y, yaw, sc) = spot
            let name = if i % 3 == 2 { "rock_moss_set_01" } else { "boulder_01" }
            let _r = self.add_asset(name, x, y, yaw, sc)
        }
        self._hangar(32.0, -26.0, 24.0, 16.0, 9.0, 0.1)
        self._hangar(-30.0, 30.0, 18.0, 12.0, 7.0, -0.4)
    }

    fn _lab_props(self) -> void {
        let wall = Material([0.78, 0.78, 0.76, 1.0], 0.0, 0.85)
        let _b = self._add(Mesh(box(40.0, 0.3, 6.0)), wall, translation16(0.0, 12.0, 3.0))
        let _l = self._add(Mesh(box(0.3, 30.0, 6.0)), wall, translation16(-14.0, -3.0, 3.0))
        self.add_crate(-11.0, 9.5, 1.0, 0.0)
        self.add_crate(-9.8, 9.8, 0.8, 0.2)
        self.add_cone(4.0, 6.0)
        self.add_cone(-6.0, -7.0)
    }
}

#: Linear multipliers on the photographed field albedo and on the grass blades, tuned so sunlit grass reads
#: near sRGB (90, 105, 50) like a real meadow rather than lime.
pub let GROUND_TINT: list[float] = [0.24, 0.4, 0.08, 1.0]
#: See `GROUND_TINT`.
pub let BLADE_TINT: list[float] = [0.21, 0.34, 0.07, 1.0]

#: Fog extinction per meter for about 30 km of visibility (Koschmieder: 3.912 / 30000): a clear day, where only
#: the far hills pick up aerial perspective.
pub const VISIBILITY_FOG: float = 0.00013

fn _rot_x(a: float) -> list[float] {
    let c = math.cos(a)
    let s = math.sin(a)
    return [1.0, 0.0, 0.0, 0.0, 0.0, c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn _yaw16(x: float, y: float, z: float, yaw: float) -> list[float] {
    let c = math.cos(yaw)
    let s = math.sin(yaw)
    return [c, -s, 0.0, x, s, c, 0.0, y, 0.0, 0.0, 1.0, z, 0.0, 0.0, 0.0, 1.0]
}
