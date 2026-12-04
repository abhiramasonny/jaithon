#: Default worlds for demos and the viewer: textured PBR ground, a sky and sun tuned for outdoor light, a landing
#: pad, painted markings and a few props for scale, all render-only (no physics).
import std.math as math
from std.linalg import vec3
from std.render import Material, Mesh, Node, Scene, Texture, box, cone, cylinder, merged, plane, sphere, transformed
from std.render import translation16
from std.render.data import MeshData
from .looks import pad_png, surface_png, terrain
from .scatter import Scatter, canopy, conifer, grass_tuft, rock

#: Render-only surroundings added to a `Scene`.
pub class Environment {
    pub let scene: Scene
    pub var nodes: list[Node]

    #: Add a `kind` world ("airfield": asphalt apron in grass with a pad; "lab": concrete hall floor) to `scene`.
    pub fn init(self, scene: Scene, kind: str = "airfield", pad: bool = true, props: bool = true) {
        self.scene = scene
        self.nodes = []
        self._sky(kind)
        if kind == "lab" {
            self._ground("concrete", 3.0, 0.82, 0.0, 0.0)
            if props { self._lab_props() }
        } else {
            self._ground("grass", 4.0, 0.95, -0.03, 32.0)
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
        sky.sun_direction = vec3(-0.55, 0.42, -0.72).normalized()
        sky.sun_color = [1.0, 0.95, 0.86]
        sky.sun_intensity = 3.4
        sky.zenith = [0.16, 0.34, 0.68]
        sky.horizon = [0.66, 0.74, 0.84]
        sky.ground = [0.22, 0.24, 0.2]
        sky.ambient = if kind == "lab" { 0.55 } else { 0.42 }
        sky.shadow_distance = 40.0
        sky.cascades = 4
        self.scene.update_sky()
    }

    fn _add(self, mesh: Mesh, mat: Material, m: list[float]) -> Node {
        let n = self.scene.add(mesh, mat)
        n.set_matrix(m)
        n.set_ids(0, 0)
        self.nodes.push(n)
        return n
    }

    fn _ground(self, kind: str, tile: float, rough: float, z: float, hills: float) -> void {
        let tex = Texture(surface_png(kind, 512, 7))
        let rings = [0.0, 70.0, 150.0, 260.0, 400.0, 1e9]
        for i in 0..rings.len() - 1 {
            let mid = if i == rings.len() - 2 { 600.0 } else { (rings[i] + rings[i + 1]) / 2.0 }
            let f = if hills > 0.0 { fog_amount(mid) } else { 0.0 }
            let h = self.scene.sky.horizon
            let mat = Material(
                [1.0 - f, 1.0 - f, 1.0 - f, 1.0],
                0.0,
                rough,
                [h[0] * f, h[1] * f, h[2] * f],
                texture: tex
            )
            let mesh = terrain(tile: tile, peak: hills, r_in: rings[i], r_out: rings[i + 1])
            let _n = self._add(Mesh(mesh), mat, translation16(0.0, 0.0, z))
        }
    }

    fn _apron(self) -> void {
        let tex = Texture(surface_png("asphalt", 512, 3))
        let mat = Material([1.0, 1.0, 1.0, 1.0], 0.0, 0.8, texture: tex)
        let _a = self._add(Mesh(plane(36.0, 36.0, 3.0)), mat, translation16(5.0, 5.0, 0.0))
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
        let _e = self._add(edge, paint, translation16(5.0, 5.0, 0.002))
        var dashes: list[MeshData] = []
        var x = -12.0
        while x < 20.0 {
            dashes.push(transformed(plane(1.6, 0.12, 1.0), translation16(x, 0.0, 0.0)))
            x += 3.0
        }
        let _d = self._add(Mesh(merged(dashes)), yellow, translation16(5.0, -4.0, 0.002))
        let _d2 = self._add(Mesh(merged(dashes)), yellow, translation16(5.0, 14.0, 0.002))
    }

    #: Add a landing pad decal `size` meters square centered at `at`.
    pub fn add_pad(self, at: vec3, size: float) -> Node {
        let tex = Texture(pad_png(512))
        let mat = Material([1.0, 1.0, 1.0, 1.0], 0.0, 0.7, texture: tex)
        return self._add(
            Mesh(plane(size, size, size)),
            mat,
            translation16(at.x, at.y, at.z + 0.003)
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
        let siding = Texture(surface_png("siding", 256, 5))
        let wall = Material([0.75, 0.77, 0.8, 1.0], 0.55, 0.42, texture: siding)
        let roof = Material([0.32, 0.34, 0.37, 1.0], 0.7, 0.4)
        let door = Material([0.12, 0.14, 0.16, 1.0], 0.3, 0.5)
        let _w = self._add(Mesh(box(w, d, h)), wall, _yaw16(x, y, h / 2.0, yaw))
        let _r = self._add(Mesh(box(w * 1.04, d * 1.04, 0.3)), roof, _yaw16(x, y, h + 0.15, yaw))
        let ox = -w / 2.0 - 0.03
        let _d = self._add(
            Mesh(box(0.05, d * 0.7, h * 0.75)),
            door,
            _yaw16(x + math.cos(yaw) * ox, y + math.sin(yaw) * ox, h * 0.375, yaw)
        )
    }

    fn _ground_cover(self) -> void {
        let cover = Scatter(self.scene, [-14.5, 24.5, -14.5, 24.5])
        let grass = [0.2, 0.3, 0.09]
        let _a = cover.add(
            grass_tuft(9, 3),
            45000,
            13.0,
            45.0,
            0.12,
            0.3,
            grass,
            0.85,
            0.3,
            0.3,
            -0.03,
            1,
            false
        )
        let _b = cover.add(
            grass_tuft(7, 5),
            30000,
            40.0,
            110.0,
            0.25,
            0.5,
            grass,
            0.85,
            0.3,
            0.3,
            -0.03,
            2,
            false
        )
        let _r = cover.add(
            rock(1),
            260,
            15.0,
            160.0,
            0.15,
            0.8,
            [0.36, 0.34, 0.31],
            0.8,
            0.25,
            0.6,
            -0.1,
            3
        )
        let _r2 = cover.add(
            rock(5),
            120,
            30.0,
            220.0,
            0.5,
            1.6,
            [0.4, 0.38, 0.34],
            0.8,
            0.25,
            0.6,
            -0.15,
            4
        )
        let bark = [0.2, 0.15, 0.1]
        cover.haze = self.scene.sky.horizon
        let trunk = transformed(cylinder(0.05, 0.5, 10), translation16(0.0, 0.0, 0.25))
        let crown = transformed(canopy(2), translation16(0.0, 0.0, 0.62))
        let pine_trunk = transformed(cylinder(0.035, 0.3, 8), translation16(0.0, 0.0, 0.15))
        let pine = transformed(conifer(4), translation16(0.0, 0.0, 0.2))
        let bands = [(85.0, 150.0, 90, 60), (150.0, 260.0, 160, 140), (260.0, 420.0, 220, 220)]
        for (i, band) in bands.enumerate() {
            let (r0, r1, broad, pines) = band
            let f = fog_amount((r0 + r1) / 2.0)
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
        self.add_crate(-8.0, 9.0, 0.9, 0.3)
        self.add_crate(-7.1, 9.4, 0.7, -0.2)
        self.add_crate(-7.6, 9.1, 0.6, 0.9)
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

#: The aerial-perspective blend toward the horizon color at `distance` meters.
pub fn fog_amount(distance: float, scale: float = 1000.0) -> float {
    return 1.0 - math.exp(-distance / scale)
}

fn _yaw16(x: float, y: float, z: float, yaw: float) -> list[float] {
    let c = math.cos(yaw)
    let s = math.sin(yaw)
    return [c, -s, 0.0, x, s, c, 0.0, y, 0.0, 0.0, 1.0, z, 0.0, 0.0, 0.0, 1.0]
}
