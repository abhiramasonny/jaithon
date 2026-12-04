#: Batched worlds for rendering and learning: thousands of independent envs stepped by one kernel launch, their body
#: poses in one GPU array the renderer reads in place, a static table of what each body draws, camera mounts, a
#: completion fence and seeded per-world resets.
#:
#: Conventions: poses are world-major (`poses[w * nbody + b]`), body to env frame, meters, Z up; env `w` sits at
#: `origins[w]` in the shared frame (poses do not include it). Body `b` of the table is model body `b + 1`.
from std.gpu import GPU, F32, U32, Launch, array, launch
from std.linalg import transform, quat, vec3, float32, u32
from std.render.data import MeshData
from .batch_kernels import x500_step, x500_reset, W_SIZE
from .phys.multibody import Model, GEOM_MESH
from .phys.sdf import load_sdf
from .scene_sync import render_geoms
import .physics as physics
import .px4 as px4
import .x500 as x500

#: Semantic classes the tables use.
pub const CLASS_BACKGROUND: int = 0
pub const CLASS_DRONE: int = 1
pub const CLASS_ROTOR: int = 2

fn _tf(pos: list[float], q: list[float]) -> transform {
    return transform(quat(q[1], q[2], q[3], q[0]), vec3(pos[0], pos[1], pos[2]))
}

#: What each body of one robot type draws, shared by every world: per drawn geom its body (table index), local
#: transform (body to geom), type and size, mesh (an index for `mesh_data`, or -1 for a primitive), color and
#: semantic class.
pub class BodyTable {
    pub let model: Model
    pub let nbody: int
    pub let body_names: list[str]
    pub let geom_body: list[int]
    pub let geom_local: list[transform]
    pub let geom_type: list[int]
    pub let geom_size: list[list[float]]
    pub let geom_mesh: list[int]
    pub let geom_rgba: list[list[float]]
    pub let geom_class: list[int]

    #: The table of `m`'s drawn geoms, classes from `class_of(body name)`.
    pub fn init(self, m: Model, class_of: fn(str) -> int) {
        self.model = m
        self.nbody = m.nbody - 1
        self.body_names = m.body_names[1:]
        self.geom_body = []
        self.geom_local = []
        self.geom_type = []
        self.geom_size = []
        self.geom_mesh = []
        self.geom_rgba = []
        self.geom_class = []
        for g in render_geoms(m) {
            let b = m.geom_bodyid[g]
            if b == 0 { continue }
            self.geom_body.push(b - 1)
            self.geom_local.push(_tf(m.geom_pos[3 * g:3 * g + 3], m.geom_quat[4 * g:4 * g + 4]))
            self.geom_type.push(m.geom_type[g])
            self.geom_size.push(m.geom_size[3 * g:3 * g + 3])
            self.geom_mesh.push(if m.geom_type[g] == GEOM_MESH { m.geom_dataid[g] } else { -1 })
            self.geom_rgba.push(m.geom_rgba[4 * g:4 * g + 4])
            self.geom_class.push(class_of(m.body_names[b]))
        }
    }

    #: Triangles of mesh `id` in its geom's frame (normals left for the renderer to compute).
    pub fn mesh_data(self, id: int) -> MeshData {
        let m = self.model
        let v = m.mesh_vert[3 * m.mesh_vertadr[id]:3 * (m.mesh_vertadr[id] + m.mesh_vertnum[id])]
        let f = m.mesh_face[3 * m.mesh_faceadr[id]:3 * (m.mesh_faceadr[id] + m.mesh_facenum[id])]
        return MeshData(v, f)
    }
}

#: A camera or lidar on a body: `local` is body to sensor (x forward, z up, as gz mounts sensors); `hfov` radians.
pub class CameraMount {
    pub let name: str
    pub let body: int
    pub let local: transform
    pub let width: int
    pub let height: int
    pub let hfov: float
    pub let near: float
    pub let far: float
    pub let kind: str

    pub fn init(
        self,
        name: str,
        body: int,
        local: transform,
        width: int,
        height: int,
        hfov: float,
        near: float,
        far: float,
        kind: str
    ) {
        self.name = name
        self.body = body
        self.local = local
        self.width = width
        self.height = height
        self.hfov = hfov
        self.near = near
        self.far = far
        self.kind = kind
    }
}

fn _x500_class(name: str) -> int {
    return if name.starts_with("rotor") { CLASS_ROTOR } else { CLASS_DRONE }
}

#: `nworld` x500s (PX4's SDF, base and four spinning rotors) on flat ground, stepped with `physics.step` in float32.
#: Write rotor speed commands (rad/s) into `cmd[4 * w + i]`; `step` queues a launch and returns it as the fence the
#: renderer waits on (or reads `poses`, which waits by itself).
pub class X500Batch {
    pub let nworld: int
    pub let nbody: int
    pub let device: int
    pub let table: BodyTable
    pub let cameras: list[CameraMount]
    #: Body poses, `nworld * nbody` (`poses[w * nbody + b]`), env frame.
    pub let poses: array[transform]
    #: Env origins in the shared frame (a grid `spacing` apart by default).
    pub let origins: array[vec3]
    #: Per-world reset seeds; a world reset with the same seed starts the same way.
    pub let seeds: array[u32]
    #: Rotor speed commands, 4 per world.
    pub let cmd: array[float32]
    #: `physics` state vectors, `physics.S_SIZE` per world.
    pub let state: array[float32]
    pub let params: array[float32]
    pub let wparams: array[float32]
    pub let angle: array[float32]
    pub let local: array[float32]
    pub let mask: array[u32]
    pub var yaw_range: float
    pub var xy_range: float
    pub var mass_range: float
    pub var wind_range: float
    pub var last: Launch?
    pub var steps: int

    #: Build the batch; every world starts reset with seed `seed + w` (no randomization unless the ranges are set).
    pub fn init(self, nworld: int, device: int = GPU, spacing: float = 3.0, seed: int = 0) {
        let m = load_sdf(f"{px4.root()}/Tools/simulation/gz/models/x500/model.sdf").build()
        self.nworld = nworld
        self.device = device
        self.table = BodyTable(m, _x500_class)
        self.nbody = self.table.nbody
        let base = m.body_id("base_link") - 1
        let mount = transform(quat(0.0, 0.0, 0.0, 1.0), vec3(0.12, 0.03, 0.242))
        self.cameras = [
            CameraMount("rgb", base, mount, 1920, 1080, 1.204, 0.1, 100.0, "rgb"),
            CameraMount("depth", base, mount, 640, 480, 1.274, 0.1, 19.1, "depth"),
            CameraMount(
                "lidar",
                base,
                transform(quat(0.0, 0.0, 0.0, 1.0), vec3(0.12, 0.0, 0.26)),
                1080,
                1,
                4.712,
                0.1,
                30.0,
                "lidar"
            ),
        ]
        self.poses = array(transform, nworld * self.nbody, device: device)
        self.origins = array(vec3, nworld, device: device)
        self.seeds = array(U32, nworld, device: device)
        self.cmd = array(F32, 4 * nworld, device: device)
        self.state = array(F32, physics.S_SIZE * nworld, device: device)
        self.params = array.of(F32, x500.params(), device: device)
        self.wparams = array(F32, W_SIZE * nworld, device: device)
        self.angle = array(F32, 4 * nworld, device: device)
        self.mask = array(U32, nworld, device: device)
        let loc: list[float] = [0.0] * 40
        for i in 0..4 {
            let b = m.body_id(f"rotor_{i}")
            let j = m.body_jntadr[b]
            for k in 0..3 {
                loc[10 * i + k] = m.body_pos[3 * b + k]
                loc[10 * i + 7 + k] = m.jnt_axis[3 * j + k]
            }
            for k in 0..4 { loc[10 * i + 3 + k] = m.body_quat[4 * b + k] }
        }
        self.local = array.of(F32, loc, device: device)
        let side = max(1, int(float(nworld) ** 0.5 + 0.999999))
        for w in 0..nworld {
            self.origins[w] = vec3(spacing * float(w % side), spacing * float(w // side), 0.0)
            self.seeds[w] = seed + w
        }
        self.yaw_range = 0.0
        self.xy_range = 0.0
        self.mass_range = 0.0
        self.wind_range = 0.0
        self.last = null
        self.steps = 0
        self.reset([w for w in 0..nworld])
        self.step(0)
    }

    #: Queue resets of `worlds` from their current `seeds`; returns the launch.
    pub fn reset(self, worlds: list[int]) -> Launch {
        for w in worlds { self.mask[w] = 1 }
        let l = launch(
            x500_reset,
            dim: self.nworld,
            inputs: [
                self.state,
                self.cmd,
                self.wparams,
                self.angle,
                self.mask,
                self.seeds,
                physics.S_SIZE,
                x500.SPAWN_Z + x500.com_height(),
                x500.IDLE_SPEED,
                self.yaw_range,
                self.xy_range,
                self.mass_range,
                self.wind_range,
            ],
            device: self.device
        )
        self.last = l
        return l
    }

    #: Queue `n` physics steps of every world and the pose write; returns the launch (the step's completion fence).
    pub fn step(self, n: int = 1) -> Launch {
        let l = launch(
            x500_step,
            dim: self.nworld,
            inputs: [
                self.state,
                self.cmd,
                self.params,
                self.wparams,
                self.angle,
                self.local,
                self.poses,
                physics.S_SIZE,
                n,
                x500.com_height(),
            ],
            device: self.device
        )
        self.steps += n
        self.last = l
        return l
    }

    #: Block until every queued launch has finished.
    pub fn wait(self) -> void {
        let l = self.last
        if l is not null { (l ?? (throw RuntimeError("no launch"))).wait() }
    }
}
