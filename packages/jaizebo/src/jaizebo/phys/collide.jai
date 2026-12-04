#: Collision scratch for one world and the interpreted entry to the compiled collision pipeline in `kernels`
#: (broadphase, pair filters, narrowphase and contact parameter mixing).
from .multibody import Model
import .kernels as k

#: Per-world collision scratch: AABBs, the persistent sweep order and candidate pairs.
pub class Collider {
    pub var aabb: list[float]
    pub var order: list[int]
    pub var pairs: list[int]
    pub var pair_cap: int
    pub var nout: list[float]
    pub var npair: int
    pub var bvh_adr: list[int]
    pub var bvh_box: list[float]
    pub var bvh_node: list[int]
    pub var scratch: list[float]
    pub var iscratch: list[int]

    pub fn init(self, m: Model) {
        let (adr, box, node) = k.trimesh_bvh(
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_vert,
            m.mesh_faceadr,
            m.mesh_facenum,
            m.mesh_face
        )
        self.bvh_adr = adr
        self.bvh_box = box
        self.bvh_node = node
        self.scratch = [0.0] * k.SCRATCH_F
        self.iscratch = [0] * k.SCRATCH_I
        let n = max(1, m.ngeom)
        self.aabb = [0.0] * (6 * n)
        self.order = [0] * n
        for i in 0..n { self.order[i] = i }
        self.pair_cap = max(64, 4 * n)
        self.pairs = [0] * (2 * self.pair_cap)
        self.nout = [0.0] * (7 * 50)
        self.npair = 0
    }

    #: Collide the world's current geom poses into `w.con`; returns the contact count or -1 if `w.con` is full.
    pub fn collide(self, w: any) -> int {
        let m: Model = w.model
        if m.col_geoms.len() < 2 { return 0 }
        k.col_aabb(
            m.col_geoms.len(),
            m.col_geoms,
            m.geom_type,
            m.geom_size,
            m.geom_rbound,
            m.geom_lbox,
            m.geom_margin,
            w.geom_xpos,
            w.geom_xmat,
            self.aabb
        )
        loop {
            self.npair = k.sweep_and_prune(
                m.col_geoms.len(),
                self.aabb,
                self.order,
                self.pairs,
                self.pair_cap
            )
            if self.npair >= 0 { break }
            self.pair_cap *= 2
            self.pairs = [0] * (2 * self.pair_cap)
        }
        return k.collide_pairs(
            self.npair,
            self.pairs,
            m.col_geoms,
            w.con_cap,
            m.filterparent,
            m.pair_exclude.len() // 2,
            m.geom_type,
            m.geom_bodyid,
            m.geom_contype,
            m.geom_conaffinity,
            m.geom_condim,
            m.geom_priority,
            m.geom_dataid,
            m.geom_size,
            m.geom_friction,
            m.geom_margin,
            m.geom_gap,
            m.geom_solmix,
            m.geom_solref,
            m.geom_solimp,
            m.geom_rbound,
            m.geom_lbox,
            m.body_parent,
            m.body_weldid,
            m.pair_exclude,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_vert,
            m.mesh_faceadr,
            m.mesh_facenum,
            m.mesh_face,
            w.geom_xpos,
            w.geom_xmat,
            self.nout,
            w.con,
            self.bvh_adr,
            self.bvh_box,
            self.bvh_node,
            self.scratch,
            self.iscratch
        )
    }
}
