#: `World`: a built `Model` plus its state and scratch, stepped deterministically at a fixed step. Each step runs
#: kinematics, collision, constraint rows, smooth dynamics (ABA when nothing is in contact, CRBA and LDL otherwise), Newton and the integrator.
import std.math as math
from .multibody import Model, Builder
from .multibody import EQ_CONNECT, EQ_WELD, EQ_FLOATS, TEN_FLOATS
import .kernels as k
from .collide import Collider

#: Simulation state of one model. Every array is unboxed; read or write `qpos`, `qvel`, `ctrl`, `qfrc_applied` freely.
pub class World {
    pub var model: Model
    pub var time: float
    pub var steps: int
    pub var qpos: list[float]
    pub var qvel: list[float]
    pub var qacc: list[float]
    pub var qacc_warm: list[float]
    pub var ctrl: list[float]
    pub var qfrc_applied: list[float]
    #: External wrench per body, force then torque (world frame) at the body's center of mass, as MuJoCo's xfrc_applied.
    pub var xfrc_applied: list[float]
    #: Velocity servos per dof, solved with the contacts: drive `qvel[d]` to `servo_vel[d]` with at most `servo_force[d]`
    #: (0 turns the servo off), the stiffness set by `servo_solref` (time constant, damping ratio) and `servo_solimp`
    #: (MuJoCo solimp: an impedance near 1 leaves less speed error against opposing forces).
    pub var servo_force: list[float]
    pub var servo_vel: list[float]
    pub var servo_solref: list[float]
    pub var servo_solimp: list[float]
    pub var eq_active0: list[int]
    pub var xpos: list[float]
    pub var xquat: list[float]
    pub var xmat: list[float]
    pub var xipos: list[float]
    pub var ximat: list[float]
    pub var xanchor: list[float]
    pub var xaxis: list[float]
    pub var geom_xpos: list[float]
    pub var geom_xmat: list[float]
    pub var subtree_com: list[float]
    pub var cinert: list[float]
    pub var cdof: list[float]
    pub var cdof_dot: list[float]
    pub var cvel: list[float]
    pub var cacc: list[float]
    pub var cfrc: list[float]
    pub var crb: list[float]
    pub var M: list[float]
    pub var L: list[float]
    pub var Dinv: list[float]
    pub var H: list[float]
    pub var zero_nv: list[float]
    pub var extra: list[float]
    pub var qfrc_bias: list[float]
    pub var qfrc_passive: list[float]
    pub var qfrc_actuator: list[float]
    pub var actuator_force: list[float]
    pub var qfrc_smooth: list[float]
    pub var qacc_smooth: list[float]
    pub var qfrc_constraint: list[float]
    pub var tmp_nv: list[float]
    pub var aba_ia: list[float]
    pub var aba_pa: list[float]
    pub var aba_u: list[float]
    pub var aba_d: list[float]
    pub var aba_acc: list[float]
    pub var ncon: int
    pub var con_cap: int
    pub var con: list[float]
    pub var con_efc: list[int]
    pub var col: Collider
    pub var nefc: int
    pub var efc_cap: int
    pub var efc_type: list[int]
    pub var efc_id: list[int]
    pub var efc_nnz: list[int]
    pub var efc_ind: list[int]
    pub var efc_J: list[float]
    pub var efc_D: list[float]
    pub var efc_aref: list[float]
    pub var efc_floss: list[float]
    pub var efc_mu: list[float]
    pub var efc_force: list[float]
    pub var efc_state: list[int]
    pub var efc_jaref: list[float]
    pub var efc_jv: list[float]
    pub var chain: list[int]
    pub var jac: list[float]
    pub var ma: list[float]
    pub var grad: list[float]
    pub var search: list[float]
    pub var mv: list[float]
    pub var hc: list[float]
    pub var rk: list[float]
    pub var site_xpos: list[float]
    pub var site_xmat: list[float]
    pub var site_xquat: list[float]
    #: Tendon lengths, velocities and Jacobian rows (see `kernels.tendon_kin`).
    pub var ten_state: list[float]
    pub var efc_quad: list[float]
    pub var hfirst: list[int]
    pub var solver_iters: int
    pub var max_solver_iters: int
    pub var use_aba: bool
    pub var opt_gravity: list[float]
    pub var stats: list[int]

    pub fn init(self, model: Model) {
        self.model = model
        let nb = model.nbody
        let nv = model.nv
        let nq = model.nq
        self.time = 0.0
        self.steps = 0
        self.qpos = [0.0] * nq
        for k in 0..nq { self.qpos[k] = model.qpos0[k] }
        self.qvel = [0.0] * nv
        self.qacc = [0.0] * nv
        self.qacc_warm = [0.0] * nv
        self.ctrl = [0.0] * model.nu
        self.qfrc_applied = [0.0] * nv
        self.xfrc_applied = [0.0] * (6 * nb)
        self.eq_active0 = [model.eq_int[5 * e + 3] for e in 0..model.neq]
        self.servo_force = [0.0] * max(1, nv)
        self.servo_vel = [0.0] * max(1, nv)
        self.servo_solref = [2.0 * model.opt[0], 1.0]
        self.servo_solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
        self.xpos = [0.0] * (3 * nb)
        self.xquat = [0.0] * (4 * nb)
        self.xmat = [0.0] * (9 * nb)
        self.xipos = [0.0] * (3 * nb)
        self.ximat = [0.0] * (9 * nb)
        self.xanchor = [0.0] * (3 * max(1, model.njnt))
        self.xaxis = [0.0] * (3 * max(1, model.njnt))
        self.geom_xpos = [0.0] * (3 * max(1, model.ngeom))
        self.geom_xmat = [0.0] * (9 * max(1, model.ngeom))
        self.subtree_com = [0.0] * (3 * nb)
        self.cinert = [0.0] * (10 * nb)
        self.cdof = [0.0] * (6 * max(1, nv))
        self.cdof_dot = [0.0] * (6 * max(1, nv))
        self.cvel = [0.0] * (6 * nb)
        self.cacc = [0.0] * (6 * nb)
        self.cfrc = [0.0] * (6 * nb)
        self.crb = [0.0] * (10 * nb)
        self.M = [0.0] * max(1, nv * nv)
        self.L = [0.0] * max(1, nv * nv)
        self.H = [0.0] * max(1, nv * nv)
        self.Dinv = [0.0] * max(1, nv)
        self.zero_nv = [0.0] * max(1, nv)
        self.extra = [0.0] * max(1, nv)
        self.site_xpos = [0.0] * (3 * model.nsite)
        self.site_xmat = [0.0] * (9 * model.nsite)
        self.site_xquat = [0.0] * (4 * model.nsite)
        self.ten_state = [0.0] * (model.ntendon * (2 + nv))
        self.qfrc_bias = [0.0] * max(1, nv)
        self.qfrc_passive = [0.0] * max(1, nv)
        self.qfrc_actuator = [0.0] * max(1, nv)
        self.actuator_force = [0.0] * max(1, model.nu)
        self.qfrc_smooth = [0.0] * max(1, nv)
        self.qacc_smooth = [0.0] * max(1, nv)
        self.qfrc_constraint = [0.0] * max(1, nv)
        self.tmp_nv = [0.0] * max(1, nv)
        self.aba_ia = [0.0] * (36 * nb)
        self.aba_pa = [0.0] * (6 * nb)
        self.aba_u = [0.0] * (6 * max(1, nv))
        self.aba_d = [0.0] * max(1, nv)
        self.aba_acc = [0.0] * max(1, nv)
        self.ma = [0.0] * max(1, nv)
        self.grad = [0.0] * max(1, nv)
        self.search = [0.0] * max(1, nv)
        self.mv = [0.0] * max(1, nv)
        self.hc = [0.0] * (100 + 10 * nv + nv * nv)
        self.rk = [0.0] * (model.nq + 6 * nv)
        self.hfirst = [0] * max(1, nv)
        self.chain = [0] * max(1, nv)
        self.jac = [0.0] * (6 * max(1, nv))
        self.opt_gravity = [0.0, model.opt[1], model.opt[2], model.opt[3]]
        self.col = Collider(model)
        self._alloc_contacts(max(16, 4 * model.ngeom))
        self.ncon = 0
        self.nefc = 0
        self.solver_iters = 0
        self.max_solver_iters = 0
        self.use_aba = true
        self.stats = [0] * 5
        self._set_const()
    }

    fn _alloc_contacts(self, cap: int) -> void {
        let nv = max(1, self.model.nv)
        self.con_cap = cap
        self.con = [0.0] * (k.CON_STRIDE * cap)
        self.con_efc = [0] * cap
        let ec = 6 * cap + self.model.nv + self.model.njnt + 1
        self.efc_cap = ec
        self.efc_type = [0] * ec
        self.efc_id = [0] * ec
        self.efc_nnz = [0] * ec
        self.efc_ind = [0] * (ec * nv)
        self.efc_J = [0.0] * (ec * nv)
        self.efc_D = [0.0] * ec
        self.efc_aref = [0.0] * ec
        self.efc_floss = [0.0] * ec
        self.efc_mu = [0.0] * ec
        self.efc_force = [0.0] * ec
        self.efc_state = [0] * ec
        self.efc_jaref = [0.0] * ec
        self.efc_jv = [0.0] * ec
        self.efc_quad = [0.0] * (3 * ec + 8)
    }

    fn _set_const(self) -> void {
        let m = self.model
        let nv = m.nv
        let saved = self.qpos
        self.qpos = [0.0] * m.nq
        for k in 0..m.nq { self.qpos[k] = m.qpos0[k] }
        self._position()
        k.crb(
            m.nbody,
            nv,
            m.body_parent,
            m.dof_bodyid,
            m.dof_parentid,
            m.dof_armature,
            self.cinert,
            self.cdof,
            self.crb,
            self.M
        )
        k.factor(nv, m.dof_parentid, self.M, self.zero_nv, self.L, self.Dinv)
        var tr = 0.0
        for i in 0..nv { tr += self.M[i * nv + i] }
        m.meaninertia = if nv > 0 { tr / nv } else { 1.0 }
        let minv: list[float] = [0.0] * max(1, nv * nv)
        let col: list[float] = [0.0] * max(1, nv)
        for i in 0..nv {
            for k in 0..nv { col[k] = 0.0 }
            col[i] = 1.0
            k.solve(nv, m.dof_parentid, self.L, self.Dinv, col, 0)
            for k in 0..nv { minv[k * nv + i] = col[k] }
        }
        for p in m.plugins {
            if p.get("kind", "") != "dampratio" { continue }
            let a: int = p["actuator"]
            let ratio: float = p["dampratio"]
            if m.actuator_jnt[a] < 0 { continue }
            let d = m.jnt_dofadr[m.actuator_jnt[a]]
            let g = m.actuator_gear[a]
            let mass = self.M[d * nv + d] / (g * g)
            m.actuator_bias[3 * a + 2] = -ratio * 2.0 * math.sqrt(m.actuator_gain[a] * mass)
        }
        for j in 0..m.njnt {
            let d = m.jnt_dofadr[j]
            let t = m.jnt_type[j]
            if t == 0 {
                let a = (minv[d * nv + d] + minv[(d + 1) * nv + d + 1] + minv[(d + 2) * nv + d + 2]) /
                    3.0
                let r = (minv[(d + 3) * nv + d + 3] + minv[(d + 4) * nv + d + 4] + minv[(d + 5) * nv + d + 5]) /
                    3.0
                for k in 0..3 {
                    m.dof_invweight0[d + k] = a
                    m.dof_invweight0[d + 3 + k] = r
                }
            } elif t == 1 {
                let r = (minv[d * nv + d] + minv[(d + 1) * nv + d + 1] + minv[(d + 2) * nv + d + 2]) /
                    3.0
                for k in 0..3 { m.dof_invweight0[d + k] = r }
            } else {
                m.dof_invweight0[d] = minv[d * nv + d]
            }
        }
        for b in 1..m.nbody {
            let jp: list[float] = [0.0] * (3 * max(1, nv))
            let jr: list[float] = [0.0] * (3 * max(1, nv))
            self.body_jacobian(
                b,
                self.xipos[3 * b],
                self.xipos[3 * b + 1],
                self.xipos[3 * b + 2],
                jp,
                jr
            )
            var tp = 0.0
            var trr = 0.0
            for r in 0..3 {
                for i in 0..nv {
                    for k in 0..nv {
                        tp += jp[r * nv + i] * minv[i * nv + k] * jp[r * nv + k]
                        trr += jr[r * nv + i] * minv[i * nv + k] * jr[r * nv + k]
                    }
                }
            }
            m.body_invweight0[2 * b] = tp / 3.0
            m.body_invweight0[2 * b + 1] = trr / 3.0
        }
        for b in 1..m.nbody {
            if not self._slider_body(b) { continue }
            let inv = 1.0 / max(1e-15, m.body_mass[b])
            m.body_invweight0[2 * b] = inv
            m.body_invweight0[2 * b + 1] = 0.0
            for j in 0..m.njnt {
                if m.jnt_bodyid[j] == b { m.dof_invweight0[m.jnt_dofadr[j]] = inv }
            }
        }
        self._eq_const(minv)
        self.qpos = saved
        self._position()
    }

    #: MuJoCo's `body_simple == 2`: inertial frame at the body frame, a root body or the child of a static child of the
    #: world, no child bodies, and only slides at the body origin along a coordinate axis. Its invweight0 is 1/mass.
    fn _slider_body(self, b: int) -> bool {
        let m = self.model
        for k in 0..3 {
            if m.body_ipos[3 * b + k] != 0.0 { return false }
        }
        if m.body_iquat[4 * b] != 1.0 or
            m.body_iquat[4 * b + 1] != 0.0 or
            m.body_iquat[4 * b + 2] != 0.0 or
            m.body_iquat[4 * b + 3] != 0.0 {
            return false
        }
        let p = m.body_parent[b]
        let parent_static = p > 0 and m.body_parent[p] == 0 and m.body_jntnum[p] == 0
        if m.body_rootid[b] != b and not parent_static { return false }
        for c in 1..m.nbody {
            if m.body_parent[c] == b { return false }
        }
        var slides = 0
        for j in 0..m.njnt {
            if m.jnt_bodyid[j] != b { continue }
            if m.jnt_type[j] != 2 { return false }
            for k in 0..3 {
                if m.jnt_pos[3 * j + k] != 0.0 { return false }
            }
            var nonzero = 0
            for k in 0..3 {
                if abs(m.jnt_axis[3 * j + k]) > 1e-14 { nonzero += 1 }
            }
            if nonzero != 1 { return false }
            slides += 1
        }
        return slides > 0
    }

    fn _eq_const(self, minv: list[float]) -> void {
        let m = self.model
        let nv = m.nv
        let nt = m.ntendon
        for t in 0..nt {
            let o = TEN_FLOATS * t
            m.ten_float[o] = self.ten_state[t]
            if m.ten_float[o + 9] == -1.0 and m.ten_float[o + 10] == -1.0 {
                m.ten_float[o + 9] = self.ten_state[t]
                m.ten_float[o + 10] = self.ten_state[t]
            }
            let jr = 2 * nt + t * nv
            var s = 0.0
            for a in 0..nv {
                for c in 0..nv {
                    s += self.ten_state[jr + a] * minv[a * nv + c] * self.ten_state[jr + c]
                }
            }
            m.ten_float[o + 1] = s
        }
        for e in 0..m.neq {
            let kind = m.eq_int[5 * e]
            if kind != EQ_CONNECT and kind != EQ_WELD or m.eq_int[5 * e + 4] == 1 { continue }
            let o = EQ_FLOATS * e
            let b1 = m.eq_int[5 * e + 1]
            let b2 = m.eq_int[5 * e + 2]
            let (src, dst) = if kind == EQ_CONNECT { (b1, b2) } else { (b2, b1) }
            if kind == EQ_WELD and not m.eq_relpose_auto[e] { continue }
            let ms = self.xmat[9 * src:9 * src + 9]
            let md = self.xmat[9 * dst:9 * dst + 9]
            let a = m.eq_float[o:o + 3]
            var g: list[float] = [0.0, 0.0, 0.0]
            for r in 0..3 {
                g[r] = ms[3 * r] * a[0] + ms[3 * r + 1] * a[1] + ms[3 * r + 2] * a[2]
                g[r] = g[r] + self.xpos[3 * src + r]
                g[r] = g[r] - self.xpos[3 * dst + r]
            }
            for r in 0..3 {
                m.eq_float[o + 3 + r] = md[r] * g[0] + md[3 + r] * g[1] + md[6 + r] * g[2]
            }
            if kind == EQ_WELD {
                let q1 = self.xquat[4 * b1:4 * b1 + 4]
                let q2 = self.xquat[4 * b2:4 * b2 + 4]
                let n: list[float] = [q1[0], -q1[1], -q1[2], -q1[3]]
                m.eq_float[o + 6] = n[0] * q2[0] - n[1] * q2[1] + (-n[2] * q2[2] - n[3] * q2[3])
                m.eq_float[o + 7] = n[0] * q2[1] + n[1] * q2[0] + (n[2] * q2[3] - n[3] * q2[2])
                m.eq_float[o + 8] = n[0] * q2[2] - n[1] * q2[3] + (n[2] * q2[0] + n[3] * q2[1])
                m.eq_float[o + 9] = n[0] * q2[3] + n[1] * q2[2] + (-n[2] * q2[1] + n[3] * q2[0])
            }
        }
    }

    #: Translational and rotational Jacobians (3 x nv each, row-major) of world point `p` fixed to body `b`.
    pub fn body_jacobian(
        self,
        b: int,
        px: float,
        py: float,
        pz: float,
        jp: list[float],
        jr: list[float]
    ) -> void {
        let m = self.model
        let nv = m.nv
        for k in 0..3 * nv {
            jp[k] = 0.0
            jr[k] = 0.0
        }
        let r = m.body_rootid[b]
        let ox = px - self.subtree_com[3 * r]
        let oy = py - self.subtree_com[3 * r + 1]
        let oz = pz - self.subtree_com[3 * r + 2]
        var d = m.body_lastdof[b]
        while d >= 0 {
            let c = self.cdof
            let q = 6 * d
            jp[d] = c[q + 3] + c[q + 1] * oz - c[q + 2] * oy
            jp[nv + d] = c[q + 4] + c[q + 2] * ox - c[q] * oz
            jp[2 * nv + d] = c[q + 5] + c[q] * oy - c[q + 1] * ox
            jr[d] = c[q]
            jr[nv + d] = c[q + 1]
            jr[2 * nv + d] = c[q + 2]
            d = m.dof_parentid[d]
        }
    }

    fn _position(self) -> void {
        let m = self.model
        k.kinematics(
            m.nbody,
            m.body_parent,
            m.body_jntadr,
            m.body_jntnum,
            m.body_pos,
            m.body_quat,
            m.body_ipos,
            m.body_iquat,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_pos,
            m.jnt_axis,
            m.qpos0,
            self.qpos,
            self.xpos,
            self.xquat,
            self.xmat,
            self.xipos,
            self.ximat,
            self.xanchor,
            self.xaxis
        )
        k.com_pos(
            m.nbody,
            m.njnt,
            m.body_parent,
            m.body_rootid,
            m.body_mass,
            m.body_subtreemass,
            m.body_inertia,
            m.jnt_type,
            m.jnt_bodyid,
            m.jnt_dofadr,
            self.xmat,
            self.xipos,
            self.ximat,
            self.xanchor,
            self.xaxis,
            self.subtree_com,
            self.cinert,
            self.cdof
        )
        k.site_frames(
            m.nsite,
            m.site_bodyid,
            m.site_pos,
            m.site_quat,
            self.xpos,
            self.xmat,
            self.xquat,
            self.site_xpos,
            self.site_xmat,
            self.site_xquat
        )
        if m.ntendon > 0 {
            k.tendon_kin(
                m.nv,
                m.ten_int,
                m.ten_float,
                m.jnt_qposadr,
                m.jnt_dofadr,
                m.site_bodyid,
                self.site_xpos,
                self.qpos,
                self.qvel,
                m.body_rootid,
                m.body_lastdof,
                m.dof_parentid,
                self.subtree_com,
                self.cdof,
                self.ten_state
            )
        }
        k.geom_frames(
            m.ngeom,
            m.geom_bodyid,
            m.geom_pos,
            m.geom_quat,
            self.xpos,
            self.xquat,
            self.geom_xpos,
            self.geom_xmat
        )
    }

    #: Run collision and fill the constraint rows for the current state (grows buffers on overflow).
    pub fn make_constraints(self) -> void {
        let m = self.model
        loop {
            self.ncon = self.col.collide(self)
            if self.ncon < 0 {
                self._alloc_contacts(2 * self.con_cap)
                continue
            }
            self.nefc = k.make_rows(
                m.nv,
                m.njnt,
                self.ncon,
                self.efc_cap,
                m.cone,
                m.opt[0],
                m.opt[4],
                m.jnt_type,
                m.jnt_qposadr,
                m.jnt_dofadr,
                m.jnt_limited,
                m.jnt_range,
                m.jnt_margin,
                m.jnt_solref,
                m.jnt_solimp,
                m.dof_frictionloss,
                m.dof_invweight0,
                m.dof_solref,
                m.dof_solimp,
                m.dof_parentid,
                m.body_lastdof,
                m.body_rootid,
                m.body_invweight0,
                m.geom_bodyid,
                self.qpos,
                self.qvel,
                self.subtree_com,
                self.cdof,
                self.con,
                self.efc_type,
                self.efc_id,
                self.efc_nnz,
                self.efc_ind,
                self.efc_J,
                self.efc_D,
                self.efc_aref,
                self.efc_floss,
                self.efc_mu,
                self.con_efc,
                self.chain,
                self.jac,
                self.xpos,
                self.xmat,
                self.xquat,
                m.qpos0,
                m.eq_int,
                m.eq_float,
                m.ten_int,
                m.ten_float,
                self.ten_state,
                m.site_bodyid,
                self.site_xpos,
                self.site_xquat,
                self.servo_force,
                self.servo_vel,
                self.servo_solref,
                self.servo_solimp
            )
            if self.nefc >= 0 { break }
            self._alloc_contacts(2 * self.con_cap)
        }
    }

    fn _velocity(self) -> void {
        let m = self.model
        k.com_vel(
            m.nbody,
            m.body_parent,
            m.body_jntadr,
            m.body_jntnum,
            m.jnt_type,
            m.jnt_dofadr,
            self.qvel,
            self.cdof,
            self.cvel,
            self.cdof_dot
        )
        k.rne(
            m.nbody,
            m.nv,
            m.body_parent,
            m.body_dofadr,
            m.body_dofnum,
            m.dof_bodyid,
            self.opt_gravity,
            self.qvel,
            self.qacc,
            false,
            self.cinert,
            self.cdof,
            self.cdof_dot,
            self.cvel,
            self.cacc,
            self.cfrc,
            self.qfrc_bias
        )
        k.smooth_forces(
            m.nv,
            m.njnt,
            m.nu,
            m.integrator,
            m.opt[6] != 0.0,
            m.opt[0],
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.jnt_stiffness,
            m.jnt_springref,
            m.dof_damping,
            m.actuator_jnt,
            m.actuator_ctrllimited,
            m.actuator_forcelimited,
            m.actuator_gear,
            m.actuator_ctrlrange,
            m.actuator_forcerange,
            m.actuator_gain,
            m.actuator_bias,
            m.ten_int,
            m.ten_float,
            self.ten_state,
            self.qpos,
            self.qvel,
            self.ctrl,
            self.qfrc_bias,
            self.qfrc_applied,
            self.qfrc_passive,
            self.qfrc_actuator,
            self.actuator_force,
            self.qfrc_smooth,
            self.extra
        )
        k.xfrc_accumulate(
            m.nbody,
            m.body_lastdof,
            m.body_rootid,
            m.dof_parentid,
            self.xipos,
            self.subtree_com,
            self.cdof,
            self.xfrc_applied,
            self.qfrc_smooth
        )
    }

    fn _eq_jdotv(self) -> void {
        let m = self.model
        if m.neq == 0 { return }
        k.eq_jdotv(
            m.eq_int,
            m.eq_float,
            self.xpos,
            self.xmat,
            self.xquat,
            m.body_rootid,
            m.body_lastdof,
            m.dof_parentid,
            m.dof_jntid,
            m.dof_bodyid,
            m.jnt_type,
            m.jnt_dofadr,
            self.subtree_com,
            self.cdof,
            self.cdof_dot,
            self.cvel,
            self.qvel,
            self.efc_aref,
            self.hc,
            m.site_bodyid,
            m.site_quat,
            self.site_xpos
        )
    }

    fn _aba(self, tau: list[float], extra: list[float], out: list[float]) -> void {
        let m = self.model
        k.aba(
            m.nbody,
            m.nv,
            m.body_parent,
            m.body_dofadr,
            m.body_dofnum,
            m.dof_armature,
            extra,
            self.cinert,
            self.cdof,
            tau,
            self.aba_ia,
            self.aba_pa,
            self.aba_u,
            self.aba_d,
            self.aba_acc,
            out
        )
    }

    #: Compute everything up to `qacc` for the current state without advancing it (MuJoCo's `mj_forward`).
    pub fn forward(self) -> void {
        let m = self.model
        let nv = m.nv
        self._position()
        self.make_constraints()
        self._velocity()
        self._eq_jdotv()
        if self.nefc == 0 and self.use_aba {
            self._aba(self.qfrc_smooth, self.zero_nv, self.qacc_smooth)
            for i in 0..nv {
                self.qacc[i] = self.qacc_smooth[i]
                self.qfrc_constraint[i] = 0.0
            }
            self.solver_iters = 0
            return
        }
        k.crb(
            m.nbody,
            nv,
            m.body_parent,
            m.dof_bodyid,
            m.dof_parentid,
            m.dof_armature,
            self.cinert,
            self.cdof,
            self.crb,
            self.M
        )
        k.factor(nv, m.dof_parentid, self.M, self.zero_nv, self.L, self.Dinv)
        for i in 0..nv { self.qacc_smooth[i] = self.qfrc_smooth[i] }
        k.solve(nv, m.dof_parentid, self.L, self.Dinv, self.qacc_smooth, 0)
        if self.nefc == 0 {
            for i in 0..nv {
                self.qacc[i] = self.qacc_smooth[i]
                self.qfrc_constraint[i] = 0.0
            }
            self.solver_iters = 0
            return
        }
        let warm_cost = k.warmstart(
            nv,
            self.nefc,
            m.opt[4],
            self.M,
            self.efc_type,
            self.efc_id,
            self.efc_nnz,
            self.efc_ind,
            self.efc_J,
            self.efc_D,
            self.efc_aref,
            self.efc_floss,
            self.efc_mu,
            self.qfrc_smooth,
            self.qacc_smooth,
            self.qacc_warm,
            self.qacc,
            self.ma,
            self.efc_jaref,
            self.efc_force,
            self.efc_state,
            m.dof_parentid
        )
        self.solver_iters = k.newton(
            nv,
            self.nefc,
            m.iterations,
            m.opt[5],
            m.opt[4],
            self.M,
            self.efc_type,
            self.efc_id,
            self.efc_nnz,
            self.efc_ind,
            self.efc_J,
            self.efc_D,
            self.efc_aref,
            self.efc_floss,
            self.efc_mu,
            self.qfrc_smooth,
            self.qacc_smooth,
            self.qacc,
            self.ma,
            self.efc_jaref,
            self.efc_jv,
            self.efc_force,
            self.efc_state,
            self.grad,
            self.search,
            self.mv,
            self.qfrc_constraint,
            self.hc,
            self.H,
            self.hfirst,
            m.dof_parentid,
            self.L,
            self.Dinv,
            warm_cost,
            self.efc_quad
        )
    }

    #: Advance one fixed step: collision, constraints, dynamics, solver and the integrator (implicit damping when asked).
    pub fn step(self) -> void { self.run(1) }

    #: Step `n` times in one compiled call.
    pub fn run(self, n: int) -> void {
        let m = self.model
        let c = self.col
        var left = n
        while left > 0 {
            let r = k.step_fused(
                m.nbody,
                m.njnt,
                m.nv,
                m.nu,
                m.ngeom,
                m.col_geoms.len(),
                m.col_geoms,
                m.integrator,
                m.iterations,
                m.cone,
                self.con_cap,
                self.efc_cap,
                c.pair_cap,
                m.pair_exclude.len() // 2,
                self.use_aba,
                m.opt[6] != 0.0,
                m.filterparent,
                m.opt[0],
                m.opt[4],
                m.opt[5],
                1.0 / (m.meaninertia * max(1, m.nv)),
                m.body_parent,
                m.body_rootid,
                m.body_weldid,
                m.body_jntadr,
                m.body_jntnum,
                m.body_dofadr,
                m.body_dofnum,
                m.body_lastdof,
                m.jnt_type,
                m.jnt_bodyid,
                m.jnt_qposadr,
                m.jnt_dofadr,
                m.jnt_limited,
                m.dof_bodyid,
                m.dof_parentid,
                m.geom_type,
                m.geom_bodyid,
                m.geom_contype,
                m.geom_conaffinity,
                m.geom_condim,
                m.geom_priority,
                m.geom_dataid,
                m.mesh_vertadr,
                m.mesh_vertnum,
                m.mesh_faceadr,
                m.mesh_facenum,
                m.mesh_face,
                m.actuator_jnt,
                m.actuator_ctrllimited,
                m.actuator_forcelimited,
                m.pair_exclude,
                m.body_pos,
                m.body_quat,
                m.body_ipos,
                m.body_iquat,
                m.body_mass,
                m.body_subtreemass,
                m.body_inertia,
                m.body_invweight0,
                m.jnt_pos,
                m.jnt_axis,
                m.jnt_range,
                m.jnt_stiffness,
                m.jnt_springref,
                m.jnt_margin,
                m.jnt_solref,
                m.jnt_solimp,
                m.qpos0,
                m.dof_armature,
                m.dof_damping,
                m.dof_frictionloss,
                m.dof_invweight0,
                m.dof_solref,
                m.dof_solimp,
                m.geom_size,
                m.geom_pos,
                m.geom_quat,
                m.geom_friction,
                m.geom_margin,
                m.geom_gap,
                m.geom_solmix,
                m.geom_solref,
                m.geom_solimp,
                m.geom_rbound,
                m.geom_lbox,
                m.mesh_vert,
                m.actuator_gear,
                m.actuator_ctrlrange,
                m.actuator_forcerange,
                m.actuator_gain,
                m.actuator_bias,
                self.opt_gravity,
                self.qpos,
                self.qvel,
                self.qacc,
                self.qacc_warm,
                self.ctrl,
                self.qfrc_applied,
                self.xpos,
                self.xquat,
                self.xmat,
                self.xipos,
                self.ximat,
                self.xanchor,
                self.xaxis,
                self.geom_xpos,
                self.geom_xmat,
                self.subtree_com,
                self.cinert,
                self.cdof,
                self.cdof_dot,
                self.cvel,
                self.cacc,
                self.cfrc,
                self.crb,
                self.M,
                self.L,
                self.Dinv,
                self.H,
                self.zero_nv,
                self.extra,
                self.qfrc_bias,
                self.qfrc_passive,
                self.qfrc_actuator,
                self.actuator_force,
                self.qfrc_smooth,
                self.qacc_smooth,
                self.qfrc_constraint,
                self.tmp_nv,
                self.aba_ia,
                self.aba_pa,
                self.aba_u,
                self.aba_d,
                self.aba_acc,
                self.con,
                self.efc_J,
                self.efc_D,
                self.efc_aref,
                self.efc_floss,
                self.efc_mu,
                self.efc_force,
                self.efc_jaref,
                self.efc_jv,
                self.jac,
                self.ma,
                self.grad,
                self.search,
                self.mv,
                self.hc,
                self.hfirst,
                self.con_efc,
                self.efc_type,
                self.efc_id,
                self.efc_nnz,
                self.efc_ind,
                self.efc_state,
                self.chain,
                self.stats,
                c.aabb,
                c.nout,
                c.bvh_box,
                c.scratch,
                c.order,
                c.pairs,
                c.bvh_adr,
                c.bvh_node,
                c.iscratch,
                m.dof_jntid,
                m.eq_int,
                m.eq_float,
                m.ten_int,
                m.ten_float,
                self.efc_quad,
                m.site_bodyid,
                m.site_pos,
                m.site_quat,
                self.site_xpos,
                self.site_xmat,
                self.site_xquat,
                self.ten_state,
                self.servo_force,
                self.servo_vel,
                self.servo_solref,
                self.servo_solimp,
                self.xfrc_applied,
                self.rk,
                left
            )
            let done = self.stats[4]
            left -= done
            self.time += m.opt[0] * done
            self.steps += done
            if r == -1 {
                c.pair_cap *= 2
                c.pairs = [0] * (2 * c.pair_cap)
            } elif r < 0 {
                self._alloc_contacts(2 * self.con_cap)
            }
        }
        self.ncon = self.stats[0]
        self.nefc = self.stats[1]
        self.solver_iters = self.stats[2]
        self.max_solver_iters = max(self.max_solver_iters, self.stats[2])
    }

    #: Reset to `qpos0` (or keyframe `key`), zero velocity, zero controls.
    #: Turn equality constraint `e` on or off from the next step on (detachable joints), as MuJoCo's `data.eq_active`;
    #: `reset` restores the model's setting. Worlds built from the same Model share these flags.
    pub fn set_eq_active(self, e: int, active: bool) -> void {
        self.model.eq_int[5 * e + 3] = if active { 1 } else { 0 }
    }

    #: Whether equality constraint `e` is active.
    pub fn eq_active(self, e: int) -> bool { return self.model.eq_int[5 * e + 3] != 0 }

    pub fn reset(self, key: int = -1) -> void {
        let m = self.model
        for k in 0..m.nq { self.qpos[k] = if key >= 0 { m.key_qpos[key][k] } else { m.qpos0[k] } }
        for k in 0..m.nv {
            self.qvel[k] = if key >= 0 { m.key_qvel[key][k] } else { 0.0 }
            self.qacc_warm[k] = 0.0
            self.qfrc_applied[k] = 0.0
        }
        for k in 0..m.nu { self.ctrl[k] = if key >= 0 { m.key_ctrl[key][k] } else { 0.0 } }
        for k in 0..6 * m.nbody { self.xfrc_applied[k] = 0.0 }
        for e in 0..m.neq { m.eq_int[5 * e + 3] = self.eq_active0[e] }
        for k in 0..self.col.order.len() { self.col.order[k] = k }
        self.time = 0.0
        self.steps = 0
        self.max_solver_iters = 0
        self._position()
    }

    #: Contact `c`'s force and torque in its contact frame (normal, tangent 1, tangent 2), as MuJoCo's `mj_contactForce`.
    pub fn contact_force(self, c: int) -> list[float] {
        let out: list[float] = [0.0] * 6
        let r0 = self.con_efc[c]
        if r0 < 0 { return out }
        let o = k.CON_STRIDE * c
        let dim = int(self.con[o + 27])
        if dim == 1 or self.model.cone == 1 {
            for i in 0..dim { out[i] = self.efc_force[r0 + i] }
            return out
        }
        for i in 0..2 * (dim - 1) { out[0] += self.efc_force[r0 + i] }
        for d in 1..dim {
            out[d] = (self.efc_force[r0 + 2 * d - 2] - self.efc_force[r0 + 2 * d - 1]) *
                self.con[o + 12 + d]
        }
        return out
    }

    #: Contact `c` as (geom1, geom2, dist, position, frame rows): normal points from geom1 to geom2.
    pub fn contact(self, c: int) -> (int, int, float, list[float], list[float]) {
        let o = k.CON_STRIDE * c
        return (
            int(self.con[o + 28]),
            int(self.con[o + 29]),
            self.con[o],
            self.con[o + 1:o + 4],
            self.con[o + 4:o + 13]
        )
    }

    #: World-frame (angular, linear) velocity of the point `p` fixed to body `b`, after the last step's velocity update.
    pub fn point_velocity(self, b: int, p: list[float]) -> list[float] {
        let m = self.model
        let nv = m.nv
        let jp: list[float] = [0.0] * (3 * max(1, nv))
        let jr: list[float] = [0.0] * (3 * max(1, nv))
        self._position()
        self.body_jacobian(b, p[0], p[1], p[2], jp, jr)
        let out: list[float] = [0.0] * 6
        for r in 0..3 {
            for i in 0..nv {
                out[r] += jr[r * nv + i] * self.qvel[i]
                out[3 + r] += jp[r * nv + i] * self.qvel[i]
            }
        }
        return out
    }

    #: Recompute body and geom frames for the current `qpos` (a step leaves them at the previous state, as MuJoCo does).
    pub fn sync(self) -> void { self._position() }

    #: Pose of body `b` in the world: position (3) and quaternion (w, x, y, z).
    pub fn body_pose(self, b: int) -> (list[float], list[float]) {
        return (self.xpos[3 * b:3 * b + 3], self.xquat[4 * b:4 * b + 4])
    }

    #: Recompute the mass matrix `M` (and its factor) for the current positions.
    pub fn compute_mass(self) -> void {
        let m = self.model
        self._position()
        k.crb(
            m.nbody,
            m.nv,
            m.body_parent,
            m.dof_bodyid,
            m.dof_parentid,
            m.dof_armature,
            self.cinert,
            self.cdof,
            self.crb,
            self.M
        )
        k.factor(m.nv, m.dof_parentid, self.M, self.zero_nv, self.L, self.Dinv)
    }

    #: Total mechanical energy (kinetic from M, potential from gravity and joint springs) at the current state.
    pub fn energy(self) -> float {
        let m = self.model
        let nv = m.nv
        self._position()
        k.crb(
            m.nbody,
            nv,
            m.body_parent,
            m.dof_bodyid,
            m.dof_parentid,
            m.dof_armature,
            self.cinert,
            self.cdof,
            self.crb,
            self.M
        )
        k.mulm(nv, m.dof_parentid, self.M, self.qvel, self.tmp_nv)
        var e = 0.0
        for i in 0..nv { e += 0.5 * self.qvel[i] * self.tmp_nv[i] }
        for b in 1..m.nbody {
            for k in 0..3 { e -= m.body_mass[b] * self.opt_gravity[1 + k] * self.xipos[3 * b + k] }
        }
        for j in 0..m.njnt {
            if m.jnt_type[j] >= 2 {
                let x = self.qpos[m.jnt_qposadr[j]] - m.jnt_springref[j]
                e += 0.5 * m.jnt_stiffness[j] * x * x
            }
        }
        return e
    }
}

#: Build a `World` from a `Builder`.
pub fn world_of(b: Builder) -> World { return World(b.build()) }
