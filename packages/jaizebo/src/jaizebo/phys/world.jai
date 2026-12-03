#: `World`: a built `Model` plus its state and scratch, stepped deterministically at a fixed step. Each step runs
#: kinematics, collision, constraint rows, smooth dynamics (ABA when nothing is in contact, CRBA and LDL otherwise), Newton and the integrator.
from .model import Model, Builder
import .smooth as sm
import .constraint as cs
import .solver as sv
import .integrate as ig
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
    pub var solver_iters: int
    pub var use_aba: bool
    pub var opt_gravity: list[float]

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
        self.chain = [0] * max(1, nv)
        self.jac = [0.0] * (6 * max(1, nv))
        self.opt_gravity = [0.0, model.opt[1], model.opt[2], model.opt[3]]
        self.col = Collider(model)
        self._alloc_contacts(max(16, 4 * model.ngeom))
        self.ncon = 0
        self.nefc = 0
        self.solver_iters = 0
        self.use_aba = true
        self._set_const()
    }

    fn _alloc_contacts(self, cap: int) -> void {
        let nv = max(1, self.model.nv)
        self.con_cap = cap
        self.con = [0.0] * (cs.CON_STRIDE * cap)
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
    }

    fn _set_const(self) -> void {
        let m = self.model
        let nv = m.nv
        let saved = self.qpos
        self.qpos = [0.0] * m.nq
        for k in 0..m.nq { self.qpos[k] = m.qpos0[k] }
        self._position()
        sm.crb(m.nbody, nv, m.body_parent, m.dof_bodyid, m.dof_parentid, m.dof_armature, self.cinert, self.cdof, self.crb, self.M)
        sm.factor(nv, m.dof_parentid, self.M, self.zero_nv, self.L, self.Dinv)
        var tr = 0.0
        for i in 0..nv { tr += self.M[i * nv + i] }
        m.meaninertia = if nv > 0 { tr / nv } else { 1.0 }
        let minv: list[float] = [0.0] * max(1, nv * nv)
        let col: list[float] = [0.0] * max(1, nv)
        for i in 0..nv {
            for k in 0..nv { col[k] = 0.0 }
            col[i] = 1.0
            sm.solve(nv, m.dof_parentid, self.L, self.Dinv, col, 0)
            for k in 0..nv { minv[k * nv + i] = col[k] }
        }
        for j in 0..m.njnt {
            let d = m.jnt_dofadr[j]
            let t = m.jnt_type[j]
            if t == 0 {
                let a = (minv[d * nv + d] + minv[(d + 1) * nv + d + 1] + minv[(d + 2) * nv + d + 2]) / 3.0
                let r = (minv[(d + 3) * nv + d + 3] + minv[(d + 4) * nv + d + 4] + minv[(d + 5) * nv + d + 5]) / 3.0
                for k in 0..3 {
                    m.dof_invweight0[d + k] = a
                    m.dof_invweight0[d + 3 + k] = r
                }
            } elif t == 1 {
                let r = (minv[d * nv + d] + minv[(d + 1) * nv + d + 1] + minv[(d + 2) * nv + d + 2]) / 3.0
                for k in 0..3 { m.dof_invweight0[d + k] = r }
            } else {
                m.dof_invweight0[d] = minv[d * nv + d]
            }
        }
        for b in 1..m.nbody {
            let jp: list[float] = [0.0] * (3 * max(1, nv))
            let jr: list[float] = [0.0] * (3 * max(1, nv))
            self.body_jacobian(b, self.xipos[3 * b], self.xipos[3 * b + 1], self.xipos[3 * b + 2], jp, jr)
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
        self.qpos = saved
        self._position()
    }

    #: Translational and rotational Jacobians (3 x nv each, row-major) of world point `p` fixed to body `b`.
    pub fn body_jacobian(self, b: int, px: float, py: float, pz: float, jp: list[float], jr: list[float]) -> void {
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
        sm.kinematics(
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
        sm.com_pos(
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
        sm.geom_frames(m.ngeom, m.geom_bodyid, m.geom_pos, m.geom_quat, self.xpos, self.xquat, self.geom_xpos, self.geom_xmat)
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
            self.nefc = cs.make_rows(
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
                self.jac
            )
            if self.nefc >= 0 { break }
            self._alloc_contacts(2 * self.con_cap)
        }
    }

    fn _velocity(self) -> void {
        let m = self.model
        sm.com_vel(m.nbody, m.body_parent, m.body_jntadr, m.body_jntnum, m.jnt_type, m.jnt_dofadr, self.qvel, self.cdof, self.cvel, self.cdof_dot)
        sm.rne(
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
        ig.smooth_forces(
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
    }

    fn _aba(self, tau: list[float], extra: list[float], out: list[float]) -> void {
        let m = self.model
        sm.aba(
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
        if self.nefc == 0 and self.use_aba {
            self._aba(self.qfrc_smooth, self.zero_nv, self.qacc_smooth)
            for i in 0..nv {
                self.qacc[i] = self.qacc_smooth[i]
                self.qfrc_constraint[i] = 0.0
            }
            self.solver_iters = 0
            return
        }
        sm.crb(m.nbody, nv, m.body_parent, m.dof_bodyid, m.dof_parentid, m.dof_armature, self.cinert, self.cdof, self.crb, self.M)
        sm.factor(nv, m.dof_parentid, self.M, self.zero_nv, self.L, self.Dinv)
        for i in 0..nv { self.qacc_smooth[i] = self.qfrc_smooth[i] }
        sm.solve(nv, m.dof_parentid, self.L, self.Dinv, self.qacc_smooth, 0)
        if self.nefc == 0 {
            for i in 0..nv {
                self.qacc[i] = self.qacc_smooth[i]
                self.qfrc_constraint[i] = 0.0
            }
            self.solver_iters = 0
            return
        }
        self._pick_warmstart()
        self.solver_iters = sv.newton(
            nv,
            self.nefc,
            m.iterations,
            m.opt[5],
            1.0 / (m.meaninertia * max(1, nv)),
            self.M,
            self.efc_type,
            self.efc_nnz,
            self.efc_ind,
            self.efc_J,
            self.efc_D,
            self.efc_aref,
            self.efc_floss,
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
            self.H
        )
    }

    fn _cost_at(self, x: list[float]) -> float {
        let m = self.model
        let nv = m.nv
        sv.mulm(nv, self.M, x, self.ma)
        sv.jmul(self.nefc, nv, self.efc_nnz, self.efc_ind, self.efc_J, x, self.efc_jaref)
        for r in 0..self.nefc { self.efc_jaref[r] -= self.efc_aref[r] }
        var c = sv.update_rows(self.nefc, self.efc_type, self.efc_D, self.efc_floss, self.efc_jaref, self.efc_force, self.efc_state)
        for i in 0..nv { c += 0.5 * (self.ma[i] - self.qfrc_smooth[i]) * (x[i] - self.qacc_smooth[i]) }
        return c
    }

    fn _pick_warmstart(self) -> void {
        let nv = self.model.nv
        let cw = self._cost_at(self.qacc_warm)
        let cs0 = self._cost_at(self.qacc_smooth)
        let src = if cw < cs0 { self.qacc_warm } else { self.qacc_smooth }
        for i in 0..nv { self.qacc[i] = src[i] }
    }

    #: Advance one fixed step: `forward`, then the integrator (implicit damping when the model asks for it).
    pub fn step(self) -> void {
        let m = self.model
        let nv = m.nv
        self.forward()
        for i in 0..nv { self.qacc_warm[i] = self.qacc[i] }
        var implicit = false
        for i in 0..nv {
            if self.extra[i] != 0.0 { implicit = true }
        }
        if implicit {
            for i in 0..nv { self.tmp_nv[i] = self.qfrc_smooth[i] + self.qfrc_constraint[i] }
            if self.nefc == 0 and self.use_aba {
                self._aba(self.tmp_nv, self.extra, self.qacc)
            } else {
                sm.factor(nv, m.dof_parentid, self.M, self.extra, self.L, self.Dinv)
                sm.solve(nv, m.dof_parentid, self.L, self.Dinv, self.tmp_nv, 0)
                for i in 0..nv { self.qacc[i] = self.tmp_nv[i] }
            }
        }
        ig.advance(nv, m.njnt, m.opt[0], m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, self.qacc, self.qvel, self.qpos)
        self.time += m.opt[0]
        self.steps += 1
    }

    #: Step `n` times.
    pub fn run(self, n: int) -> void {
        for _k in 0..n { self.step() }
    }

    #: Reset to `qpos0` (or keyframe `key`), zero velocity, zero controls.
    pub fn reset(self, key: int = -1) -> void {
        let m = self.model
        for k in 0..m.nq { self.qpos[k] = if key >= 0 { m.key_qpos[key][k] } else { m.qpos0[k] } }
        for k in 0..m.nv {
            self.qvel[k] = if key >= 0 { m.key_qvel[key][k] } else { 0.0 }
            self.qacc_warm[k] = 0.0
            self.qfrc_applied[k] = 0.0
        }
        for k in 0..m.nu { self.ctrl[k] = if key >= 0 { m.key_ctrl[key][k] } else { 0.0 } }
        self.time = 0.0
        self.steps = 0
        self._position()
    }

    #: Recompute the mass matrix `M` (and its factor) for the current positions.
    pub fn compute_mass(self) -> void {
        let m = self.model
        self._position()
        sm.crb(m.nbody, m.nv, m.body_parent, m.dof_bodyid, m.dof_parentid, m.dof_armature, self.cinert, self.cdof, self.crb, self.M)
        sm.factor(m.nv, m.dof_parentid, self.M, self.zero_nv, self.L, self.Dinv)
    }

    #: Total mechanical energy (kinetic from M, potential from gravity and joint springs) at the current state.
    pub fn energy(self) -> float {
        let m = self.model
        let nv = m.nv
        self._position()
        sm.crb(m.nbody, nv, m.body_parent, m.dof_bodyid, m.dof_parentid, m.dof_armature, self.cinert, self.cdof, self.crb, self.M)
        sv.mulm(nv, self.M, self.qvel, self.tmp_nv)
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
