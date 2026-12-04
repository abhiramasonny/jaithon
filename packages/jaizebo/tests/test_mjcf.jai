#: The MJCF loader against MuJoCo's compiled models (tests/golden/mjcf, from tools/make_mjcf_golden.py):
#: inline models covering defaults, frames, orientations, fromto and includes, plus menagerie robots when present.
from std.io import read_file, Path
from std.json import parse as parse_json
from std.math import fabs
from std.os import home_dir
from std.test import assert_eq, assert_true, fail
from jaizebo.phys.multibody import Model, GEOM_MESH, quat_to_mat
from jaizebo.phys.mjcf import load_mjcf, load_mjcf_string, MjcfLoader

let _GOLDEN = "packages/jaizebo/tests/golden/mjcf/"

fn _menagerie(rel: str) -> str { return home_dir() + "/Developer/forks/mujoco_menagerie/" + rel }

class _Diff {
    pub var bad: list[str]
    pub var worst: dict[str, float]

    pub fn init(self) {
        self.bad = []
        self.worst = {}
    }

    pub fn note(self, field: str, err: float) -> void {
        if err > (self.worst.get(field) ?? -1.0) { self.worst[field] = err }
    }

    pub fn ints(self, field: str, got: list[int], want: any) -> void {
        let w: list[int] = want.map(|x| int(x))
        if got != w { self.bad.push(f"{field}: {got} vs {w}") }
    }

    pub fn floats(
        self,
        field: str,
        got: list[float],
        want: any,
        tol: float,
        skip: list[int] = [],
        stride: int = 1
    ) -> void {
        if got.len() != want.len() {
            self.bad.push(f"{field}: length {got.len()} vs {want.len()}")
            return
        }
        for i in 0..got.len() {
            if skip.contains(i // stride) { continue }
            let w = float(want[i])
            let err = fabs(got[i] - w) / (1.0 + fabs(w))
            self.note(field, err)
            if err > tol {
                self.bad.push(f"{field}[{i}]: {got[i]} vs {w}")
                return
            }
        }
    }

    pub fn quats(self, field: str, got: list[float], want: any, tol: float) -> void {
        if got.len() != want.len() {
            self.bad.push(f"{field}: length {got.len()} vs {want.len()}")
            return
        }
        for i in 0..got.len() // 4 {
            var plus = 0.0
            var minus = 0.0
            for k in 0..4 {
                let w = float(want[4 * i + k])
                plus = max(plus, fabs(got[4 * i + k] - w))
                minus = max(minus, fabs(got[4 * i + k] + w))
            }
            let err = min(plus, minus)
            self.note(field, err)
            if err > tol {
                self.bad.push(f"{field}[{i}]: {got[4 * i:4 * i + 4]} vs {want[4 * i:4 * i + 4]}")
                return
            }
        }
    }
}

fn _tensor(q: list[float], d: list[float]) -> list[float] {
    let r = quat_to_mat(q)
    let out: list[float] = [0.0] * 9
    for i in 0..3 {
        for j in 0..3 {
            var s = 0.0
            for k in 0..3 { s += r[3 * i + k] * d[k] * r[3 * j + k] }
            out[3 * i + j] = s
        }
    }
    return out
}

fn _num_list(xs: any) -> list[float] { return xs.map(|x| float(x)) }

fn _joint_actuators(w: any) -> list[int] {
    let out: list[int] = []
    for (i, t) in w["actuator_trntype"].enumerate() {
        if int(t) == 0 or int(t) == 3 { out.push(i) }
    }
    return out
}

fn _trnid(w: any, idx: list[int]) -> list[any] {
    let out: list[any] = []
    for i in idx {
        let id = int(w["actuator_trnid"][i])
        out.push(if int(w["actuator_trntype"][i]) == 3 { -1 - id } else { id })
    }
    return out
}

fn _pick(xs: any, idx: list[int], stride: int) -> list[any] {
    let out: list[any] = []
    for i in idx {
        for k in 0..stride { out.push(xs[stride * i + k]) }
    }
    return out
}

fn _compare(m: Model, w: any) -> _Diff {
    let d = _Diff()
    for k in ["nbody", "njnt", "nq", "nv", "ngeom", "nu"] {
        let got = match k {
            "nbody" => m.nbody,
            "njnt" => m.njnt,
            "nq" => m.nq,
            "nv" => m.nv,
            "ngeom" => m.ngeom,
            _ => m.nu,
        }
        let want = if k == "nu" { _joint_actuators(w).len() } else { int(w[k]) }
        if got != want { d.bad.push(f"{k}: {got} vs {want}") }
    }
    if d.bad.len() > 0 { return d }
    d.ints("body_parentid", m.body_parent, w["body_parentid"])
    d.floats("body_pos", m.body_pos, w["body_pos"], 1e-9)
    d.quats("body_quat", m.body_quat, w["body_quat"], 1e-9)
    d.floats("body_mass", m.body_mass, w["body_mass"], 1e-6)
    let massless: list[int] = []
    for i in 0..m.nbody {
        if float(w["body_mass"][i]) == 0.0 { massless.push(i) }
    }
    d.floats("body_ipos", m.body_ipos, w["body_ipos"], 1e-6, massless, 3)
    for i in 0..m.nbody {
        let mine = _tensor(m.body_iquat[4 * i:4 * i + 4], m.body_inertia[3 * i:3 * i + 3])
        let theirs = _tensor(
            _num_list(w["body_iquat"][4 * i:4 * i + 4]),
            _num_list(w["body_inertia"][3 * i:3 * i + 3])
        )
        var scale = 0.0
        for v in theirs { scale = max(scale, fabs(v)) }
        for k in 0..9 {
            let err = fabs(mine[k] - theirs[k]) / (1e-12 + scale)
            d.note("body_inertia", err)
            if err > 1e-6 {
                d.bad.push(f"body_inertia[{i}]: {mine} vs {theirs}")
                break
            }
        }
    }
    d.ints("jnt_type", m.jnt_type, w["jnt_type"])
    d.ints("jnt_qposadr", m.jnt_qposadr, w["jnt_qposadr"])
    d.ints("jnt_dofadr", m.jnt_dofadr, w["jnt_dofadr"])
    d.ints("jnt_limited", m.jnt_limited, w["jnt_limited"])
    d.floats("jnt_pos", m.jnt_pos, w["jnt_pos"], 1e-9)
    d.floats("jnt_axis", m.jnt_axis, w["jnt_axis"], 1e-9)
    d.floats("jnt_range", m.jnt_range, w["jnt_range"], 1e-9)
    d.floats("jnt_stiffness", m.jnt_stiffness, w["jnt_stiffness"], 1e-9)
    let springref: list[float] = []
    for j in 0..m.njnt { springref.push(float(w["jnt_springref"][m.jnt_qposadr[j]])) }
    let free_or_ball: list[int] = []
    for j in 0..m.njnt {
        if m.jnt_type[j] < 2 { free_or_ball.push(j) }
    }
    d.floats("jnt_springref", m.jnt_springref, springref, 1e-9, free_or_ball)
    d.floats("dof_damping", m.dof_damping, w["dof_damping"], 1e-9)
    d.floats("dof_armature", m.dof_armature, w["dof_armature"], 1e-9)
    d.floats("dof_frictionloss", m.dof_frictionloss, w["dof_frictionloss"], 1e-9)
    d.ints("geom_type", m.geom_type, w["geom_type"])
    d.ints("geom_bodyid", m.geom_bodyid, w["geom_bodyid"])
    let meshes: list[int] = []
    let painted: list[int] = []
    for g in 0..m.ngeom {
        if m.geom_type[g] == GEOM_MESH { meshes.push(g) }
        if m.geom_materials[g] != "" { painted.push(g) }
    }
    d.floats("geom_size", m.geom_size, w["geom_size"], 1e-9, meshes, 3)
    d.floats("geom_pos", m.geom_pos, w["geom_pos"], 1e-9)
    d.quats("geom_quat", m.geom_quat, w["geom_quat"], 1e-9)
    d.floats("geom_friction", m.geom_friction, w["geom_friction"], 1e-9)
    d.ints("geom_condim", m.geom_condim, w["geom_condim"])
    d.ints("geom_contype", m.geom_contype, w["geom_contype"])
    d.ints("geom_conaffinity", m.geom_conaffinity, w["geom_conaffinity"])
    d.ints("geom_priority", m.geom_priority, w["geom_priority"])
    d.ints("geom_group", m.geom_group, w["geom_group"])
    d.floats("geom_margin", m.geom_margin, w["geom_margin"], 1e-9)
    d.floats("geom_gap", m.geom_gap, w["geom_gap"], 1e-9)
    d.floats("geom_solref", m.geom_solref, w["geom_solref"], 1e-9)
    d.floats("geom_solimp", m.geom_solimp, w["geom_solimp"], 1e-9)
    d.floats("geom_rgba", m.geom_rgba, w["geom_rgba"], 1e-6, painted, 4)
    let ja = _joint_actuators(w)
    d.ints("actuator_trnid", m.actuator_jnt, _trnid(w, ja))
    d.floats("actuator_gear", m.actuator_gear, _pick(w["actuator_gear"], ja, 1), 1e-9)
    d.floats(
        "actuator_ctrlrange",
        m.actuator_ctrlrange,
        _pick(w["actuator_ctrlrange"], ja, 2),
        1e-9
    )
    d.floats(
        "actuator_forcerange",
        m.actuator_forcerange,
        _pick(w["actuator_forcerange"], ja, 2),
        1e-9
    )
    d.ints("actuator_ctrllimited", m.actuator_ctrllimited, _pick(w["actuator_ctrllimited"], ja, 1))
    d.ints(
        "actuator_forcelimited",
        m.actuator_forcelimited,
        _pick(w["actuator_forcelimited"], ja, 1)
    )
    d.floats("actuator_gain", m.actuator_gain, _pick(w["actuator_gain"], ja, 1), 1e-9)
    let damped: list[int] = []
    for p in m.plugins {
        if p["kind"] == "dampratio" { damped.push(3 * int(p["actuator"]) + 2) }
    }
    d.floats("actuator_bias", m.actuator_bias, _pick(w["actuator_bias"], ja, 3), 1e-9, damped)
    let pairs: list[int] = []
    for k in 0..m.pair_exclude.len() // 2 {
        let (a, b) = (m.pair_exclude[2 * k], m.pair_exclude[2 * k + 1])
        pairs.push(min(a, b) * 65536 + max(a, b))
    }
    d.ints("exclude_signature", pairs, w["exclude_signature"])
    d.floats("opt_timestep", [m.opt[0]], [w["opt_timestep"]], 1e-12)
    d.floats("opt_gravity", m.opt[1:4], w["opt_gravity"], 1e-12)
    d.floats("opt_impratio", [m.opt[4]], [w["opt_impratio"]], 1e-12)
    d.ints("opt_cone", [m.cone], [w["opt_cone"]])
    d.ints("opt_integrator", [m.integrator], [w["opt_integrator"]])
    d.ints("opt_eulerdamp", [int(m.opt[6])], [w["opt_eulerdamp"]])
    d.ints("opt_filterparent", [if m.filterparent { 1 } else { 0 }], [w["opt_filterparent"]])
    d.floats("qpos0", m.qpos0, w["qpos0"], 1e-9)
    let kq: list[float] = []
    let kc: list[float] = []
    for q in m.key_qpos { kq.extend(q) }
    for c in m.key_ctrl { kc.extend(c) }
    d.floats("key_qpos", kq, w["key_qpos"], 1e-9)
    let kv: list[float] = []
    for v in m.key_qvel { kv.extend(v) }
    d.floats("key_qvel", kv, w["key_qvel"], 1e-9)
    let nfull = w["actuator_trntype"].len()
    let want_ctrl: list[any] = []
    for k in 0..m.key_ctrl.len() {
        for i in ja { want_ctrl.push(w["key_ctrl"][k * nfull + i]) }
    }
    d.floats("key_ctrl", kc, want_ctrl, 1e-9)
    return d
}

fn _check(xml: str, golden: str) -> _Diff {
    let d = _compare(load_mjcf(xml).build(), parse_json(read_file(_GOLDEN + golden)))
    if d.bad.len() > 0 { fail(f"{xml}: {d.bad[:8]}") }
    return d
}

fn test_pendulum_infers_capsule_inertia_from_fromto_in_degrees() -> void {
    _check(_GOLDEN + "pendulum.xml", "pendulum.json")
}

fn test_double_pendulum_with_position_and_velocity_actuators() -> void {
    _check(_GOLDEN + "double_pendulum.xml", "double_pendulum.json")
}

fn test_free_box_on_a_plane_with_options_and_keyframe() -> void {
    _check(_GOLDEN + "box_plane.xml", "box_plane.json")
}

fn test_defaults_childclass_frames_and_orientation_forms() -> void {
    _check(_GOLDEN + "defaults.xml", "defaults.json")
}

fn test_include_with_meshdir_and_scaled_mesh_inertia() -> void {
    _check(_GOLDEN + "include.xml", "include.json")
}

fn test_string_loader_resolves_against_dir() -> void {
    let b = load_mjcf_string(read_file(_GOLDEN + "include.xml"), _GOLDEN)
    assert_eq(b.bodies.len(), 3)
    assert_eq(b.meshes[0].name, "block")
}

fn test_unsupported_elements_become_issues_and_plugins() -> void {
    let text = "<mujoco><worldbody><body name=\"b\"><joint name=\"j\"/><geom size=\"0.1\"/>" +
        "<site name=\"s\" pos=\"0 0 1\"/><camera name=\"c\"/></body></worldbody>" +
        "<tendon><fixed name=\"t\"><joint joint=\"j\" coef=\"1\"/></fixed>" +
        "<spatial name=\"sp\"><site site=\"s\"/><site site=\"s\"/></spatial></tendon>" +
        "<sensor><jointpos joint=\"j\"/></sensor><actuator><muscle joint=\"j\"/></actuator></mujoco>"
    let loader = MjcfLoader()
    let b = loader.load_string(text)
    let kinds = b.plugins.map(|p| p["kind"])
    for k in ["site", "camera", "sensor", "issue"] { assert_true(kinds.contains(k), k) }
    assert_true(loader.issues.len() >= 1, f"issues {loader.issues}")
    assert_eq(b.actuators.len(), 0)
    assert_eq(b.tendons.len(), 2)
    assert_eq(b.tendons[0].coefs, [1.0])
    assert_true(b.tendons[1].spatial)
}

fn _menagerie_case(rel: str, golden: str) -> void {
    let path = _menagerie(rel)
    if not Path(path).exists() { return }
    _check(path, golden)
}

fn test_menagerie_go2() -> void { _menagerie_case("unitree_go2/scene.xml", "go2_scene.json") }

fn test_menagerie_panda_nohand() -> void {
    _menagerie_case("franka_emika_panda/panda_nohand.xml", "panda_nohand.json")
}

fn test_menagerie_panda_scene() -> void {
    _menagerie_case("franka_emika_panda/scene.xml", "panda_scene.json")
}

fn test_menagerie_ur5e() -> void {
    _menagerie_case("universal_robots_ur5e/scene.xml", "ur5e_scene.json")
}

fn test_menagerie_h1() -> void { _menagerie_case("unitree_h1/scene.xml", "h1_scene.json") }

fn test_menagerie_g1() -> void { _menagerie_case("unitree_g1/scene.xml", "g1_scene.json") }
