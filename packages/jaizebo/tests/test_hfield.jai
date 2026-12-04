#: Height fields against MuJoCo 4.0.1 (tools/make_hfield_golden.py): loading, contacts against every convex geom and a
#: sphere and capsule drop, PNG height fields of every color type; box prisms hit MuJoCo's FMA-dependent EPA stop, so boxes get a bounded count and a settle test.
import std.math as math
import jaizebo.phys.kernels as kernels
from std.io import read_file
from std.json import parse
from std.test import assert_eq, assert_true
from jaizebo.phys.mjcf import load_mjcf, load_mjcf_string, MjcfLoader
from jaizebo.phys.multibody import Builder, Model, GEOM_HFIELD, JNT_FREE
from jaizebo.phys.world import World
from jaizebo.hfield_mesh import hfield_mesh_data
from jaizebo.scene_sync import render_geoms

let _DIR = "packages/jaizebo/tests/golden/"

fn _golden(kind: str) -> any { return parse(read_file(f"{_DIR}collision/hfield_{kind}.json")) }

fn _scene(g: any) -> Model {
    let b = load_mjcf_string(
        f"<mujoco><asset>{g["asset"]}</asset><worldbody>{g["hgeom"]}</worldbody></mujoco>"
    )
    let ids: list[int] = []
    for m in g["meshes"] { ids.push(b.add_mesh("", m["vert"].map(|x| float(x)), [])) }
    let body = b.add_body("probe", 0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("free", body, JNT_FREE)
    let geom = b.add_geom("probe", body, int(g["kind"]), [0.1, 0.1, 0.1])
    if ids.len() > 0 { geom.mesh = ids[0] }
    return b.build()
}

fn _contact_error(out: list[float], k: int, c: list[any]) -> float {
    var e = 0.0
    for i in 0..7 { e = max(e, math.fabs(out[7 * k + i] - float(c[i]))) }
    return e
}

fn _check(kind: str, tol: float, dist_tol: float, allowed_off: int = 0) -> void {
    let g = _golden(kind)
    let m = _scene(g)
    let xpos: list[float] = [0.0] * 6
    let xmat: list[float] = [0.0] * 18
    for k in 0..3 { xpos[k] = float(g["hfield_pos"][k]) }
    for k in 0..9 { xmat[k] = float(g["hfield_mat"][k]) }
    let out: list[float] = [0.0] * (7 * 64)
    let scratch: list[float] = [0.0] * kernels.SCRATCH_F
    let iscratch: list[int] = [0] * kernels.SCRATCH_I
    let bvh_adr: list[int] = [-1] * m.nmesh
    let bvh_box: list[float] = [0.0]
    let bvh_node: list[int] = [0]
    let before = __prim__.tier_stats()
    var worst = 0.0
    var worst_dist = 0.0
    var total = 0
    var unstable = 0
    var jumpy = 0
    var off = 0
    var fails: list[str] = []
    for (ci, c) in g["cases"].enumerate() {
        for k in 0..3 {
            m.geom_size[3 + k] = float(c["size"][k])
            xpos[3 + k] = float(c["pos"][k])
        }
        for k in 0..9 { xmat[9 + k] = float(c["mat"][k]) }
        if int(c["mesh"]) >= 0 { m.geom_dataid[1] = int(c["mesh"]) + 1 }
        let n = kernels.narrowphase(
            0,
            1,
            m.geom_type,
            m.geom_size,
            xpos,
            xmat,
            m.geom_dataid,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_vert,
            m.mesh_faceadr,
            m.mesh_facenum,
            m.mesh_face,
            float(c["margin"]),
            out,
            0,
            50,
            bvh_adr,
            bvh_box,
            bvh_node,
            scratch,
            iscratch
        )
        let golden: list[any] = c["contacts"]
        let spread = c["spread"]
        if spread is float {
            unstable += 1
            continue
        }
        if n != golden.len() {
            fails.push(f"case {ci}: {n} contacts, MuJoCo {golden.len()}")
            continue
        }
        total += n
        for (k, gc) in golden.enumerate() {
            if float(spread[k]) > tol {
                jumpy += 1
                continue
            }
            let e = _contact_error(out, k, gc)
            if e > tol {
                off += 1
                print(f"  case {ci} contact {k}: error {e}")
                continue
            }
            worst = max(worst, e)
            worst_dist = max(worst_dist, math.fabs(out[7 * k] - float(gc[0])))
        }
    }
    let after = __prim__.tier_stats()
    print(
        f"hfield-{kind}: {g["cases"].len()} cases, {total} contacts ({unstable} cases and {jumpy} contacts that MuJoCo moves under a 1e-12 shift skipped), {off} over {tol}, max error of the rest {worst} (dist {worst_dist})"
    )
    for f in fails[:5] { print("  " + f) }
    assert_eq(after[1], before[1], f"hfield-{kind}: narrowphase fell back to the interpreter")
    assert_eq(fails.len(), 0, f"hfield-{kind}")
    assert_true(off <= allowed_off, f"hfield-{kind}: {off} contacts off")
    assert_true(worst_dist <= dist_tol, f"hfield-{kind}: distance error {worst_dist}")
}

fn test_hfield_loads_like_mujoco() -> void {
    let g = _golden("sphere")
    let m = _scene(g)
    assert_eq(m.geom_type[0], GEOM_HFIELD)
    let h = 3 * m.mesh_vertadr[m.geom_dataid[0]]
    assert_eq(int(m.mesh_vert[h]), 11)
    assert_eq(int(m.mesh_vert[h + 1]), 14)
    let data: list[any] = g["hfield_data"]
    for (i, x) in data.enumerate() { assert_eq(m.mesh_vert[h + 6 + i], float(x), f"elevation {i}") }
    for k in 0..3 { assert_eq(m.geom_size[k], float(g["hfield_size"][k]), f"geom_size[{k}]") }
    assert_true(math.fabs(m.geom_rbound[0] - float(g["hfield_rbound"])) < 1e-15, "rbound")
    assert_eq(m.mesh_facenum[m.geom_dataid[0]], 0)
}

fn test_hfield_sphere_and_capsule_match_mujoco() -> void {
    _check("sphere", 1e-9, 1e-9)
    _check("capsule", 1e-9, 1e-9)
}

fn test_hfield_box_matches_mujoco() -> void { _check("box", 1e-9, 1e-9, 6) }

fn test_hfield_mesh_matches_mujoco() -> void { _check("mesh", 1e-9, 1e-9) }

fn test_hfield_ellipsoid_and_cylinder_match_mujoco() -> void {
    _check("ellipsoid", 1e-6, 1e-6)
    _check("cylinder", 5e-5, 1e-6, 1)
}

fn test_bodies_dropped_on_hfield_match_mujoco() -> void {
    let g = parse(read_file(f"{_DIR}dynamics/hfield_drop.json"))
    let w = World(load_mjcf_string(g["xml"]).build())
    let tr = g["traj"]
    let frames = tr["frames"]
    let every = int(tr["every"])
    for k in 0..w.model.nq { w.qpos[k] = float(frames[0]["qpos"][k]) }
    for k in 0..w.model.nv { w.qvel[k] = float(frames[0]["qvel"][k]) }
    var worst = 0.0
    var most = 0
    let before = __prim__.tier_stats()
    for f in frames[1:] {
        w.run(every)
        most = max(most, w.ncon)
        for k in 0..w.model.nq { worst = max(worst, math.fabs(w.qpos[k] - float(f["qpos"][k]))) }
    }
    print(f"hfield_drop: worst qpos error {worst}, up to {most} contacts")
    assert_eq(__prim__.tier_stats()[1], before[1], "the step fell back to the interpreter")
    assert_true(most > 8, "bodies rest on the hfield")
    assert_true(worst < 1e-8, f"hfield_drop: worst qpos error {worst}")
}

let _BOXES = """<mujoco><option timestep="0.002"/><asset>
<hfield name="bowl" nrow="6" ncol="7" size="0.6 0.5 0.15 0.05" elevation="
9 7 6 6 6 7 9  7 4 2 1 2 4 7  6 2 0 0 1 2 6  6 2 1 0 0 2 6  7 4 2 1 2 4 7  9 7 6 6 6 7 9"/></asset>
<worldbody><geom type="hfield" hfield="bowl"/>
<body pos="-0.2 -0.15 0.35" euler="20 10 0"><freejoint/><geom type="box" size="0.06 0.05 0.04"/></body>
<body pos="0.2 0.15 0.35" euler="0 30 45"><freejoint/><geom type="box" size="0.04 0.04 0.04"/></body>
<body pos="0.0 0.0 0.45" euler="80 0 0"><freejoint/><geom type="cylinder" size="0.05 0.03"/></body>
</worldbody></mujoco>"""

fn test_boxes_and_a_cylinder_settle_on_hfield() -> void {
    let w = World(load_mjcf_string(_BOXES).build())
    let before = __prim__.tier_stats()
    w.run(2000)
    assert_eq(__prim__.tier_stats()[1], before[1], "the step fell back to the interpreter")
    var ground = 0
    var deepest = 0.0
    for c in 0..w.ncon {
        let (g1, g2, dist, pos, frame) = w.contact(c)
        if g1 == 0 { ground += 1 }
        deepest = min(deepest, dist)
    }
    assert_true(ground >= 6, f"{ground} hfield contacts at rest")
    assert_true(deepest > -2e-3, f"penetration {deepest}")
    for k in 0..w.model.nv { assert_true(math.fabs(w.qvel[k]) < 0.1, f"qvel[{k}] = {w.qvel[k]}") }
    let rest: list[float] = [0.062, 0.044, 0.034]
    for b in 0..3 {
        assert_true(
            math.fabs(w.qpos[7 * b + 2] - rest[b]) < 1.5e-3,
            f"body {b} rests at {w.qpos[7 * b + 2]}"
        )
    }
}

fn test_geoms_on_a_skipped_hfield_file_are_skipped() -> void {
    let loader = MjcfLoader()
    let b = loader.load_string("""<mujoco><asset><hfield name="t" file="terrain.bin" size="1 1 0.1 0.1"/></asset>
<worldbody><geom type="hfield" hfield="t"/><body><freejoint/><geom type="sphere" size="0.1"/></body></worldbody></mujoco>""")
    assert_eq(b.geoms.len(), 1)
    assert_eq(loader.issues.len(), 2)
}

fn test_png_hfields_load_like_mujoco() -> void {
    let g = parse(read_file(f"{_DIR}hfield_png/golden.json"))
    for name in ["grey8", "grey16", "rgb8", "rgba16", "palette"] {
        let m = load_mjcf(f"{_DIR}hfield_png/{name}.xml").build()
        let h = 3 * m.mesh_vertadr[m.geom_dataid[0]]
        assert_eq(int(m.mesh_vert[h]), int(g[name]["nrow"]), f"{name} nrow")
        assert_eq(int(m.mesh_vert[h + 1]), int(g[name]["ncol"]), f"{name} ncol")
        let data: list[any] = g[name]["data"]
        for (i, x) in data.enumerate() {
            assert_eq(m.mesh_vert[h + 6 + i], float(x), f"{name} elevation {i}")
        }
    }
}

fn test_bodies_dropped_on_a_png_hfield_match_mujoco() -> void {
    let tr = parse(read_file(f"{_DIR}hfield_png/golden.json"))["drop"]
    let w = World(load_mjcf(f"{_DIR}hfield_png/drop.xml").build())
    let frames = tr["frames"]
    let every = int(tr["every"])
    for k in 0..w.model.nq { w.qpos[k] = float(frames[0]["qpos"][k]) }
    for k in 0..w.model.nv { w.qvel[k] = float(frames[0]["qvel"][k]) }
    var worst = 0.0
    var most = 0
    for f in frames[1:] {
        w.run(every)
        most = max(most, w.ncon)
        for k in 0..w.model.nq { worst = max(worst, math.fabs(w.qpos[k] - float(f["qpos"][k]))) }
    }
    assert_true(most > 4, "bodies rest on the hfield")
    assert_true(worst < 1e-8, f"png hfield drop: worst qpos error {worst}")
}

fn test_png_hfield_renders_as_a_closed_mesh_on_its_elevation() -> void {
    let m = load_mjcf(f"{_DIR}hfield_png/grey8.xml").build()
    assert_eq(render_geoms(m), [0])
    let id = m.geom_dataid[0]
    let h = 3 * m.mesh_vertadr[id]
    let nrow = int(m.mesh_vert[h])
    let ncol = int(m.mesh_vert[h + 1])
    let d = hfield_mesh_data(m, id)
    for r in 0..nrow {
        for c in 0..ncol {
            let k = r * ncol + c
            assert_eq(d.positions[3 * k + 2], m.mesh_vert[h + 4] * m.mesh_vert[h + 6 + k])
        }
    }
    let edges: dict[str, int] = {}
    for t in 0..d.indices.len() // 3 {
        for e in 0..3 {
            let a = d.indices[3 * t + e]
            let b = d.indices[3 * t + (e + 1) % 3]
            let pa = d.positions[3 * a:3 * a + 3]
            let pb = d.positions[3 * b:3 * b + 3]
            let key = if f"{pa}" < f"{pb}" { f"{pa}{pb}" } else { f"{pb}{pa}" }
            edges[key] = (edges.get(key) ?? 0) + 1
        }
    }
    for (key, n) in edges.items() { assert_eq(n, 2, f"edge {key} is used {n} times") }
}
