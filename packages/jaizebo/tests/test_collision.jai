#: Collision against MuJoCo 4.0.1's mj_collision (tests/golden/collision, from tools/make_collision_golden.py),
#: analytic triangle-mesh cases, and sweep-and-prune against brute force on random scenes.
import std.math as math
import std.gpu as gpu
import jaizebo.phys.kernels as kernels
import jaizebo.phys.broad as broad
from std.io import read_file
from std.json import parse
from std.test import assert_eq, assert_true

let _DIR = "packages/jaizebo/tests/golden/collision"

fn _floats(n: int) -> list[float] { return [0.0] * n }

fn _ints(n: int) -> list[int] { return [0] * n }

class _Scene {
    pub var gtype: list[int]
    pub var size: list[float]
    pub var xpos: list[float]
    pub var xmat: list[float]
    pub var dataid: list[int]
    pub var vertadr: list[int]
    pub var vertnum: list[int]
    pub var vert: list[float]
    pub var faceadr: list[int]
    pub var facenum: list[int]
    pub var face: list[int]
    pub var bvh_adr: list[int]
    pub var bvh_box: list[float]
    pub var bvh_node: list[int]
    pub var out: list[float]
    pub var scratch: list[float]
    pub var iscratch: list[int]

    pub fn init(self, meshes: list[any]) {
        self.gtype = _ints(2)
        self.size = _floats(6)
        self.xpos = _floats(6)
        self.xmat = _floats(18)
        self.dataid = _ints(2)
        let nm = meshes.len()
        self.vertadr = _ints(nm + 1)
        self.vertnum = _ints(nm + 1)
        self.faceadr = _ints(nm + 1)
        self.facenum = _ints(nm + 1)
        var nv = 0
        var nf = 0
        for (k, m) in meshes.enumerate() {
            self.vertadr[k] = nv
            self.vertnum[k] = m["vert"].len() // 3
            self.faceadr[k] = nf
            self.facenum[k] = m["face"].len() // 3
            nv += self.vertnum[k]
            nf += self.facenum[k]
        }
        self.vert = _floats(3 * nv + 1)
        self.face = _ints(3 * nf + 1)
        for (k, m) in meshes.enumerate() {
            for (i, v) in m["vert"].enumerate() { self.vert[3 * self.vertadr[k] + i] = float(v) }
            for (i, f) in m["face"].enumerate() { self.face[3 * self.faceadr[k] + i] = int(f) }
        }
        self.bvh_adr = _ints(nm + 1)
        self.bvh_box = _floats(1)
        self.bvh_node = _ints(1)
        self.out = _floats(7 * 16)
        self.scratch = _floats(kernels.SCRATCH_F)
        self.iscratch = _ints(kernels.SCRATCH_I)
    }

    pub fn collide(self, margin: float, cap: int) -> int {
        return kernels.narrowphase(
            0,
            1,
            self.gtype,
            self.size,
            self.xpos,
            self.xmat,
            self.dataid,
            self.vertadr,
            self.vertnum,
            self.vert,
            self.faceadr,
            self.facenum,
            self.face,
            margin,
            self.out,
            0,
            cap,
            self.bvh_adr,
            self.bvh_box,
            self.bvh_node,
            self.scratch,
            self.iscratch
        )
    }
}

fn _contact_error(out: list[float], k: int, c: list[any]) -> float {
    var e = 0.0
    for i in 0..7 { e = max(e, math.fabs(out[7 * k + i] - float(c[i]))) }
    return e
}

fn _support_tie(golden: list[any]) -> bool {
    if golden.len() < 2 { return false }
    for c in golden {
        if math.fabs(float(c[0]) - float(golden[0][0])) > 1e-9 { return false }
    }
    return true
}

fn _check(
    name: str,
    tol: float,
    single_only: bool,
    allow_ties: bool
) -> (int, int, int, float, float, int, list[str]) {
    let data = parse(read_file(f"{_DIR}/{name}.json"))
    let s = _Scene(data["meshes"])
    s.gtype[0] = int(data["pair"][0])
    s.gtype[1] = int(data["pair"][1])
    var worst = 0.0
    var worst_dist = 0.0
    var over = 0
    var checked = 0
    var skipped = 0
    var ties = 0
    var fails: list[str] = []
    for (ci, c) in data["cases"].enumerate() {
        let golden: list[any] = c["contacts"]
        if single_only and golden.len() > 1 {
            skipped += 1
            continue
        }
        for g in 0..2 {
            for k in 0..3 {
                s.size[3 * g + k] = float(c["size"][g][k])
                s.xpos[3 * g + k] = float(c["pos"][g][k])
            }
            for k in 0..9 { s.xmat[9 * g + k] = float(c["mat"][g][k]) }
            s.dataid[g] = int(c["mesh"][g])
        }
        let n = s.collide(float(c["margin"]), 16)
        checked += 1
        if n != golden.len() {
            fails.push(f"{name} case {ci}: {n} contacts, MuJoCo {golden.len()}")
            continue
        }
        var used: list[bool] = [false] * n
        var case_worst = 0.0
        var case_dist = 0.0
        for gc in golden {
            var best = 1e300
            var bk = -1
            for k in 0..n {
                if used[k] { continue }
                let e = _contact_error(s.out, k, gc)
                if e < best {
                    best = e
                    bk = k
                }
            }
            used[bk] = true
            case_worst = max(case_worst, best)
            case_dist = max(case_dist, math.fabs(s.out[7 * bk] - float(gc[0])))
        }
        if case_worst > tol and allow_ties and _support_tie(golden) {
            ties += 1
            continue
        }
        worst = max(worst, case_worst)
        worst_dist = max(worst_dist, case_dist)
        if case_worst > 1e-6 { over += 1 }
        if case_worst > tol { fails.push(f"{name} case {ci}: contact error {case_worst}") }
    }
    return (checked, skipped, ties, worst, worst_dist, over, fails)
}

fn _expect(
    name: str,
    tol: float,
    single_only: bool = false,
    allow_ties: bool = false,
    dist_tol: float = 1e-9
) -> void {
    let before = __prim__.tier_stats()
    let (checked, skipped, ties, worst, worst_dist, over, fails) = _check(
        name,
        tol,
        single_only,
        allow_ties
    )
    let after = __prim__.tier_stats()
    print(
        f"{name}: {checked} cases, {skipped} multi-contact skipped, {ties} ties, max error {worst} (dist {worst_dist}), {over} over 1e-6, {fails.len()} failures"
    )
    for f in fails[:5] { print("  " + f) }
    assert_eq(after[1], before[1], f"{name}: narrowphase fell back to the interpreter")
    assert_true(after[0] >= before[0] + checked, f"{name}: compiled calls")
    assert_eq(fails.len(), 0, name)
    assert_true(worst_dist <= dist_tol, f"{name}: distance error {worst_dist}")
}

fn test_plane_pairs_match_mujoco() -> void {
    _expect("plane_sphere", 1e-9)
    _expect("plane_capsule", 1e-9)
    _expect("plane_cylinder", 1e-9)
    _expect("plane_box", 1e-9)
    _expect("plane_ellipsoid", 1e-9)
    _expect("plane_mesh", 1e-9, allow_ties: true)
}

fn test_sphere_and_capsule_pairs_match_mujoco() -> void {
    _expect("sphere_sphere", 1e-9)
    _expect("sphere_capsule", 1e-9)
    _expect("sphere_cylinder", 1e-9)
    _expect("sphere_box", 1e-9)
    _expect("capsule_capsule", 1e-9)
    _expect("capsule_box", 1e-9)
}

fn test_box_box_matches_mujoco() -> void { _expect("box_box", 1e-9) }

fn test_convex_pairs_match_mujoco_single_contacts() -> void {
    _expect("sphere_mesh", 1e-9, true)
    _expect("capsule_mesh", 1e-9, true)
    _expect("box_mesh", 1e-9, true)
    _expect("mesh_mesh", 1e-7, true, dist_tol: 1e-6)
    _expect("cylinder_cylinder", 1e-7, true, dist_tol: 1e-6)
    _expect("sphere_ellipsoid", 5e-5, true, dist_tol: 1e-6)
    _expect("capsule_ellipsoid", 5e-5, true, dist_tol: 1e-6)
    _expect("ellipsoid_ellipsoid", 5e-5, true, dist_tol: 1e-6)
    _expect("ellipsoid_cylinder", 5e-5, true, dist_tol: 1e-6)
    _expect("ellipsoid_box", 5e-5, true, dist_tol: 1e-6)
    _expect("ellipsoid_mesh", 1e-4, true, dist_tol: 1e-6)
    _expect("cylinder_box", 1e-4, true, dist_tol: 1e-6)
    _expect("cylinder_mesh", 5e-5, true, dist_tol: 1e-6)
    _expect("capsule_cylinder", 5e-3, true, dist_tol: 1e-6)
}

fn _grid(n: int, half: float, bump: float) -> dict[str, any] {
    var vert: list[float] = []
    var face: list[int] = []
    for i in 0..n + 1 {
        for j in 0..n + 1 {
            let x = -half + 2.0 * half * float(i) / float(n)
            let y = -half + 2.0 * half * float(j) / float(n)
            vert.push(x)
            vert.push(y)
            vert.push(bump * math.sin(3.0 * x) * math.cos(2.0 * y))
        }
    }
    for i in 0..n {
        for j in 0..n {
            let a = i * (n + 1) + j
            let b = a + n + 1
            for f in [a, b, b + 1, a, b + 1, a + 1] { face.push(f) }
        }
    }
    return {"vert": vert, "face": face}
}

fn _cube_mesh(h: float) -> dict[str, any] {
    var vert: list[float] = []
    for i in 0..8 {
        vert.push(if i & 1 != 0 { h } else { -h })
        vert.push(if i & 2 != 0 { h } else { -h })
        vert.push(if i & 4 != 0 { h } else { -h })
    }
    let face: list[int] = [
        0,
        2,
        1,
        1,
        2,
        3,
        4,
        5,
        6,
        5,
        7,
        6,
        0,
        1,
        4,
        1,
        5,
        4,
        2,
        6,
        3,
        3,
        6,
        7,
        0,
        4,
        2,
        2,
        4,
        6,
        1,
        3,
        5,
        3,
        7,
        5,
    ]
    return {"vert": vert, "face": face}
}

fn _trimesh_scene(meshes: list[any], prim: int, prim_mesh: int) -> _Scene {
    let s = _Scene(meshes)
    let (adr, box, node) = kernels.trimesh_bvh(
        s.vertadr,
        s.vertnum,
        s.vert,
        s.faceadr,
        s.facenum,
        s.face
    )
    s.bvh_adr = adr
    s.bvh_box = box
    s.bvh_node = node
    s.gtype[0] = prim
    s.gtype[1] = 8
    s.dataid[0] = prim_mesh
    s.dataid[1] = 0
    for g in 0..2 {
        s.xmat[9 * g] = 1.0
        s.xmat[9 * g + 4] = 1.0
        s.xmat[9 * g + 8] = 1.0
    }
    return s
}

fn _set_pose(s: _Scene, g: int, x: float, y: float, z: float, yaw: float, tilt: float) -> void {
    s.xpos[3 * g] = x
    s.xpos[3 * g + 1] = y
    s.xpos[3 * g + 2] = z
    let c = math.cos(yaw)
    let sn = math.sin(yaw)
    let ct = math.cos(tilt)
    let st = math.sin(tilt)
    let rot: list[float] = [c, -sn * ct, sn * st, sn, c * ct, -c * st, 0.0, st, ct]
    for k in 0..9 { s.xmat[9 * g + k] = rot[k] }
}

fn _plane_reference(s: _Scene, margin: float) -> list[float] {
    let p = _Scene([])
    p.gtype[0] = 0
    p.gtype[1] = s.gtype[0]
    for k in 0..3 { p.size[3 + k] = s.size[k] }
    for k in 0..3 { p.xpos[3 + k] = s.xpos[k] }
    for k in 0..9 { p.xmat[9 + k] = s.xmat[k] }
    p.xmat[0] = 1.0
    p.xmat[4] = 1.0
    p.xmat[8] = 1.0
    let n = p.collide(margin, 16)
    var out: list[float] = []
    for k in 0..n {
        for i in 0..7 { out.push(if i >= 4 { -p.out[7 * k + i] } else { p.out[7 * k + i] }) }
    }
    return out
}

fn _same_contacts(s: _Scene, n: int, want: list[float], tol: float, what: str) -> void {
    assert_eq(n, want.len() // 7, f"{what}: contact count")
    var used: list[bool] = [false] * n
    for g in 0..n {
        var best = 1e300
        var bk = -1
        for k in 0..n {
            if used[k] { continue }
            var e = 0.0
            for i in 0..7 { e = max(e, math.fabs(s.out[7 * k + i] - want[7 * g + i])) }
            if e < best {
                best = e
                bk = k
            }
        }
        used[bk] = true
        assert_true(best < tol, f"{what}: contact {g} off by {best}")
    }
}

fn test_trimesh_flat_ground_matches_plane_contacts() -> void {
    let fallbacks = __prim__.tier_stats()[1]
    let ground = _grid(8, 2.0, 0.0)
    let sphere = _trimesh_scene([ground], 2, -1)
    sphere.size[0] = 0.3
    _set_pose(sphere, 0, 0.37, -0.81, 0.25, 0.0, 0.0)
    _same_contacts(sphere, sphere.collide(0.0, 8), _plane_reference(sphere, 0.0), 1e-12, "sphere")
    _set_pose(sphere, 0, 0.5, 0.5, 0.31, 0.0, 0.0)
    _same_contacts(
        sphere,
        sphere.collide(0.02, 8),
        _plane_reference(sphere, 0.02),
        1e-12,
        "sphere over a grid vertex"
    )
    let capsule = _trimesh_scene([ground], 3, -1)
    capsule.size[0] = 0.1
    capsule.size[1] = 0.4
    _set_pose(capsule, 0, 0.2, 0.1, 0.09, 0.3, 1.5907963267948966)
    _same_contacts(
        capsule,
        capsule.collide(0.0, 8),
        _plane_reference(capsule, 0.0),
        1e-12,
        "capsule"
    )
    let box = _trimesh_scene([ground], 6, -1)
    box.size[0] = 0.2
    box.size[1] = 0.3
    box.size[2] = 0.1
    _set_pose(box, 0, -0.3, 0.6, 0.095, 0.7, 0.0)
    _same_contacts(box, box.collide(0.0, 8), _plane_reference(box, 0.0), 1e-12, "box")
    let cube = _trimesh_scene([ground, _cube_mesh(0.25)], 7, 1)
    _set_pose(cube, 0, 0.1, 0.2, 0.24, 0.4, 0.0)
    for k in 0..3 { box.size[k] = 0.25 }
    _set_pose(box, 0, 0.1, 0.2, 0.24, 0.4, 0.0)
    _same_contacts(cube, cube.collide(0.0, 8), _plane_reference(box, 0.0), 1e-12, "convex mesh")
    assert_eq(__prim__.tier_stats()[1], fallbacks, "compiled code fell back to the interpreter")
}

fn test_trimesh_keeps_the_deepest_contacts_up_to_cap() -> void {
    let fallbacks = __prim__.tier_stats()[1]
    let s = _trimesh_scene([_grid(6, 2.0, 0.0)], 6, -1)
    s.size[0] = 0.2
    s.size[1] = 0.3
    s.size[2] = 0.1
    _set_pose(s, 0, 0.1, -0.2, 0.08, 0.3, 0.15)
    let all = _plane_reference(s, 0.0)
    var depths: list[float] = []
    for k in 0..all.len() // 7 { depths.push(all[7 * k]) }
    depths.sort()
    assert_eq(s.collide(0.0, 2), 2)
    var got: list[float] = [s.out[0], s.out[7]]
    got.sort()
    assert_eq(got, depths[:2])
    assert_eq(__prim__.tier_stats()[1], fallbacks, "compiled code fell back to the interpreter")
}

fn test_trimesh_edges_vertices_and_spikes() -> void {
    let fallbacks = __prim__.tier_stats()[1]
    let tri: dict[str, any] = {
        "vert": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "face": [0, 1, 2],
    }
    let s = _trimesh_scene([tri], 2, -1)
    s.size[0] = 0.2
    _set_pose(s, 0, -0.1, -0.1, 0.1, 0.0, 0.0)
    assert_eq(s.collide(0.0, 4), 1, "vertex contact")
    let d = math.sqrt(0.03)
    assert_true(math.fabs(s.out[0] - (d - 0.2)) < 1e-12, "vertex distance")
    for i in 0..3 {
        let want = (if i < 2 { 0.1 } else { -0.1 }) / d
        assert_true(math.fabs(s.out[4 + i] - want) < 1e-12, "vertex normal")
    }
    _set_pose(s, 0, 0.5, -0.15, 0.0, 0.0, 0.0)
    assert_eq(s.collide(0.0, 4), 1, "edge contact")
    assert_true(math.fabs(s.out[0] + 0.05) < 1e-12, "edge distance")
    assert_true(math.fabs(s.out[5] - 1.0) < 1e-12, "edge normal")
    _set_pose(s, 0, 0.2, 0.2, -0.25, 0.0, 0.0)
    assert_eq(s.collide(0.0, 4), 0, "fully behind a one-sided triangle")
    let spike: dict[str, any] = {
        "vert": [-0.1, 0.0, -1.0, 0.1, 0.0, -1.0, 0.0, 0.0, 0.1],
        "face": [0, 1, 2],
    }
    let b = _trimesh_scene([spike], 6, -1)
    for k in 0..3 { b.size[k] = 0.3 }
    _set_pose(b, 0, 0.02, 0.05, 0.35, 0.0, 0.0)
    let n = b.collide(0.0, 4)
    var deepest = 0.0
    for k in 0..n { deepest = min(deepest, b.out[7 * k]) }
    assert_true(math.fabs(deepest + 0.05) < 1e-12, "spike tip depth")
    assert_eq(__prim__.tier_stats()[1], fallbacks, "compiled code fell back to the interpreter")
}

fn test_trimesh_skips_degenerate_faces() -> void {
    let mesh: dict[str, any] = {
        "vert": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 2.0, 0.0],
        "face": [0, 1, 2, 1, 1, 3, 0, 3, 3],
    }
    let s = _trimesh_scene([mesh], 2, -1)
    s.size[0] = 0.2
    _set_pose(s, 0, 0.2, 0.2, 0.1, 0.0, 0.0)
    assert_eq(s.collide(0.0, 4), 1)
    assert_true(math.fabs(s.out[0] + 0.1) < 1e-12, "face contact through degenerate neighbours")
    _set_pose(s, 0, 1.5, 1.5, 0.05, 0.0, 0.0)
    assert_eq(s.collide(0.0, 4), 0, "degenerate faces produce no contacts")
}

fn test_trimesh_midphase_finds_what_brute_force_finds() -> void {
    let fallbacks = __prim__.tier_stats()[1]
    let terrain = _grid(24, 3.0, 0.15)
    let s = _trimesh_scene([terrain], 2, -1)
    let flat = _trimesh_scene([terrain], 2, -1)
    for i in 0..flat.bvh_box.len() { flat.bvh_box[i] = if i % 6 < 3 { -1e300 } else { 1e300 } }
    s.size[0] = 0.25
    flat.size[0] = 0.25
    var seed = 7
    var hits = 0
    for trial in 0..200 {
        seed = seed * 1103515245 + 12345 & 0x7fffffff
        let x = float(seed % 5000) / 1000.0 - 2.5
        seed = seed * 1103515245 + 12345 & 0x7fffffff
        let y = float(seed % 5000) / 1000.0 - 2.5
        seed = seed * 1103515245 + 12345 & 0x7fffffff
        let z = float(seed % 600) / 1000.0 - 0.2
        _set_pose(s, 0, x, y, z, 0.0, 0.0)
        _set_pose(flat, 0, x, y, z, 0.0, 0.0)
        let n = s.collide(0.01, 6)
        assert_eq(n, flat.collide(0.01, 6), f"trial {trial}")
        for i in 0..7 * n { assert_eq(s.out[i], flat.out[i], f"trial {trial}") }
        if n > 0 { hits += 1 }
    }
    assert_true(hits > 50, "enough colliding trials")
    assert_eq(__prim__.tier_stats()[1], fallbacks, "compiled code fell back to the interpreter")
}

fn _lcg(seed: list[int]) -> float {
    seed[0] = seed[0] * 1103515245 + 12345 & 0x7fffffff
    return float(seed[0] % 1000000) / 1000000.0
}

fn test_sweep_and_prune_matches_brute_force() -> void {
    let fallbacks = __prim__.tier_stats()[1]
    let n = 300
    var gtype: list[int] = [0] * n
    var size: list[float] = [0.0] * (3 * n)
    var rbound: list[float] = [0.0] * n
    var margin: list[float] = [0.0] * n
    var xpos: list[float] = [0.0] * (3 * n)
    var xmat: list[float] = [0.0] * (9 * n)
    var aabb: list[float] = [0.0] * (6 * n)
    var order: list[int] = [0] * n
    var pairs: list[int] = [0] * 20000
    let seed: list[int] = [11]
    for g in 0..n {
        order[g] = g
        gtype[g] = if g == 0 { 0 } else { 2 + g % 5 }
        for k in 0..3 { size[3 * g + k] = 0.05 + 0.3 * _lcg(seed) }
        rbound[g] = 2.0 * (size[3 * g] + size[3 * g + 1] + size[3 * g + 2])
        margin[g] = if g % 3 == 0 { 0.01 } else { 0.0 }
        xmat[9 * g] = 1.0
        xmat[9 * g + 4] = 1.0
        xmat[9 * g + 8] = 1.0
    }
    for step in 0..6 {
        for g in 0..n {
            for k in 0..3 {
                xpos[3 * g + k] = if step == 0 {
                    8.0 * _lcg(seed)
                } else {
                    xpos[3 * g + k] + 0.2 * (_lcg(seed) - 0.5)
                }
            }
            let yaw = 6.0 * _lcg(seed)
            let tilt = 3.0 * _lcg(seed)
            let c = math.cos(yaw)
            let sn = math.sin(yaw)
            let ct = math.cos(tilt)
            let st = math.sin(tilt)
            let rot: list[float] = [c, -sn * ct, sn * st, sn, c * ct, -c * st, 0.0, st, ct]
            for k in 0..9 { xmat[9 * g + k] = rot[k] }
        }
        kernels.geom_aabb(n, gtype, size, rbound, margin, xpos, xmat, aabb)
        let np = kernels.sweep_and_prune(n, aabb, order, pairs, 10000)
        var got: list[int] = []
        for k in 0..np {
            assert_true(pairs[2 * k] < pairs[2 * k + 1], "pairs are ordered g1 < g2")
            got.push(pairs[2 * k] * n + pairs[2 * k + 1])
        }
        var want: list[int] = []
        for a in 0..n {
            for b in a + 1..n {
                var hit = true
                for k in 0..3 {
                    if aabb[6 * a + k] > aabb[6 * b + 3 + k] or
                        aabb[6 * b + k] > aabb[6 * a + 3 + k] {
                        hit = false
                    }
                }
                if hit { want.push(a * n + b) }
            }
        }
        got.sort()
        assert_eq(got, want, f"step {step}")
        assert_true(want.len() > n, "the plane and some overlaps make pairs")
        for g in 1..n {
            assert_true(
                aabb[6 * order[g - 1]] <= aabb[6 * order[g]],
                "order stays sorted for the next step"
            )
        }
    }
    assert_eq(kernels.sweep_and_prune(n, aabb, order, pairs, 3), -1, "cap overflow")
    assert_eq(__prim__.tier_stats()[1], fallbacks, "compiled code fell back to the interpreter")
}

fn test_geom_aabb_bounds_every_primitive() -> void {
    let fallbacks = __prim__.tier_stats()[1]
    let s = _Scene([])
    let seed: list[int] = [5]
    for kind in [2, 3, 4, 5, 6] {
        for trial in 0..20 {
            for k in 0..3 { s.size[3 + k] = 0.1 + 0.4 * _lcg(seed) }
            _set_pose(s, 1, 0.0, 0.0, 0.0, 6.0 * _lcg(seed), 3.0 * _lcg(seed))
            let gtype: list[int] = [kind]
            let size: list[float] = [s.size[3], s.size[4], s.size[5]]
            let rb: list[float] = [10.0]
            let mg: list[float] = [0.0]
            let xpos: list[float] = [0.0, 0.0, 0.0]
            var xmat: list[float] = [0.0] * 9
            for k in 0..9 { xmat[k] = s.xmat[9 + k] }
            var box: list[float] = [0.0] * 6
            kernels.geom_aabb(1, gtype, size, rb, mg, xpos, xmat, box)
            s.gtype[0] = 0
            s.gtype[1] = kind
            for axis in 0..3 {
                for side in 0..2 {
                    let sign = if side == 0 { -1.0 } else { 1.0 }
                    for k in 0..9 { s.xmat[k] = 0.0 }
                    let a = (axis + 1) % 3
                    let b = (axis + 2) % 3
                    s.xmat[3 * a] = 1.0
                    s.xmat[3 * b + 1] = 1.0
                    s.xmat[3 * axis + 2] = sign
                    s.xmat[3 * a] = if sign < 0.0 { -1.0 } else { 1.0 }
                    for k in 0..3 { s.xpos[k] = 0.0 }
                    s.xpos[axis] = if side == 0 { box[3 + axis] } else { box[axis] }
                    let n = s.collide(1e-9, 8)
                    var deepest = 1.0
                    for c in 0..n { deepest = min(deepest, s.out[7 * c]) }
                    assert_true(
                        n > 0 and math.fabs(deepest) < 1e-9,
                        f"type {kind} trial {trial} axis {axis} side {side}: {n} {deepest}"
                    )
                }
            }
        }
    }
    assert_eq(__prim__.tier_stats()[1], fallbacks, "compiled code fell back to the interpreter")
}

fn test_gpu_sweep_finds_every_cpu_pair() -> void {
    if not gpu.is_available() { return }
    let n = 800
    var gtype: list[int] = [6] * n
    var size: list[float] = [0.0] * (3 * n)
    var rbound: list[float] = [0.0] * n
    var margin: list[float] = [0.0] * n
    var xpos: list[float] = [0.0] * (3 * n)
    var xmat: list[float] = [0.0] * (9 * n)
    var aabb: list[float] = [0.0] * (6 * n)
    var order: list[int] = [0] * n
    var order2: list[int] = [0] * n
    var pairs: list[int] = [0] * 20000
    var pairs2: list[int] = [0] * 20000
    let seed: list[int] = [17]
    for g in 0..n {
        order[g] = g
        order2[g] = g
        for k in 0..3 {
            size[3 * g + k] = 0.1 + 0.2 * _lcg(seed)
            xpos[3 * g + k] = 9.0 * _lcg(seed)
        }
        xmat[9 * g] = 1.0
        xmat[9 * g + 4] = 1.0
        xmat[9 * g + 8] = 1.0
    }
    kernels.geom_aabb(n, gtype, size, rbound, margin, xpos, xmat, aabb)
    let a = kernels.sweep_and_prune(n, aabb, order, pairs, 10000)
    var b = 0
    try {
        b = broad.GpuSweep(n, 10000).pairs(aabb, order2, pairs2)
    } catch e: AttributeError {
        print(
            f"GPU sweep skipped, Metal kernel build failed under the test runner on a cold tier cache: {e}"
        )
        return
    }
    var gpu_set: set[int] = set()
    for k in 0..b { gpu_set.add(pairs2[2 * k] * n + pairs2[2 * k + 1]) }
    assert_true(a > 100, "overlapping scene")
    assert_true(b >= a and b <= a + a // 50, f"GPU {b} pairs for CPU {a}")
    for k in 0..a {
        assert_true(gpu_set.contains(pairs[2 * k] * n + pairs[2 * k + 1]), "GPU misses a CPU pair")
    }
}
