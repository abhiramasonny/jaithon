"""Generate tests/golden/collision/*.json: MuJoCo's mj_collision contacts for random poses of every primitive pair.
Run with the shared MuJoCo env: `uv run --project ~/Developer/envs/mujoco python packages/jaizebo/tools/make_collision_golden.py`."""

import json
import os

import mujoco
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "golden", "collision")
TYPES = ["plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh"]
CONVEX = {"ellipsoid", "cylinder", "mesh"}
ANALYTIC = {
    ("plane", "sphere"),
    ("plane", "capsule"),
    ("plane", "ellipsoid"),
    ("plane", "cylinder"),
    ("plane", "box"),
    ("plane", "mesh"),
    ("sphere", "sphere"),
    ("sphere", "capsule"),
    ("sphere", "cylinder"),
    ("sphere", "box"),
    ("capsule", "capsule"),
    ("capsule", "box"),
    ("box", "box"),
}
COUNTS = {
    ("box", "box"): 300,
    ("capsule", "box"): 220,
    ("capsule", "capsule"): 150,
    ("plane", "box"): 120,
}


def rand_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def snapped_quat(rng):
    axes = [np.eye(3)[i] * s for i in range(3) for s in (1, -1)]
    while True:
        x = axes[rng.integers(6)]
        y = axes[rng.integers(6)]
        if abs(np.dot(x, y)) < 0.5:
            break
    mat = np.column_stack([x, y, np.cross(x, y)])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat.flatten())
    if rng.random() < 0.5:
        q = q + rng.normal(scale=1e-3, size=4)
    return q / np.linalg.norm(q)


def orientation(rng):
    return snapped_quat(rng) if rng.random() < 0.3 else rand_quat(rng)


def rand_size(rng, kind):
    r = lambda: float(rng.uniform(0.05, 0.5))
    if kind in ("sphere",):
        return [r(), 0.0, 0.0]
    if kind in ("capsule", "cylinder"):
        return [r(), r(), 0.0]
    if kind in ("box", "ellipsoid"):
        return [r(), r(), r()]
    return [0.0, 0.0, 1.0]


def rand_mesh(rng, n):
    radii = rng.uniform(0.1, 0.4, size=3)
    pts = rng.normal(size=(n, 3))
    pts /= np.linalg.norm(pts, axis=1)[:, None]
    return (pts * radii).round(6)


def flat_mesh(sides, radius, half):
    ring = [(radius * np.cos(2 * np.pi * k / sides), radius * np.sin(2 * np.pi * k / sides)) for k in range(sides)]
    return np.array([(x, y, z) for z in (-half, half) for x, y in ring]).round(6)


def fmt(v):
    return " ".join(repr(float(x)) for x in v)


def geom_xml(kind, size, mesh, margin, pos=None, quat=None):
    attrs = f'type="{kind}" margin="{margin!r}"'
    if kind == "mesh":
        attrs += f' mesh="{mesh}"'
    elif kind == "plane":
        attrs += ' size="0 0 1"'
    else:
        n = {"sphere": 1, "capsule": 2, "cylinder": 2}.get(kind, 3)
        attrs += f' size="{fmt(size[:n])}"'
    if pos is not None:
        attrs += f' pos="{fmt(pos)}" quat="{fmt(quat)}"'
    return f"<geom {attrs}/>"


def model_xml(t1, t2, s1, s2, meshes, mesh_ids, margin, plane_pos, plane_quat):
    assets = "".join(
        f'<mesh name="m{i}" vertex="{fmt(v.flatten())}"/>' for i, v in enumerate(meshes)
    )
    bodies = []
    if t1 == "plane":
        bodies.append(geom_xml("plane", s1, None, margin, plane_pos, plane_quat))
    else:
        bodies.append(
            f"<body><freejoint/>{geom_xml(t1, s1, f'm{mesh_ids[0]}', margin)}</body>"
        )
    bodies.append(
        f"<body><freejoint/>{geom_xml(t2, s2, f'm{mesh_ids[1]}', margin)}</body>"
    )
    return f"<mujoco><asset>{assets}</asset><worldbody>{''.join(bodies)}</worldbody></mujoco>"


def bound(kind, size, mesh_r):
    if kind == "sphere":
        return size[0]
    if kind in ("capsule", "cylinder"):
        return size[0] + size[1]
    if kind in ("box", "ellipsoid"):
        return float(np.linalg.norm(size)) if kind == "box" else max(size)
    return mesh_r


def run_case(rng, t1, t2, meshes, mesh_r):
    margin = float(rng.choice([0.0, 0.0, 0.01, 0.05]))
    s1, s2 = rand_size(rng, t1), rand_size(rng, t2)
    mesh_ids = [int(rng.integers(len(meshes))) if meshes else 0, 0]
    if meshes:
        mesh_ids[1] = int(rng.integers(len(meshes)))
        if t1 == t2 == "mesh" and len(meshes) > 1:
            while mesh_ids[1] == mesh_ids[0]:
                mesh_ids[1] = int(rng.integers(len(meshes)))
    q1, q2 = orientation(rng), orientation(rng)
    mode = rng.random()
    if mode < 0.12:
        q2 = q1.copy() if rng.random() < 0.5 else q1 * np.array([1, 1, 1, 1])
        if rng.random() < 0.5:
            alt = np.zeros(4)
            mujoco.mju_mulQuat(alt, q1, np.array([0.0, 1.0, 0.0, 0.0]))
            q2 = alt
    p1 = rng.uniform(-0.3, 0.3, size=3).round(6)
    b1 = bound(t1, s1, mesh_r[mesh_ids[0]] if meshes else 0)
    b2 = bound(t2, s2, mesh_r[mesh_ids[1]] if meshes else 0)
    if t1 == "plane":
        n = np.zeros(3)
        mujoco.mju_rotVecQuat(n, np.array([0.0, 0.0, 1.0]), q1)
        h = rng.uniform(-b2, b2 + 0.06)
        tangent = rng.normal(size=3)
        tangent -= n * np.dot(n, tangent)
        p2 = p1 + n * h + tangent * rng.uniform(0, 0.5)
    else:
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        if mode > 0.95:
            d *= 0.0
        p2 = p1 + d * rng.uniform(0.0, 1.15) * (b1 + b2 + 0.05)
    p2 = p2.round(6)
    xml = model_xml(t1, t2, s1, s2, meshes, mesh_ids, margin, p1, q1)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    qa = 0
    if t1 != "plane":
        d.qpos[0:3], d.qpos[3:7] = p1, q1
        qa = 7
    d.qpos[qa : qa + 3], d.qpos[qa + 3 : qa + 7] = p2, q2
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    g1, g2 = 0, 1
    contacts = []
    for c in d.contact[: d.ncon]:
        assert (int(c.geom1), int(c.geom2)) == (g1, g2), (c.geom1, c.geom2)
        contacts.append(
            [float(c.dist)]
            + [float(x) for x in c.pos]
            + [float(x) for x in c.frame[:3]]
        )
    case = {
        "margin": 2.0 * margin,
        "size": [s1, s2],
        "mesh": [
            mesh_ids[0] if t1 == "mesh" else -1,
            mesh_ids[1] if t2 == "mesh" else -1,
        ],
        "pos": [d.geom_xpos[g].tolist() for g in (g1, g2)],
        "mat": [d.geom_xmat[g].tolist() for g in (g1, g2)],
        "contacts": contacts,
    }
    if t1 == "plane":
        case["size"][0] = [0.0, 0.0, 1.0]
    return case, m, mesh_ids


def category(case):
    c = case["contacts"]
    if not c:
        return "none"
    lo = min(x[0] for x in c)
    if lo >= 0:
        return "margin"
    return "shallow" if lo > -0.02 else "deep"


def generate(t1, t2, rng):
    n = COUNTS.get((t1, t2), 110 if (t1, t2) in ANALYTIC else 50)
    meshes, mesh_r, mesh_out = [], [], []
    if "mesh" in (t1, t2):
        sizes = [6, 8, 9, 14] if (t1, t2) != ("plane", "mesh") else [5, 6, 8, 9]
        meshes = [rand_mesh(rng, k) for k in sizes]
        if (t1, t2) == ("plane", "mesh"):
            meshes[2] = flat_mesh(4, 0.2, 0.15)
            meshes[3] = flat_mesh(6, 0.25, 0.1)
        mesh_r = [float(np.max(np.linalg.norm(v, axis=1))) * 1.2 for v in meshes]
    quota = {"none": 0.1, "margin": 0.25, "shallow": 0.35, "deep": 0.3}
    have = {k: 0 for k in quota}
    cases = []
    model = None
    tries = 0
    while len(cases) < n and tries < 200 * n:
        tries += 1
        case, m, _ = run_case(rng, t1, t2, meshes, mesh_r)
        cat = category(case)
        if have[cat] >= quota[cat] * n and tries < 100 * n:
            continue
        have[cat] += 1
        cases.append(case)
        if meshes and model is None:
            model = m
    if meshes:
        m = model
        for k in range(m.nmesh):
            va, vn = m.mesh_vertadr[k], m.mesh_vertnum[k]
            fa, fn = m.mesh_faceadr[k], m.mesh_facenum[k]
            mesh_out.append(
                {
                    "vert": m.mesh_vert[va : va + vn].flatten().tolist(),
                    "face": m.mesh_face[fa : fa + fn].flatten().tolist(),
                }
            )
    return {
        "pair": [TYPES.index(t1), TYPES.index(t2)],
        "meshes": mesh_out,
        "cases": cases,
    }, have


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(20261203)
    kinds = ["plane", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh"]
    for i, t1 in enumerate(kinds):
        for t2 in kinds[i:]:
            if t2 == "plane":
                continue
            data, have = generate(t1, t2, rng)
            path = os.path.join(OUT, f"{t1}_{t2}.json")
            with open(path, "w") as f:
                json.dump(data, f, separators=(",", ":"))
            ncon = [len(c["contacts"]) for c in data["cases"]]
            print(
                f"{t1}-{t2}: {len(ncon)} cases, max {max(ncon)} contacts, {have}, {os.path.getsize(path)} bytes"
            )


if __name__ == "__main__":
    main()
