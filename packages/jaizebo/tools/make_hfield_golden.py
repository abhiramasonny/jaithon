"""Generate MuJoCo 4.0.1 goldens for height fields: tests/golden/collision/hfield_*.json (mj_collision contacts of
an hfield against every convex geom at random poses) and tests/golden/dynamics/hfield_drop.json (bodies dropped
onto a bumpy hfield). Run: uv run --project ~/Developer/envs/mujoco python packages/jaizebo/tools/make_hfield_golden.py"""

import json
import os

import mujoco
import numpy as np

HERE = os.path.dirname(__file__)
COLLISION = os.path.join(HERE, "..", "tests", "golden", "collision")
DYNAMICS = os.path.join(HERE, "..", "tests", "golden", "dynamics")
KINDS = ["sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh"]
NROW, NCOL = 11, 14
SIZE = [0.8, 0.6, 0.25, 0.1]
HPOS = [0.05, -0.03, 0.02]
HQUAT = [0.99, 0.06, -0.04, 0.1]


def fmt(v):
    return " ".join(repr(float(x)) for x in v)


def bumpy(rng, nrow, ncol, bumps):
    y, x = np.mgrid[0:nrow, 0:ncol]
    z = np.zeros((nrow, ncol))
    for _ in range(bumps):
        cx, cy = rng.uniform(0, ncol), rng.uniform(0, nrow)
        s = rng.uniform(1.0, 3.0)
        z += rng.uniform(-1, 1) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    z += rng.uniform(-0.15, 0.15, size=z.shape)
    return z.round(4)


def hfield_xml(name, nrow, ncol, size, elev):
    return f'<hfield name="{name}" nrow="{nrow}" ncol="{ncol}" size="{fmt(size)}" elevation="{fmt(elev.flatten())}"/>'


def rand_mesh(rng, n):
    radii = rng.uniform(0.08, 0.25, size=3)
    pts = rng.normal(size=(n, 3))
    pts /= np.linalg.norm(pts, axis=1)[:, None]
    return (pts * radii).round(6)


def rand_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def rand_size(rng, kind):
    r = lambda: float(rng.uniform(0.03, 0.3))
    if kind == "sphere":
        return [r(), 0.0, 0.0]
    if kind in ("capsule", "cylinder"):
        return [r(), r(), 0.0]
    if kind in ("box", "ellipsoid"):
        return [r(), r(), r()]
    return [0.0, 0.0, 0.0]


def geom_xml(kind, size, mesh, margin):
    attrs = f'type="{kind}" margin="{margin!r}"'
    if kind == "mesh":
        return f'<geom {attrs} mesh="m{mesh}"/>'
    n = {"sphere": 1, "capsule": 2, "cylinder": 2}.get(kind, 3)
    return f'<geom {attrs} size="{fmt(size[:n])}"/>'


def surface(data, lx, ly):
    c = int(np.clip(round((lx + SIZE[0]) / (2 * SIZE[0]) * (NCOL - 1)), 0, NCOL - 1))
    r = int(np.clip(round((ly + SIZE[1]) / (2 * SIZE[1]) * (NROW - 1)), 0, NROW - 1))
    return float(data[r * NCOL + c]) * SIZE[2]


def collide(m, d, pos, mat):
    d.geom_xpos[1] = pos
    d.geom_xmat[1] = mat
    mujoco.mj_collision(m, d)
    out = []
    for c in d.contact[: d.ncon]:
        assert (int(c.geom1), int(c.geom2)) == (0, 1)
        out.append([float(c.dist)] + [float(x) for x in c.pos] + [float(x) for x in c.frame[:3]])
    return out


def spread(m, d, pos, mat, contacts):
    """How far MuJoCo's own contacts move when the geom moves by 1e-12 (degenerate EPA faces jump); -1 if the count changes."""
    rng = np.random.default_rng(len(contacts))
    worst = [0.0] * len(contacts)
    for _ in range(8):
        moved = collide(m, d, pos + rng.normal(size=3) * 1e-12, mat)
        if len(moved) != len(contacts):
            return -1.0
        for i, (a, b) in enumerate(zip(moved, contacts)):
            worst[i] = max(worst[i], max(abs(x - y) for x, y in zip(a, b)))
    collide(m, d, pos, mat)
    return worst


def category(contacts):
    if not contacts:
        return "none"
    lo = min(c[0] for c in contacts)
    if lo >= 0:
        return "margin"
    return "shallow" if lo > -0.02 else "deep"


def collision(rng):
    elev = bumpy(rng, NROW, NCOL, 6)
    asset = hfield_xml("h", NROW, NCOL, SIZE, elev)
    hgeom = f'<geom name="hf" type="hfield" hfield="h" pos="{fmt(HPOS)}" quat="{fmt(HQUAT)}"/>'
    meshes = [rand_mesh(rng, n) for n in (6, 8, 9)]
    mesh_assets = "".join(
        f'<mesh name="m{i}" vertex="{fmt(v.flatten())}"/>' for i, v in enumerate(meshes)
    )
    base = mujoco.MjModel.from_xml_string(
        f"<mujoco><asset>{asset}</asset><worldbody>{hgeom}</worldbody></mujoco>"
    )
    data = base.hfield_data.astype(np.float64)
    hd = mujoco.MjData(base)
    mujoco.mj_kinematics(base, hd)
    hmat = hd.geom_xmat[0].reshape(3, 3)
    hpos = hd.geom_xpos[0].copy()
    mesh_out = None
    for kind in KINDS:
        quota = {"none": 0.1, "margin": 0.2, "shallow": 0.35, "deep": 0.35}
        n = 60
        have = {k: 0 for k in quota}
        cases = []
        tries = 0
        while len(cases) < n and tries < 200 * n:
            tries += 1
            margin = float(rng.choice([0.0, 0.0, 0.01, 0.03]))
            size = rand_size(rng, kind)
            mesh = int(rng.integers(len(meshes)))
            body = f"<body><freejoint/>{geom_xml(kind, size, mesh, margin)}</body>"
            xml = f"<mujoco><asset>{asset}{mesh_assets}</asset><worldbody>{hgeom}{body}</worldbody></mujoco>"
            m = mujoco.MjModel.from_xml_string(xml)
            d = mujoco.MjData(m)
            lx, ly = rng.uniform(-1.0, 1.0), rng.uniform(-0.75, 0.75)
            b = float(m.geom_rbound[1])
            lz = surface(data, lx, ly) + rng.uniform(-0.8 * b, 1.1 * b + 0.04)
            d.qpos[0:3] = hpos + hmat @ np.array([lx, ly, lz])
            d.qpos[3:7] = rand_quat(rng)
            mujoco.mj_kinematics(m, d)
            pos, mat = d.geom_xpos[1].copy(), d.geom_xmat[1].copy()
            contacts = collide(m, d, pos, mat)
            cat = category(contacts)
            if have[cat] >= quota[cat] * n and tries < 100 * n:
                continue
            have[cat] += 1
            cases.append(
                {
                    "margin": float(m.geom_margin[0] + m.geom_margin[1]),
                    "size": [float(x) for x in m.geom_size[1]],
                    "mesh": int(m.geom_dataid[1]) if kind == "mesh" else -1,
                    "pos": d.geom_xpos[1].tolist(),
                    "mat": d.geom_xmat[1].tolist(),
                    "contacts": contacts,
                    "spread": spread(m, d, pos, mat, contacts),
                }
            )
            if kind == "mesh" and mesh_out is None:
                mesh_out = []
                for k in range(m.nmesh):
                    va, vn = m.mesh_vertadr[k], m.mesh_vertnum[k]
                    mesh_out.append(
                        {"vert": m.mesh_vert[va : va + vn].flatten().tolist()}
                    )
        out = {
            "kind": KINDS.index(kind) + 2,
            "asset": asset,
            "hgeom": hgeom,
            "hfield_data": [float(x) for x in data],
            "hfield_pos": hpos.tolist(),
            "hfield_mat": hd.geom_xmat[0].tolist(),
            "hfield_rbound": float(base.geom_rbound[0]),
            "hfield_size": [float(x) for x in base.geom_size[0]],
            "meshes": mesh_out if kind == "mesh" else [],
            "cases": cases,
        }
        path = os.path.join(COLLISION, f"hfield_{kind}.json")
        with open(path, "w") as f:
            json.dump(out, f, separators=(",", ":"))
        ncon = [len(c["contacts"]) for c in cases]
        print(
            f"hfield-{kind}: {len(cases)} cases, max {max(ncon)} contacts, {have}, {os.path.getsize(path)} bytes"
        )


def drop_xml(rng):
    elev = bumpy(rng, 24, 24, 14)
    bodies = []
    specs = [
        ("sphere", "0.06", (-0.5, -0.4)),
        ("capsule", "0.03 0.08", (0.4, 0.45)),
        ("sphere", "0.07", (0.0, 0.0)),
        ("sphere", "0.05", (-0.45, 0.4)),
        ("capsule", "0.04 0.1", (0.45, -0.35)),
        ("capsule", "0.05 0.06", (0.0, 0.55)),
        ("ellipsoid", "0.05 0.07 0.04", (-0.1, -0.55)),
        ("ellipsoid", "0.07 0.05 0.04", (0.55, 0.05)),
    ]
    keys_qpos, keys_qvel = [], []
    for i, (kind, size, (x, y)) in enumerate(specs):
        q = rand_quat(rng)
        bodies.append(
            f'<body name="b{i}"><freejoint/><geom type="{kind}" size="{size}"/></body>'
        )
        keys_qpos += [x, y, 0.45 + 0.05 * i] + list(q)
        keys_qvel += list(rng.uniform(-0.6, 0.6, size=3)) + list(
            rng.uniform(-3, 3, size=3)
        )
    return (
        '<mujoco model="hfield_drop"><option timestep="0.002"/>'
        f"<asset>{hfield_xml('ground', 24, 24, [0.9, 0.9, 0.2, 0.05], elev)}</asset>"
        '<worldbody><geom name="ground" type="hfield" hfield="ground" quat="0.999 0 0.02 0.03"/>'
        + "".join(bodies)
        + f'</worldbody><keyframe><key qpos="{fmt(np.round(keys_qpos, 6))}" qvel="{fmt(np.round(keys_qvel, 6))}"/></keyframe></mujoco>'
    )


def trajectory(m, nsteps, every):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    frames = [{"qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "ncon": int(d.ncon)}]
    iters = 0
    maxcon = 0
    for k in range(nsteps):
        mujoco.mj_step(m, d)
        iters = max(iters, int(d.solver_niter[0]))
        maxcon = max(maxcon, int(d.ncon))
        if (k + 1) % every == 0:
            frames.append(
                {"qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "ncon": int(d.ncon)}
            )
    return {"max_iters": iters, "max_ncon": maxcon, "every": every, "frames": frames}


def dynamics(rng):
    xml = drop_xml(rng)
    m = mujoco.MjModel.from_xml_string(xml)
    traj = trajectory(m, 750, 10)
    path = os.path.join(DYNAMICS, "hfield_drop.json")
    with open(path, "w") as f:
        json.dump({"xml": xml, "traj": traj}, f, separators=(",", ":"))
    print(
        path,
        os.path.getsize(path),
        "max ncon",
        traj["max_ncon"],
        "max iters",
        traj["max_iters"],
    )


if __name__ == "__main__":
    collision(np.random.default_rng(20261204))
    dynamics(np.random.default_rng(20261205))
