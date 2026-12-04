"""MuJoCo oracle for jaiZebo's smooth dynamics and constraint pipeline: per-model intermediates at random states and short trajectories.

Run: uv run --project ~/Developer/envs/mujoco python packages/jaizebo/tools/make_dynamics_golden.py
"""

import json
import os
import sys

import mujoco
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "golden", "dynamics")
MENAGERIE = os.path.expanduser("~/Developer/forks/mujoco_menagerie")

CHAIN = """<mujoco model="chain"><compiler angle="radian"/><option timestep="0.002" integrator="Euler"/>
<worldbody>
 <body name="a" pos="0.1 0.2 1.0" quat="0.9 0.1 0.2 0.3">
  <inertial pos="0.01 0.02 -0.1" quat="0.8 0.3 0.1 0.2" mass="1.3" diaginertia="0.03 0.02 0.01"/>
  <joint name="j1" type="hinge" axis="0 1 0" pos="0 0 0.05" damping="0.3" armature="0.02"/>
  <body name="b" pos="0 0.1 -0.3" quat="0.7 0.7 0 0">
   <inertial pos="0 0 -0.12" mass="0.7" diaginertia="0.01 0.012 0.004"/>
   <joint name="j2" type="hinge" axis="1 0.3 0" pos="0.02 0 0"/>
   <joint name="j3" type="slide" axis="0 0 1" stiffness="20" springref="0.05"/>
   <body name="c" pos="0 0 -0.25">
    <inertial pos="0.03 0 -0.05" quat="1 0.2 0 0" mass="0.4" diaginertia="0.004 0.003 0.002"/>
    <joint name="j4" type="ball" pos="0 0 0.02" damping="0.1"/>
   </body>
  </body>
 </body>
 <body name="f" pos="1 0 2">
  <inertial pos="0.05 0 0" quat="0.9 0 0.4 0.1" mass="2.0" diaginertia="0.05 0.04 0.03"/>
  <freejoint/>
  <body name="g" pos="0.3 0 0">
   <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.005 0.005 0.001"/>
   <joint name="j5" type="hinge" axis="0 0 1" damping="0.05"/>
  </body>
 </body>
</worldbody></mujoco>"""

PENDULUM = """<mujoco model="pendulum"><option timestep="0.001" integrator="Euler"/>
<worldbody><body name="p" pos="0 0 1"><joint name="hinge" type="hinge" axis="0 1 0"/>
<inertial pos="0 0 -0.5" mass="1" diaginertia="0.01 0.01 0.001"/></body></worldbody></mujoco>"""

DOUBLE = """<mujoco model="double_pendulum"><option timestep="0.001" integrator="Euler"/>
<worldbody><body name="p1" pos="0 0 2"><joint name="h1" type="hinge" axis="0 1 0"/>
<inertial pos="0 0 -0.5" mass="1" diaginertia="0.02 0.02 0.001"/>
<body name="p2" pos="0 0 -1"><joint name="h2" type="hinge" axis="0 1 0"/>
<inertial pos="0 0 -0.5" mass="1" diaginertia="0.02 0.02 0.001"/></body></body></worldbody></mujoco>"""


def arr(x):
    return [float(v) for v in np.asarray(x).ravel()]


def dump_states(m, name, nstate=4, seed=0, ctrl=None):
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    states = []
    for _ in range(nstate):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = m.qpos0
        for j in range(m.njnt):
            a = m.jnt_qposadr[j]
            t = m.jnt_type[j]
            if t == 0:
                d.qpos[a : a + 3] += rng.normal(0, 0.1, 3)
                q = rng.normal(0, 1, 4)
                d.qpos[a + 3 : a + 7] = q / np.linalg.norm(q)
            elif t == 1:
                q = rng.normal(0, 1, 4)
                d.qpos[a : a + 4] = q / np.linalg.norm(q)
            else:
                lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-1.0, 1.0)
                d.qpos[a] = rng.uniform(lo, hi)
        d.qvel[:] = rng.normal(0, 1, m.nv)
        if ctrl is not None:
            d.ctrl[:] = ctrl
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        states.append(
            {
                "qpos": arr(d.qpos),
                "qvel": arr(d.qvel),
                "ctrl": arr(d.ctrl),
                "xpos": arr(d.xpos),
                "xquat": arr(d.xquat),
                "M": arr(M),
                "qfrc_bias": arr(d.qfrc_bias),
                "qfrc_passive": arr(d.qfrc_passive),
                "qacc_smooth": arr(d.qacc_smooth),
                "qacc": arr(d.qacc),
                "nefc": int(d.nefc),
                "ncon": int(d.ncon),
            }
        )
    return states


def trajectory(m, nsteps, key=None, ctrl=None, every=10, setup=None, schedule=None):
    d = mujoco.MjData(m)
    if key is not None:
        mujoco.mj_resetDataKeyframe(m, d, key)
    if setup:
        setup(m, d)
    if ctrl is not None:
        d.ctrl[:] = ctrl
    mujoco.mj_forward(m, d)
    out = [{"t": float(d.time), "qpos": arr(d.qpos), "qvel": arr(d.qvel)}]
    iters = 0
    for k in range(nsteps):
        if schedule and k in schedule:
            d.ctrl[:] = schedule[k]
        mujoco.mj_step(m, d)
        iters = max(iters, int(d.solver_niter[0]))
        if (k + 1) % every == 0:
            out.append(
                {
                    "t": float(d.time),
                    "qpos": arr(d.qpos),
                    "qvel": arr(d.qvel),
                    "ncon": int(d.ncon),
                    "nefc": int(d.nefc),
                }
            )
    return {"max_iters": iters, "qpos0": arr(d.qpos if False else m.qpos0), "every": every, "frames": out}


def consts(m):
    return {
        "body_invweight0": arr(m.body_invweight0),
        "dof_invweight0": arr(m.dof_invweight0),
        "meaninertia": float(m.stat.meaninertia),
    }


def write(name, obj):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    print(path, os.path.getsize(path))


def main():
    for name, xml, steps in [
        ("chain", CHAIN, 500),
        ("pendulum", PENDULUM, 5000),
        ("double_pendulum", DOUBLE, 5000),
    ]:
        m = mujoco.MjModel.from_xml_string(xml)

        def start(m, d, name=name):
            if name == "pendulum":
                d.qpos[0] = 1.0
            elif name == "double_pendulum":
                d.qpos[0] = 1.2
                d.qpos[1] = -0.5
            else:
                d.qvel[:] = 0.5

        write(
            name,
            {
                "xml": xml,
                "consts": consts(m),
                "states": dump_states(m, name),
                "traj": trajectory(m, steps, setup=start),
            },
        )
    if os.path.isdir(MENAGERIE):
        p = os.path.join(MENAGERIE, "franka_emika_panda", "panda_nohand.xml")
        m = mujoco.MjModel.from_xml_path(p)
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        m.actuator_gainprm[:] = 0
        m.actuator_biasprm[:] = 0
        write(
            "panda_nohand",
            {
                "consts": consts(m),
                "states": dump_states(m, "panda"),
                "traj": trajectory(m, 1000, key=0),
            },
        )
        p = os.path.join(MENAGERIE, "unitree_go2", "scene.xml")
        for cone in ["elliptic", "pyramidal"]:
            m = mujoco.MjModel.from_xml_path(p)
            if cone == "pyramidal":
                m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
            go2_pd(m)
            home = m.key_qpos[0][7:].copy()
            write(
                f"go2_{cone}",
                {
                    "kp": GO2_KP,
                    "kd": GO2_KD,
                    "traj": trajectory(m, 2000, key=0, ctrl=home, every=20),
                },
            )
    m = mujoco.MjModel.from_xml_string(GRASP)
    sched = {0: [0.0, 0.07, 0.07], 250: [0.25, 0.07, 0.07]}
    write("grasp", {"xml": GRASP, "schedule": {str(k): v for k, v in sched.items()}, "traj": trajectory(m, 1000, every=10, schedule=sched)})
    if os.path.isdir(MENAGERIE):
        m = mujoco.MjModel.from_xml_path(os.path.join(MENAGERIE, "unitree_go2", "scene.xml"))
        go2_pd(m)

        def drop(m, d):
            d.qpos[2] += 0.25
            d.qvel[3:6] = [1.0, 0.5, 0.0]

        home = m.key_qpos[0][7:].copy()
        write("go2_drop", {"traj": trajectory(m, 750, key=0, ctrl=home, every=10, setup=drop)})
    for name, xml, steps, every in [
        ("box_slide", BOX_SLIDE, 1000, 10),
        ("stack10", STACK, 2500, 50),
    ]:
        m = mujoco.MjModel.from_xml_string(xml)
        write(name, {"xml": xml, "traj": trajectory(m, steps, every=every, key=0 if m.nkey else None)})
    rk4()
    if os.path.isdir(MENAGERIE):
        walk()
    equality()


TUMBLE = """<mujoco model="tumble"><option timestep="0.01" gravity="0 0 0"/>
<worldbody><body name="t" pos="0 0 1"><freejoint/>
<inertial pos="0 0 0" mass="1" diaginertia="0.2 0.3 0.4"/></body></worldbody>
<keyframe><key name="spin" qpos="0 0 1 1 0 0 0" qvel="0.1 0 0 3 0.2 1"/></keyframe></mujoco>"""


#: Open-loop trot for Go2: diagonal pairs (FL+RR, FR+RL) half a period apart; thigh `home + amp sin(phase)`, calf
#: flexed by `lift max(0, cos(phase))` while swinging; amplitude ramps in over 1 s after 0.5 s of standing.
WALK = {"period": 0.3, "thigh": -0.25, "calf": 0.7, "hz": 50, "seconds": 6.0}


def walk_table(w):
    home = np.array([0.0, 0.9, -1.8] * 4)
    rows = []
    for k in range(int(w["seconds"] * w["hz"])):
        t = k / w["hz"]
        ramp = min(1.0, max(0.0, (t - 0.5) / 1.0))
        q = home.copy()
        for leg, ph in enumerate([0.0, np.pi, np.pi, 0.0]):
            phi = 2 * np.pi * t / w["period"] + ph
            q[3 * leg + 1] += ramp * w["thigh"] * np.sin(phi)
            q[3 * leg + 2] += -ramp * w["calf"] * max(0.0, np.cos(phi))
        rows.append(q)
    return np.array(rows)


def walk():
    """Go2 trotting from the shared target table (zero-order hold at `hz`): every 10th state, the solver
    iteration histogram and gait statistics, for elliptic (the model's) and pyramidal cones."""
    for cone in ["elliptic", "pyramidal"]:
        m = mujoco.MjModel.from_xml_path(os.path.join(MENAGERIE, "unitree_go2", "scene.xml"))
        if cone == "pyramidal":
            m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        go2_pd(m)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        tab = walk_table(WALK)
        hold = int(round(1.0 / WALK["hz"] / m.opt.timestep))
        mujoco.mj_forward(m, d)
        frames = [{"t": float(d.time), "qpos": arr(d.qpos), "qvel": arr(d.qvel)}]
        hist = [0] * 12
        zs = []
        step = 0
        for row in tab:
            d.ctrl[:] = row
            for _ in range(hold):
                mujoco.mj_step(m, d)
                hist[min(11, int(d.solver_niter[0]))] += 1
                step += 1
                zs.append(float(d.qpos[2]))
                if step % 10 == 0:
                    frames.append({"t": float(d.time), "qpos": arr(d.qpos), "qvel": arr(d.qvel), "ncon": int(d.ncon)})
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        stats = {"x": float(d.qpos[0]), "y": float(d.qpos[1]), "z_mean": float(np.mean(zs)), "z_min": float(np.min(zs)), "up": float(up)}
        write(f"go2_walk_{cone}", {"walk": WALK, "table": arr(tab), "hold": hold, "every": 10, "iters": hist, "stats": stats, "frames": frames})


EQ_CONNECT_XML = """<mujoco model="eq_connect"><option timestep="0.002"/>
<worldbody>
 <body name="a1" pos="0 0 1"><joint name="ha1" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03"/>
  <body name="a2" pos="0.4 0 0"><joint name="ha2" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.4 0 -0.2" size="0.03"/></body></body>
 <body name="b1" pos="0.8 0 1"><joint name="hb1" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.03"/></body>
 <body name="f" pos="0 0.5 1" quat="0.9 0.2 0.3 0.1"><freejoint/><geom type="box" size="0.1 0.05 0.08" mass="1.5"/></body>
</worldbody>
<equality>
 <connect body1="a2" body2="b1" anchor="0.4 0 -0.2"/>
 <connect body1="f" anchor="0.1 0.05 0.08" solref="0.01 1"/>
</equality></mujoco>"""

EQ_WELD_XML = """<mujoco model="eq_weld"><option timestep="0.002"/>
<worldbody>
 <body name="p" pos="0 0 1"><joint name="hp" type="hinge" axis="1 1 0"/><geom type="capsule" fromto="0 0 0 0.3 0 -0.3" size="0.03"/></body>
 <body name="w1" pos="0.3 0.1 0.6" quat="0.8 0.1 0.5 0.3"><freejoint/><geom type="box" size="0.08 0.05 0.04" mass="0.7"/></body>
 <body name="w2" pos="1 0 1"><freejoint/><geom type="sphere" size="0.08" mass="0.5"/></body>
 <body name="w3" pos="1.2 0.3 1.1"><freejoint/><geom type="box" size="0.05 0.05 0.1" mass="0.4"/></body>
</worldbody>
<equality>
 <weld body1="w1" body2="p" anchor="0.05 0 0"/>
 <weld body1="w3" body2="w2" relpose="0.2 0.3 0.1 0.9 0.1 0.2 0.3" torquescale="0.5" solimp="0.95 0.99 0.001 0.4 3"/>
 <weld body1="w2" solref="0.03 0.8"/>
</equality></mujoco>"""

EQ_JOINT_XML = """<mujoco model="eq_joint"><option timestep="0.002"/>
<worldbody>
 <body name="r1" pos="0 0 1"><joint name="j1" type="hinge" axis="0 1 0" ref="0.1"/><geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
  <body name="r2" pos="0.3 0 0"><joint name="j2" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
   <body name="r3" pos="0.3 0 0"><joint name="j3" type="slide" axis="1 0 0"/><geom type="sphere" size="0.05"/></body></body></body>
</worldbody>
<equality>
 <joint joint1="j2" joint2="j1" polycoef="0.05 2 0.5 0.1 0.02"/>
 <joint joint1="j3" polycoef="0.02 0 0 0 0" solref="0.01 1"/>
</equality></mujoco>"""

EQ_TENDON_XML = """<mujoco model="eq_tendon"><option timestep="0.002" integrator="implicitfast"/>
<worldbody>
 <body name="base" pos="0 0 1">
  <body name="s1" pos="-0.2 0 0"><joint name="x1" type="slide" axis="1 0 0" damping="2"/><geom type="box" size="0.05 0.05 0.05" mass="0.3"/></body>
  <body name="s2" pos="0.2 0 0"><joint name="x2" type="slide" axis="-1 0 0" damping="2"/><geom type="box" size="0.05 0.05 0.05" mass="0.3"/></body>
  <body name="s3" pos="0 0.3 0"><joint name="y3" type="slide" axis="0 1 0"/><geom type="box" size="0.05 0.05 0.05" mass="0.2"/></body>
  <body name="h4" pos="0 -0.3 0"><joint name="h4" type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.03"/></body>
 </body>
</worldbody>
<tendon>
 <fixed name="split"><joint joint="x1" coef="0.5"/><joint joint="x2" coef="0.5"/></fixed>
 <fixed name="pair"><joint joint="y3" coef="1"/><joint joint="h4" coef="-0.3"/></fixed>
</tendon>
<equality>
 <joint joint1="x1" joint2="x2"/>
 <tendon tendon1="pair" tendon2="split" polycoef="0.01 0.5 0 0 0"/>
</equality>
<actuator>
 <general name="grip" tendon="split" gainprm="20" biastype="affine" biasprm="0 -20 -1" ctrlrange="-0.1 0.2"/>
 <general name="turn" joint="h4" gainprm="5" biastype="affine" biasprm="0 -5 -0.5"/>
</actuator></mujoco>"""


TENDON_SPATIAL_XML = """<mujoco model="tendon_spatial"><option timestep="0.002" integrator="implicitfast"/>
<worldbody>
 <site name="anchor" pos="0 0 1.2"/>
 <body name="l1" pos="0 0 1"><joint name="h1" type="hinge" axis="0 1 0" damping="0.1"/>
  <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/><site name="s1" pos="0.15 0 0.03"/>
  <body name="l2" pos="0.3 0 0"><joint name="h2" type="hinge" axis="0 1 0"/>
   <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/><site name="s2" pos="0.25 0 0.03"/>
   <body name="l3" pos="0.3 0 0"><joint name="h3" type="hinge" axis="0 1 0"/>
    <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/><site name="s3" pos="0.2 0 0"/></body></body></body>
 <body name="slider" pos="0.4 0 0.5"><joint name="x" type="slide" axis="1 0 0"/><geom type="box" size="0.05 0.05 0.05" mass="0.3"/>
  <site name="s4" pos="0 0 0.05"/></body>
</worldbody>
<tendon>
 <spatial name="cable" stiffness="40" damping="2" frictionloss="0.05" springlength="0.7 0.75" range="0.6 0.9" limited="true">
  <site site="anchor"/><site site="s1"/><site site="s2"/><pulley divisor="2"/><site site="s2"/><site site="s3"/>
 </spatial>
 <spatial name="tie" limited="true" range="0 0.75"><site site="s3"/><site site="s4"/></spatial>
 <fixed name="pair" limited="true" range="-0.3 0.4" frictionloss="0.02" damping="0.5" stiffness="3">
  <joint joint="h2" coef="1"/><joint joint="h3" coef="0.5"/></fixed>
</tendon>
<actuator><general name="pull" tendon="cable" gainprm="10" biastype="affine" biasprm="0 0 -1"/></actuator>
</mujoco>"""

EQ_SITES_XML = """<mujoco model="eq_sites"><option timestep="0.002"/>
<worldbody>
 <site name="w" pos="0.2 0 1.2"/>
 <body name="a" pos="0 0 1"><joint name="ha" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
  <site name="ta" pos="0.3 0 0" quat="0.9 0.1 0.2 0.3"/></body>
 <body name="b" pos="0.35 0.05 0.9" quat="0.8 0.2 0.1 0.3"><freejoint/><geom type="box" size="0.06 0.04 0.03" mass="0.4"/>
  <site name="tb" pos="-0.05 -0.05 0.1" quat="0.7 0.1 0.6 0.2"/><site name="tc" pos="0.06 0 0"/></body>
</worldbody>
<equality>
 <weld site1="ta" site2="tb" torquescale="0.7" solref="0.01 1"/>
 <connect site1="tc" site2="w"/>
</equality></mujoco>"""


def eq_rows(m, d):
    """The equality rows of the current mj_forward: dense J, aref, D, pos."""
    ne = int(d.ne)
    J = np.zeros((ne, m.nv))
    if mujoco.mj_isSparse(m):
        for r in range(ne):
            a = d.efc_J_rowadr[r]
            for k in range(d.efc_J_rownnz[r]):
                J[r, d.efc_J_colind[a + k]] = d.efc_J[a + k]
    else:
        J[:] = d.efc_J.reshape(-1, m.nv)[:ne] if d.efc_J.size else J
    return {"ne": ne, "J": arr(J), "aref": arr(d.efc_aref[:ne]), "D": arr(d.efc_D[:ne]), "pos": arr(d.efc_pos[:ne])}


def equality():
    """Equality constraints (connect, weld, joint, tendon), fixed tendons and a tendon actuator: compiled eq_data,
    the equality rows of mj_forward at random states, and trajectories."""
    rng = np.random.default_rng(3)
    for name, xml, steps in [
        ("eq_connect", EQ_CONNECT_XML, 1000),
        ("eq_weld", EQ_WELD_XML, 1000),
        ("eq_joint", EQ_JOINT_XML, 1000),
        ("eq_tendon", EQ_TENDON_XML, 1000),
        ("tendon_spatial", TENDON_SPATIAL_XML, 1500),
        ("eq_sites", EQ_SITES_XML, 1000),
    ]:
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        states = []
        for _ in range(3):
            mujoco.mj_resetData(m, d)
            d.qpos[:] = m.qpos0 + 0.05 * rng.standard_normal(m.nq)
            mujoco.mj_normalizeQuat(m, d.qpos)
            d.qvel[:] = 0.5 * rng.standard_normal(m.nv)
            d.ctrl[:] = 0.05 * rng.standard_normal(m.nu)
            mujoco.mj_forward(m, d)
            st = {"qpos": arr(d.qpos), "qvel": arr(d.qvel), "ctrl": arr(d.ctrl), "qacc": arr(d.qacc)}
            st.update(eq_rows(m, d))
            st["ten_length"] = arr(d.ten_length)
            st["nefc"] = int(d.nefc)
            st["efc_type"] = [int(x) for x in d.efc_type[: d.nefc]]
            st["efc_aref"] = arr(d.efc_aref[: d.nefc])
            st["efc_D"] = arr(d.efc_D[: d.nefc])
            states.append(st)
        ctrl = ([0.15, 0.3] if m.nu == 2 else [0.5]) if m.nu else None
        write(name, {"xml": xml, "eq_data": arr(m.eq_data), "states": states, "traj": trajectory(m, steps, ctrl=ctrl, every=10)})
    if os.path.isdir(MENAGERIE):
        m = mujoco.MjModel.from_xml_path(os.path.join(MENAGERIE, "franka_emika_panda", "scene.xml"))
        home = m.key_ctrl[0].copy()
        target = home.copy()
        target[-1] = 0.0
        write("panda_hand", {"eq_data": arr(m.eq_data), "traj": trajectory(m, 1500, key=0, schedule={0: home.tolist(), 500: target.tolist()}, every=10)})


def rk4():
    """RK4 trajectories (MuJoCo's mj_RungeKutta with its RKMK correction for ball and free joints)."""
    for name, xml, steps, every, setup in [
        ("chain", CHAIN, 500, 10, lambda m, d: d.qvel.__setitem__(slice(None), 0.5)),
        ("double_pendulum", DOUBLE, 3000, 10, lambda m, d: (d.qpos.__setitem__(0, 1.2), d.qpos.__setitem__(1, -0.5))),
        ("tumble", TUMBLE, 1000, 10, None),
        ("box_slide", BOX_SLIDE, 1000, 10, None),
    ]:
        rk = xml.replace('integrator="Euler"', 'integrator="RK4"')
        if 'integrator="RK4"' not in rk:
            rk = rk.replace("<option ", '<option integrator="RK4" ', 1)
        m = mujoco.MjModel.from_xml_string(rk)
        assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
        write(f"{name}_rk4", {"xml": rk, "traj": trajectory(m, steps, every=every, key=0 if m.nkey else None, setup=setup)})


GRASP = """<mujoco model="grasp"><option timestep="0.002"/>
<worldbody><geom name="floor" type="plane" size="0 0 1"/>
<body name="hand" pos="0 0 0.3"><joint name="lift" type="slide" axis="0 0 1" damping="10"/>
<inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
<body name="left" pos="-0.1 0 -0.25"><joint name="l" type="slide" axis="1 0 0" damping="5"/>
<geom type="box" size="0.01 0.04 0.04" friction="1"/></body>
<body name="right" pos="0.1 0 -0.25"><joint name="r" type="slide" axis="-1 0 0" damping="5"/>
<geom type="box" size="0.01 0.04 0.04" friction="1"/></body></body>
<body name="obj" pos="0 0 0.03"><freejoint/><geom type="box" size="0.03 0.03 0.03" mass="0.2" friction="1"/></body>
</worldbody>
<actuator><position joint="lift" kp="500"/><position joint="l" kp="400"/><position joint="r" kp="400"/></actuator>
</mujoco>"""

GO2_KP = 60.0
GO2_KD = 3.0

BOX_SLIDE = """<mujoco model="box_slide"><option timestep="0.002"/>
<worldbody><geom name="floor" type="plane" size="0 0 1" friction="0.5"/>
<body name="box" pos="0 0 0.1"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1" friction="0.5"/></body>
</worldbody><keyframe><key name="push" qpos="0 0 0.1 1 0 0 0" qvel="2 0.5 0 0 0 0"/></keyframe></mujoco>"""

STACK = (
    """<mujoco model="stack10"><option timestep="0.002"/><worldbody><geom name="floor" type="plane" size="0 0 1"/>"""
    + "".join(
        f'<body name="b{i}" pos="0 0 {0.1 + 0.2 * i:.3f}"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>'
        for i in range(10)
    )
    + "</worldbody></mujoco>"
)


def go2_pd(m):
    m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    m.actuator_gainprm[:] = 0
    m.actuator_biasprm[:] = 0
    m.actuator_gainprm[:, 0] = GO2_KP
    m.actuator_biasprm[:, 1] = -GO2_KP
    m.actuator_biasprm[:, 2] = -GO2_KD


if __name__ == "__main__":
    sys.exit(main())
