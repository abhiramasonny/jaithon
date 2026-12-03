"""Dump MuJoCo's compiled model fields for the MJCF loader tests into packages/jaizebo/tests/golden/mjcf/.
Run: `uv run --project ~/Developer/envs/mujoco python packages/jaizebo/tools/make_mjcf_golden.py`."""

import json
import os

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "golden", "mjcf")
MENAGERIE = os.path.expanduser("~/Developer/forks/mujoco_menagerie")

MENAGERIE_MODELS = {
    "go2_scene": "unitree_go2/scene.xml",
    "panda_nohand": "franka_emika_panda/panda_nohand.xml",
    "panda_scene": "franka_emika_panda/scene.xml",
    "ur5e_scene": "universal_robots_ur5e/scene.xml",
    "h1_scene": "unitree_h1/scene.xml",
    "g1_scene": "unitree_g1/scene.xml",
}

INLINE = {
    "pendulum.xml": """<mujoco model="pendulum">
  <option timestep="0.001"/>
  <worldbody>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" axis="0 1 0" damping="0.1" range="-90 90"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hinge" gear="2" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
""",
    "double_pendulum.xml": """<mujoco model="double pendulum">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.8" integrator="RK4"/>
  <worldbody>
    <body name="upper" pos="0 0 2" euler="0 0.3 0">
      <joint name="shoulder" axis="0 1 0" armature="0.02" frictionloss="0.1" stiffness="3" springref="0.2" ref="0.1"/>
      <geom name="upper_rod" type="capsule" fromto="0 0 0 0.4 0 -0.6" size="0.04"/>
      <body name="lower" pos="0.4 0 -0.6">
        <joint name="elbow" axis="0 1 0" damping="0.05" range="-2 2" limited="true"/>
        <geom type="cylinder" fromto="0 0 0 0 0 -0.5" size="0.03" density="500"/>
        <geom name="tip" type="sphere" pos="0 0 -0.5" size="0.08" mass="0.7"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="p" joint="shoulder" kp="40" kv="2" ctrlrange="-1 1"/>
    <velocity name="v" joint="elbow" kv="3" forcerange="-5 5"/>
  </actuator>
</mujoco>
""",
    "box_plane.xml": """<mujoco model="box on plane">
  <option timestep="0.002" cone="elliptic" impratio="5" integrator="implicitfast">
    <flag eulerdamp="disable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.8"/>
    <body name="box" pos="0 0 0.5" quat="0.9238795 0 0 0.3826834">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.2 0.3" condim="4" friction="0.7 0.01" priority="2" margin="0.002" gap="0.001"
        solref="0.01 0.9" solimp="0.8 0.9 0.002 0.4 3" rgba="1 0 0 1"/>
    </body>
  </worldbody>
  <keyframe>
    <key name="up" qpos="0 0 1 1 0 0 0" qvel="0 0 0 0 0 1"/>
  </keyframe>
</mujoco>
""",
    "defaults.xml": """<mujoco model="defaults">
  <compiler angle="degree" eulerseq="zyx" autolimits="true"/>
  <option gravity="0 0 -9.81">
    <flag filterparent="disable"/>
  </option>
  <default>
    <joint damping="0.5" armature="0.01"/>
    <geom size="0.05 0.1 0.15" friction="0.9" rgba="0 1 0 1"/>
    <motor ctrlrange="-3 3"/>
    <default class="leg">
      <joint axis="1 0 0" range="-45 45" stiffness="2"/>
      <geom type="capsule" condim="1"/>
      <position kp="25" ctrlrange="-1 1"/>
      <default class="foot">
        <geom type="sphere" size="0.03" priority="1" contype="2" conaffinity="3"/>
        <joint damping="1.5"/>
      </default>
    </default>
    <default class="heavy">
      <geom density="3000"/>
      <general gainprm="7" biasprm="1 -2 -3" biastype="affine" forcerange="-9 9"/>
    </default>
  </default>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 1"/>
    <body name="torso" pos="0 0 1" axisangle="0 0 1 30" childclass="leg">
      <joint name="slider" type="slide" axis="0 0 1" class="main"/>
      <geom name="torso_box" type="box" class="main"/>
      <geom name="torso_ell" type="ellipsoid" size="0.1 0.05 0.04" pos="0 0 0.2" euler="10 20 30"/>
      <frame pos="0.1 0 0" euler="0 0 90" childclass="foot">
        <body name="thigh" pos="0 0.1 0" xyaxes="0 1 0 -1 0 0">
          <joint name="hip" class="leg" range="-30 60"/>
          <joint name="hip2" axis="0 1 0" class="leg" ref="10" springref="5"/>
          <geom name="thigh_geom" class="leg" size="0.04" fromto="0 0 0 0 0 -0.3"/>
          <body name="shin" pos="0 0 -0.3" zaxis="0 1 1">
            <joint name="knee"/>
            <geom name="foot_geom" pos="0 0 -0.2"/>
            <geom name="shin_box" type="box" class="heavy" fromto="0 0 0 0.1 0 -0.2" size="0.02 0.03"/>
          </body>
        </body>
      </frame>
      <body name="arm" pos="0 0.2 0" euler="10 0 0">
        <inertial pos="0 0.1 0" mass="2" fullinertia="0.3 0.25 0.2 0.01 0.02 0.03"/>
        <joint name="ball" type="ball" range="0 60"/>
        <geom name="arm_cyl" type="cylinder" fromto="0 0 0 0 0.3 0" size="0.03" class="heavy"/>
        <body name="hand" pos="0 0.3 0">
          <inertial pos="0 0.05 0" quat="1 0 0 0" mass="0.5" diaginertia="0.001 0.002 0.003"/>
          <joint name="wrist" axis="0 0 1" range="-90 90" limited="false"/>
          <geom name="hand_geom" type="sphere" size="0.04" class="main" mass="0"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="torso" body2="arm"/>
  </contact>
  <actuator>
    <motor name="slide_motor" joint="slider" gear="10"/>
    <position name="hip_pos" joint="hip" class="leg"/>
    <position name="knee_pos" joint="knee" kp="10" kv="1" inheritrange="0.5"/>
    <general name="wrist_gen" joint="wrist" class="heavy" ctrlrange="0 1"/>
    <velocity name="hip2_vel" joint="hip2" kv="4"/>
  </actuator>
  <keyframe>
    <key name="bent" qpos="0.1 0.2 0.3 0.4 1 0 0 0 0.5" ctrl="1 0.5 0.1 0.5 0"/>
  </keyframe>
</mujoco>
""",
    "include.xml": """<mujoco model="include">
  <compiler angle="radian" meshdir="assets"/>
  <include file="parts/arm.xml"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
  </worldbody>
</mujoco>
""",
    "parts/arm.xml": """<mujoco>
  <default>
    <geom type="box" size="0.1 0.1 0.1"/>
  </default>
  <asset>
    <mesh name="block" file="block.obj" scale="2 1 0.5"/>
  </asset>
  <worldbody>
    <body name="base" pos="0 0 0.3">
      <joint name="yaw" axis="0 0 1"/>
      <geom name="base_box"/>
      <body name="mesh_body" pos="0.5 0 0" quat="0.7071068 0.7071068 0 0">
        <joint name="pitch" axis="0 1 0"/>
        <geom name="mesh_geom" type="mesh" mesh="block" pos="0.1 0 0" density="800"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""",
    "assets/block.obj": """v 0 0 0
v 0.4 0 0
v 0.4 0.2 0
v 0 0.2 0
v 0 0 0.1
v 0.4 0 0.1
v 0.4 0.2 0.1
v 0 0.2 0.1
f 1 3 2
f 1 4 3
f 5 6 7
f 5 7 8
f 1 2 6
f 1 6 5
f 2 3 7
f 2 7 6
f 3 4 8
f 3 8 7
f 4 1 5
f 4 5 8
""",
}

INLINE_MODELS = [
    "pendulum.xml",
    "double_pendulum.xml",
    "box_plane.xml",
    "defaults.xml",
    "include.xml",
]


def rnd(x):
    arr = np.asarray(x, dtype=float)
    return [float(f"{v:.12g}") for v in arr.ravel()]


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def unshift_mesh_geoms(m):
    pos = m.geom_pos.copy()
    quat = m.geom_quat.copy()
    for g in range(m.ngeom):
        mid = m.geom_dataid[g]
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mid < 0:
            continue
        mq = m.mesh_quat[mid]
        neg = np.array([mq[0], -mq[1], -mq[2], -mq[3]])
        q0 = quat_mul(m.geom_quat[g], neg)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, q0)
        pos[g] = m.geom_pos[g] - rot.reshape(3, 3) @ m.mesh_pos[mid]
        quat[g] = q0
    return pos, quat


def dump(path):
    m = mujoco.MjModel.from_xml_path(path)
    gpos, gquat = unshift_mesh_geoms(m)
    return {
        "nbody": m.nbody,
        "njnt": m.njnt,
        "nq": m.nq,
        "nv": m.nv,
        "ngeom": m.ngeom,
        "nu": m.nu,
        "body_parentid": m.body_parentid.tolist(),
        "body_pos": rnd(m.body_pos),
        "body_quat": rnd(m.body_quat),
        "body_ipos": rnd(m.body_ipos),
        "body_iquat": rnd(m.body_iquat),
        "body_mass": rnd(m.body_mass),
        "body_inertia": rnd(m.body_inertia),
        "body_invweight0": rnd(m.body_invweight0),
        "jnt_type": m.jnt_type.tolist(),
        "jnt_qposadr": m.jnt_qposadr.tolist(),
        "jnt_dofadr": m.jnt_dofadr.tolist(),
        "jnt_pos": rnd(m.jnt_pos),
        "jnt_axis": rnd(m.jnt_axis),
        "jnt_range": rnd(m.jnt_range),
        "jnt_limited": m.jnt_limited.astype(int).tolist(),
        "jnt_stiffness": rnd(m.jnt_stiffness),
        "jnt_springref": rnd(m.qpos_spring),
        "dof_damping": rnd(m.dof_damping),
        "dof_armature": rnd(m.dof_armature),
        "dof_frictionloss": rnd(m.dof_frictionloss),
        "dof_invweight0": rnd(m.dof_invweight0),
        "geom_type": m.geom_type.tolist(),
        "geom_bodyid": m.geom_bodyid.tolist(),
        "geom_size": rnd(m.geom_size),
        "geom_pos": rnd(gpos),
        "geom_quat": rnd(gquat),
        "geom_friction": rnd(m.geom_friction),
        "geom_condim": m.geom_condim.tolist(),
        "geom_contype": m.geom_contype.tolist(),
        "geom_conaffinity": m.geom_conaffinity.tolist(),
        "geom_priority": m.geom_priority.tolist(),
        "geom_margin": rnd(m.geom_margin),
        "geom_gap": rnd(m.geom_gap),
        "geom_solref": rnd(m.geom_solref),
        "geom_solimp": rnd(m.geom_solimp),
        "geom_rgba": rnd(m.geom_rgba),
        "geom_group": m.geom_group.tolist(),
        "actuator_trntype": m.actuator_trntype.tolist(),
        "actuator_trnid": m.actuator_trnid[:, 0].tolist(),
        "actuator_gear": rnd(m.actuator_gear[:, 0]),
        "actuator_ctrlrange": rnd(m.actuator_ctrlrange),
        "actuator_forcerange": rnd(m.actuator_forcerange),
        "actuator_ctrllimited": m.actuator_ctrllimited.astype(int).tolist(),
        "actuator_forcelimited": m.actuator_forcelimited.astype(int).tolist(),
        "actuator_gain": rnd(m.actuator_gainprm[:, 0]),
        "actuator_bias": rnd(m.actuator_biasprm[:, 0:3]),
        "exclude_signature": [int(s) for s in m.exclude_signature],
        "opt_timestep": float(m.opt.timestep),
        "opt_gravity": rnd(m.opt.gravity),
        "opt_cone": int(m.opt.cone),
        "opt_impratio": float(m.opt.impratio),
        "opt_integrator": int(m.opt.integrator),
        "opt_eulerdamp": int(
            not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
        ),
        "opt_filterparent": int(
            not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        ),
        "qpos0": rnd(m.qpos0),
        "key_qpos": rnd(m.key_qpos),
        "key_qvel": rnd(m.key_qvel),
        "key_ctrl": rnd(m.key_ctrl),
        "meaninertia": float(f"{m.stat.meaninertia:.12g}"),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    for rel, text in INLINE.items():
        path = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    jobs = [
        (os.path.splitext(name)[0], os.path.join(OUT, name)) for name in INLINE_MODELS
    ]
    for key, rel in MENAGERIE_MODELS.items():
        path = os.path.join(MENAGERIE, rel)
        if os.path.exists(path):
            jobs.append((key, path))
    for key, path in jobs:
        data = dump(path)
        with open(os.path.join(OUT, key + ".json"), "w") as f:
            json.dump(data, f, separators=(",", ":"))
        print(
            f"{key}: nbody {data['nbody']} njnt {data['njnt']} ngeom {data['ngeom']} nu {data['nu']}"
        )


if __name__ == "__main__":
    main()
