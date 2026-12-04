"""MuJoCo 4.0.1 goldens for the gz-sim system hooks: tests/golden/dynamics/xfrc.json (external body wrenches on a free
box and a hinge chain resting on a plane) and eq_toggle.json (a weld and a connect switched off and on mid-run).
Run: uv run --project ~/Developer/envs/mujoco python packages/jaizebo/tools/make_gz_golden.py"""

import json
import math
import os

import mujoco

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "golden", "dynamics")

XFRC_XML = """<mujoco model="xfrc"><option timestep="0.002"/>
<worldbody><geom type="plane" size="3 3 0.1"/>
 <body name="box" pos="0 0 0.2" euler="10 20 30"><freejoint/><geom type="box" size="0.1 0.08 0.05" mass="1.2"/></body>
 <body name="l1" pos="0.6 0 0.8"><joint type="hinge" axis="0 1 0" damping="0.05"/>
  <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03"/>
  <body name="l2" pos="0.3 0 0"><joint type="ball"/><geom type="capsule" fromto="0 0 0 0.25 0.05 0" size="0.04" mass="0.5"/></body>
 </body>
</worldbody></mujoco>"""

EQ_TOGGLE_XML = """<mujoco model="eq_toggle"><option timestep="0.002"/>
<worldbody><geom type="plane" size="3 3 0.1"/>
 <body name="held" pos="0 0 0.6" euler="0 15 0"><freejoint/><geom type="box" size="0.08 0.06 0.04" mass="0.5"/></body>
 <body name="a" pos="0.5 0 0.9"><freejoint/><geom type="sphere" size="0.05"/></body>
 <body name="b" pos="0.7 0 0.9"><freejoint/><geom type="sphere" size="0.05"/></body>
</worldbody>
<equality><weld body1="held"/><connect body1="a" body2="b" anchor="0.1 0 0"/></equality></mujoco>"""


def xfrc_at(k):
    """The wrench schedule: body index -> 6 numbers at step k (the tests replay the same function)."""
    t = 0.002 * k
    return {
        1: [2.0 * math.sin(3.0 * t), 1.0, 3.0 + math.cos(2.0 * t), 0.1, -0.2, 0.05],
        3: [0.0, 0.4, 1.0, 0.03 * math.sin(5.0 * t), 0.0, 0.01],
    }


def eq_at(k):
    """Equality activity at step k: weld off from 250 to 500, connect off from 400 on."""
    return [0 if 250 <= k < 500 else 1, 0 if k >= 400 else 1]


def run(xml, nsteps, every, schedule):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    frames = [{"qpos": d.qpos.tolist(), "qvel": d.qvel.tolist()}]
    for k in range(nsteps):
        schedule(m, d, k)
        mujoco.mj_step(m, d)
        if (k + 1) % every == 0:
            frames.append(
                {"qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "ncon": int(d.ncon)}
            )
    return {"xml": xml, "every": every, "frames": frames}


def xfrc_schedule(m, d, k):
    d.xfrc_applied[:] = 0
    for b, w in xfrc_at(k).items():
        d.xfrc_applied[b] = w


def eq_schedule(m, d, k):
    d.eq_active[:] = eq_at(k)


for name, xml, sched in [
    ("xfrc", XFRC_XML, xfrc_schedule),
    ("eq_toggle", EQ_TOGGLE_XML, eq_schedule),
]:
    g = run(xml, 750, 10, sched)
    path = os.path.join(OUT, f"{name}.json")
    with open(path, "w") as f:
        json.dump(g, f, separators=(",", ":"))
    print(path, os.path.getsize(path))
