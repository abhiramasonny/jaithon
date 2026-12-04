"""MuJoCo's single-thread step time on the models `bench.jai` runs, for the speed comparison.

Run: uv run --project ~/Developer/envs/mujoco python packages/jaizebo/tools/bench_mujoco.py
"""

import json
import os
import sys
import time

import mujoco

sys.path.insert(0, os.path.dirname(__file__))
from make_dynamics_golden import BOX_SLIDE, MENAGERIE, STACK, go2_pd


def models():
    out = {}
    m = mujoco.MjModel.from_xml_path(
        os.path.join(MENAGERIE, "unitree_go2", "scene.xml")
    )
    go2_pd(m)
    out["go2_stand"] = (m, 0, True)
    m = mujoco.MjModel.from_xml_path(
        os.path.join(MENAGERIE, "unitree_go2", "scene.xml")
    )
    m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    go2_pd(m)
    out["go2_stand_pyramidal"] = (m, 0, True)
    out["stack10"] = (mujoco.MjModel.from_xml_string(STACK), None, False)
    out["box_slide"] = (mujoco.MjModel.from_xml_string(BOX_SLIDE), 0, False)
    m = mujoco.MjModel.from_xml_path(
        os.path.join(MENAGERIE, "franka_emika_panda", "panda_nohand.xml")
    )
    m.actuator_gainprm[:] = 0
    m.actuator_biasprm[:] = 0
    out["panda_zero_torque"] = (m, 0, False)
    out["panda_scene"] = (
        mujoco.MjModel.from_xml_path(
            os.path.join(MENAGERIE, "franka_emika_panda", "scene.xml")
        ),
        0,
        False,
    )
    return out


def bench(m, key, hold, steps, reps):
    d = mujoco.MjData(m)
    best = 1e9
    for _ in range(reps):
        mujoco.mj_resetData(m, d)
        if key is not None:
            mujoco.mj_resetDataKeyframe(m, d, key)
        if hold:
            d.ctrl[:] = m.key_qpos[0][7:]
        mujoco.mj_step(m, d, 200)
        t = time.perf_counter()
        mujoco.mj_step(m, d, steps)
        best = min(best, (time.perf_counter() - t) / steps)
    return best, int(d.ncon), int(d.nefc)


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    only = sys.argv[3] if len(sys.argv) > 3 else None
    res = {}
    for name, (m, key, hold) in models().items():
        if only and name != only:
            continue
        dt, ncon, nefc = bench(m, key, hold, steps, reps)
        res[name] = {
            "us_per_step": dt * 1e6,
            "rtf": m.opt.timestep / dt,
            "ncon": ncon,
            "nefc": nefc,
            "nv": m.nv,
        }
        print(
            f"{name:<22} {dt * 1e6:8.2f} us/step  rtf {m.opt.timestep / dt:8.1f}  ncon {ncon} nefc {nefc}"
        )
    print(json.dumps(res))


if __name__ == "__main__":
    sys.exit(main())
