"""Writes tests/golden/sdf.json: what sdformat14 (the Gazebo Harmonic parser) sees in the PX4 Gazebo models and worlds.

    cd ~/Developer/envs/ros2 && .pixi/envs/default/bin/python -I /path/to/make_sdf.py

Models and worlds are read from the PX4 checkout (listed by directory); the tests skip them when it is absent.
"""

import json
import os
import pathlib

import sdformat14 as sdf

here = pathlib.Path(__file__).resolve().parent
GZ = pathlib.Path(
    os.path.expanduser("~/Developer/forks/PX4-Autopilot/Tools/simulation/gz")
)
MODELS = GZ / "models"


def find(uri):
    name = uri[len("model://") :] if uri.startswith("model://") else uri
    parts = name.split("/", 1)
    base = MODELS / parts[0]
    if not base.is_dir():
        return ""
    return str(base / "model.sdf") if len(parts) == 1 else str(base / parts[1])


def config():
    cfg = sdf.ParserConfig()
    cfg.set_find_callback(find)
    return cfg


def pose6(p):
    return [p.x(), p.y(), p.z(), p.roll(), p.pitch(), p.yaw()]


def resolved(entity):
    return pose6(entity.semantic_pose().resolve("__model__"))


def model_info(m):
    info = {
        "name": m.name(),
        "canonical": m.canonical_link_name(),
        "static": bool(m.static()),
        "raw_pose": pose6(m.raw_pose()),
        "links": [],
        "joints": [],
        "frames": [],
        "models": [model_info(m.model_by_index(i)) for i in range(m.model_count())],
        "plugins": [{"name": p.name(), "filename": p.filename()} for p in m.plugins()],
    }
    for i in range(m.link_count()):
        link = m.link_by_index(i)
        inertial = link.inertial()
        info["links"].append(
            {
                "name": link.name(),
                "pose": resolved(link),
                "relative_to": link.pose_relative_to(),
                "visuals": link.visual_count(),
                "collisions": link.collision_count(),
                "visual_names": [
                    link.visual_by_index(k).name() for k in range(link.visual_count())
                ],
                "visual_geometry": [
                    str(link.visual_by_index(k).geometry().type()).split(".")[-1]
                    for k in range(link.visual_count())
                ],
                "sensors": [
                    {
                        "name": link.sensor_by_index(k).name(),
                        "type": link.sensor_by_index(k).type_str(),
                        "topic": link.sensor_by_index(k).topic(),
                        "rate": link.sensor_by_index(k).update_rate(),
                    }
                    for k in range(link.sensor_count())
                ],
                "mass": inertial.mass_matrix().mass(),
                "gravity": bool(link.enable_gravity()),
            }
        )
    for i in range(m.joint_count()):
        j = m.joint_by_index(i)
        axis = j.axis(0)
        info["joints"].append(
            {
                "name": j.name(),
                "type": str(j.type()).split(".")[-1].lower(),
                "parent": j.parent_name(),
                "child": j.child_name(),
                "pose": resolved(j),
                "axis": [axis.xyz().x(), axis.xyz().y(), axis.xyz().z()]
                if axis
                else None,
                "limits": [max(min(axis.lower(), 1e300), -1e300), max(min(axis.upper(), 1e300), -1e300)] if axis else None,
            }
        )
    for i in range(m.frame_count()):
        f = m.frame_by_index(i)
        info["frames"].append(
            {
                "name": f.name(),
                "attached_to": f.attached_to(),
                "relative_to": f.pose_relative_to(),
                "pose": resolved(f),
            }
        )
    return info


def world_info(w):
    return {
        "name": w.name(),
        "gravity": [w.gravity().x(), w.gravity().y(), w.gravity().z()],
        "magnetic_field": [
            w.magnetic_field().x(),
            w.magnetic_field().y(),
            w.magnetic_field().z(),
        ],
        "physics": [
            {
                "name": w.physics_by_index(i).name(),
                "type": w.physics_by_index(i).engine_type(),
                "max_step_size": w.physics_by_index(i).max_step_size(),
                "real_time_factor": w.physics_by_index(i).real_time_factor(),
            }
            for i in range(w.physics_count())
        ],
        "models": [model_info(w.model_by_index(i)) for i in range(w.model_count())],
        "lights": [
            {
                "name": w.light_by_index(i).name(),
                "type": str(w.light_by_index(i).type()).split(".")[-1].lower(),
            }
            for i in range(w.light_count())
        ],
        "plugins": [{"name": p.name(), "filename": p.filename()} for p in w.plugins()],
    }


def load(path):
    root = sdf.Root()
    try:
        root.load(str(path), config())
    except Exception as e:
        return None, str(e).splitlines()[0]
    return root, ""


def main():
    out = {"models": [], "worlds": []}
    for d in sorted(MODELS.iterdir()):
        path = d / "model.sdf"
        if not path.exists():
            continue
        root, err = load(path)
        entry = {
            "name": d.name,
            "file": f"~/Developer/forks/PX4-Autopilot/Tools/simulation/gz/models/{d.name}/model.sdf",
            "ok": root is not None,
        }
        if root is not None and root.model() is not None:
            entry["model"] = model_info(root.model())
        else:
            entry["ok"] = False
            entry["error"] = err
        out["models"].append(entry)
    for path in sorted((GZ / "worlds").glob("*.sdf")):
        root, err = load(path)
        entry = {
            "name": path.stem,
            "file": f"~/Developer/forks/PX4-Autopilot/Tools/simulation/gz/worlds/{path.name}",
            "ok": root is not None,
        }
        if root is not None and root.world_count() > 0:
            entry["world"] = world_info(root.world_by_index(0))
        else:
            entry["ok"] = False
            entry["error"] = err
        out["worlds"].append(entry)
    (here / "sdf.json").write_text(json.dumps(out, separators=(",", ":")))
    print(
        sum(1 for m in out["models"] if m["ok"]),
        "of",
        len(out["models"]),
        "models,",
        sum(1 for w in out["worlds"] if w["ok"]),
        "of",
        len(out["worlds"]),
        "worlds",
    )


main()
