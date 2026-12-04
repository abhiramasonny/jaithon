#: SDFormat against sdformat14 (tests/golden/sdf.json) on the PX4 Gazebo models and worlds, plus hand-written cases for pose resolution and merging.
from std.io import read_file, Path
from std.json import parse as parse_json
from std.math import fabs, PI
from std.os import home_dir
from std.test import assert_eq, assert_true, assert_false, assert_near, assert_throws
from jairos.sdf import SdfLoader, SdfError, Model, World
from jairos.tf2 import Transform, Quaternion, Vector3

let _GOLDEN = "packages/jairos/tests/golden/sdf.json"

fn _golden() -> any { return parse_json(read_file(_GOLDEN)) }

fn _real(path: str) -> str {
    if path.starts_with("~") { return home_dir() + path.slice(1, path.len()) }
    return path
}

fn _models_dir() -> str {
    return home_dir() + "/Developer/forks/PX4-Autopilot/Tools/simulation/gz/models"
}

fn _loader() -> SdfLoader { return SdfLoader([_models_dir()]) }

fn _near(a: float, b: any) -> bool { return fabs(a - float(b)) <= 1e-9 }

fn _pose_close(got: Transform, want: any) -> bool {
    let w = Quaternion.from_rpy(float(want[3]), float(want[4]), float(want[5]))
    if fabs(got.rotation.dot(w)) < 1.0 - 1e-9 { return false }
    return _near(got.origin.x, want[0]) and
        _near(got.origin.y, want[1]) and
        _near(got.origin.z, want[2])
}

fn _compare_model(m: Model, want: any, trail: str) -> list[str] {
    var bad: list[str] = []
    if m.name != want["name"] { bad.push(f"{trail}: name {m.name} vs {want["name"]}") }
    if want["canonical"] != "" and m.canonical_link != want["canonical"] {
        bad.push(f"{trail}: canonical {m.canonical_link} vs {want["canonical"]}")
    }
    if m.is_static != want["static"] { bad.push(f"{trail}: static") }
    if m.links.len() != want["links"].len() {
        bad.push(f"{trail}: {m.links.len()} links vs {want["links"].len()}")
    }
    for l in want["links"] {
        let mine = m.link(l["name"])
        if mine is null {
            bad.push(f"{trail}: missing link {l["name"]}")
            continue
        }
        if not _pose_close(m.pose_in_model(l["name"]), l["pose"]) {
            bad.push(f"{trail}/{l["name"]}: pose {m.xyzrpy(l["name"])} vs {l["pose"]}")
        }
        if mine.visuals.len() != l["visuals"] or mine.collisions.len() != l["collisions"] {
            bad.push(f"{trail}/{l["name"]}: shape counts")
        }
        if mine.visuals.map(|v| v.name) != l["visual_names"] {
            bad.push(f"{trail}/{l["name"]}: visual names")
        }
        if not l["visual_geometry"].contains("???") and
            mine.visuals.map(|v| (v.geometry?.kind ?? "").upper()) != l["visual_geometry"].map(|g| str(g).upper()) {
            bad.push(
                f"{trail}/{l["name"]}: visual geometry {mine.visuals.map(|v| v.geometry?.kind)} vs {l["visual_geometry"]}"
            )
        }
        if mine.sensors.len() != l["sensors"].len() {
            bad.push(f"{trail}/{l["name"]}: sensor count")
        }
        for k in 0..min(mine.sensors.len(), l["sensors"].len()) {
            let s = mine.sensors[k]
            let ws = l["sensors"][k]
            if s.name != ws["name"] or
                s.topic != ws["topic"] or
                not _near(s.update_rate, ws["rate"]) {
                bad.push(f"{trail}/{l["name"]}/{s.name}: sensor {s.topic} {s.update_rate} vs {ws}")
            }
        }
        let inertial = mine.inertial
        if inertial is not null and not _near(inertial.mass, l["mass"]) {
            bad.push(f"{trail}/{l["name"]}: mass")
        }
        if mine.gravity != l["gravity"] { bad.push(f"{trail}/{l["name"]}: gravity") }
    }
    if m.joints.len() != want["joints"].len() {
        bad.push(f"{trail}: {m.joints.len()} joints vs {want["joints"].len()}")
    }
    for j in want["joints"] {
        let mine = m.joint(j["name"])
        if mine is null {
            bad.push(f"{trail}: missing joint {j["name"]}")
            continue
        }
        if mine.kind != j["type"] or mine.parent != j["parent"] or mine.child != j["child"] {
            bad.push(f"{trail}/{j["name"]}: type/parent/child")
        }
        if not _pose_close(m.pose_in_model(j["name"]), j["pose"]) {
            bad.push(f"{trail}/{j["name"]}: pose")
        }
        let axis = mine.axis
        if j["axis"] is not null {
            if axis is null {
                bad.push(f"{trail}/{j["name"]}: axis missing")
            } else {
                let norm = Vector3(axis.xyz[0], axis.xyz[1], axis.xyz[2]).normalized()
                if not _near(norm.x, j["axis"][0]) or
                    not _near(norm.y, j["axis"][1]) or
                    not _near(norm.z, j["axis"][2]) {
                    bad.push(f"{trail}/{j["name"]}: axis")
                }
            }
        }
    }
    if m.frames.len() != want["frames"].len() {
        bad.push(f"{trail}: {m.frames.len()} frames vs {want["frames"].len()}")
    }
    for f in want["frames"] {
        let mine = m.frame(f["name"])
        if mine is null {
            bad.push(f"{trail}: missing frame {f["name"]}")
            continue
        }
        if mine.attached_to != f["attached_to"] {
            bad.push(f"{trail}/{f["name"]}: attached_to {mine.attached_to} vs {f["attached_to"]}")
        }
        if not _pose_close(m.pose_in_model(f["name"]), f["pose"]) {
            bad.push(f"{trail}/{f["name"]}: pose")
        }
    }
    if m.plugins.map(|p| p.filename) != want["plugins"].map(|p| p["filename"]) {
        bad.push(f"{trail}: plugins")
    }
    if m.models.len() != want["models"].len() {
        bad.push(f"{trail}: {m.models.len()} nested models vs {want["models"].len()}")
    }
    for i in 0..min(m.models.len(), want["models"].len()) {
        for b in _compare_model(m.models[i], want["models"][i], trail + "/" + m.models[i].name) {
            bad.push(b)
        }
    }
    return bad
}

fn test_px4_models_match_sdformat() -> void {
    var failures: list[str] = []
    var checked = 0
    let loader = _loader()
    for entry in _golden()["models"] {
        let path = _real(entry["file"])
        if not Path(path).exists() { continue }
        if entry["ok"] {
            let sdf = loader.load(path)
            let model = sdf.model() ?? (throw KeyError("model"))
            for b in _compare_model(model, entry["model"], entry["name"]) { failures.push(b) }
            checked += 1
        } else {
            let e = assert_throws(SdfError, || loader.load(path))
            assert_true(e.message.contains("Unable to find uri[https://fuel"))
        }
    }
    if failures.len() > 0 { print(failures.slice(0, min(failures.len(), 12))) }
    assert_eq(failures.len(), 0)
}

fn test_px4_worlds_match_sdformat() -> void {
    var failures: list[str] = []
    let loader = _loader()
    for entry in _golden()["worlds"] {
        let path = _real(entry["file"])
        if not Path(path).exists() { continue }
        if not entry["ok"] {
            assert_throws(SdfError, || loader.load(path))
            continue
        }
        let w = loader.load(path).world() ?? (throw KeyError("world"))
        let want = entry["world"]
        if w.name != want["name"] { failures.push(f"{entry["name"]}: name") }
        for i in 0..3 {
            if not _near(w.gravity[i], want["gravity"][i]) or
                not _near(w.magnetic_field[i], want["magnetic_field"][i]) {
                failures.push(f"{entry["name"]}: gravity or magnetic field")
            }
        }
        if w.physics.len() != want["physics"].len() {
            failures.push(f"{entry["name"]}: physics count")
        }
        for i in 0..min(w.physics.len(), want["physics"].len()) {
            let p = w.physics[i]
            let q = want["physics"][i]
            if not _near(p.max_step_size, q["max_step_size"]) or
                not _near(p.real_time_factor, q["real_time_factor"]) {
                failures.push(f"{entry["name"]}: physics values")
            }
        }
        if w.lights.map(|l| l.name) != want["lights"].map(|l| l["name"]) {
            failures.push(f"{entry["name"]}: lights")
        }
        if w.plugins.map(|p| p.filename) != want["plugins"].map(|p| p["filename"]) {
            failures.push(f"{entry["name"]}: plugins")
        }
        if w.models.map(|m| m.name) != want["models"].map(|m| m["name"]) {
            failures.push(
                f"{entry["name"]}: model names {w.models.map(|m| m.name)} vs {want["models"].map(|m| m["name"])}"
            )
        }
        for i in 0..min(w.models.len(), want["models"].len()) {
            for b in _compare_model(w.models[i], want["models"][i], entry["name"] + "/" + w.models[i].name) {
                failures.push(b)
            }
        }
    }
    if failures.len() > 0 { print(failures.slice(0, min(failures.len(), 12))) }
    assert_eq(failures.len(), 0)
}

fn test_default_world_details() -> void {
    let path = _models_dir() + "/../worlds/default.sdf"
    if not Path(path).exists() { return }
    let w = _loader().load(path).world() ?? (throw KeyError("world"))
    assert_eq(w.name, "default")
    assert_eq(w.gravity, [0.0, 0.0, -9.8])
    assert_eq(w.physics[0].max_step_size, 0.004)
    assert_eq(w.physics[0].real_time_update_rate, 250.0)
    assert_eq(w.spherical_coordinates["latitude_deg"], 47.397971057728974)
    assert_eq(w.spherical_coordinates["elevation"], 488.0)
    let ground = w.model("ground_plane") ?? (throw KeyError("ground"))
    assert_true(ground.is_static)
    let g = (ground.link("link") ?? (throw KeyError("link"))).collisions[0].geometry ?? (throw KeyError("geometry"))
    assert_eq(g.kind, "plane")
    assert_eq(g.normal, [0.0, 0.0, 1.0])
    assert_eq(w.lights[0].kind, "directional")
    assert_eq(w.lights[0].direction, [0.001, 0.625, -0.78])
}

fn test_x500_details() -> void {
    let path = _models_dir() + "/x500/model.sdf"
    if not Path(path).exists() { return }
    let model = _loader().load(path).model() ?? (throw KeyError("model"))
    assert_eq(model.name, "x500")
    assert_eq(
        model.links.map(|l| l.name),
        ["base_link", "rotor_0", "rotor_1", "rotor_2", "rotor_3"]
    )
    assert_eq(model.frames.map(|f| f.name), ["_merged__x500_base__model__"])
    assert_eq(model.xyzrpy("base_link"), [0.0, 0.0, 0.24, 0.0, 0.0, 0.0])
    let rotor = model.xyzrpy("rotor_0")
    assert_near(rotor[0], 0.174, 1e-12)
    assert_near(rotor[2], 0.3, 1e-12)
    assert_eq(model.plugins.len(), 5)
    assert_eq(model.plugins[0].param("jointName"), "rotor_0_joint")
    assert_eq(model.plugins[0].param("motorConstant"), "8.54858e-06")
    let imu = (model.link("base_link") ?? (throw KeyError("base"))).sensors.filter(
        |s| s.kind == "imu"
    )
    assert_eq(imu[0].update_rate, 250.0)
    assert_eq(imu[0].frame_id, "base_link")
    let spin = model.joint("rotor_0_joint") ?? (throw KeyError("joint"))
    assert_eq(spin.kind, "revolute")
    assert_eq((spin.axis ?? (throw KeyError("axis"))).xyz, [0.0, 0.0, 1.0])
    let loader = _loader()
    let mesh = (model.link("base_link") ?? (throw KeyError("base"))).visuals[0].geometry ?? (throw KeyError("geometry"))
    assert_true((loader.resolve_uri(mesh.uri) ?? "").ends_with("x500_base/meshes/NXP-HGD-CF.dae"))
}

fn test_uri_resolver_hook() -> void {
    let world = "<sdf version='1.11'><world name='w'><include><uri>https://fuel.gazebosim.org/1.0/me/models/fuel_box</uri>" +
        "<name>box1</name></include></world></sdf>"
    assert_throws(SdfError, || SdfLoader([]).parse(world))
    let seen: list[str] = []
    let resolver = fn(uri: str, base: str) -> str? {
        seen.push(uri)
        if uri.ends_with("/models/fuel_box") {
            return "packages/jairos/tests/golden/sdf_resolver/fuel_box"
        }
        return null
    }
    let sdf = SdfLoader([], resolver).parse(world)
    let w = sdf.world() ?? (throw ValueError("no world"))
    assert_eq(w.models.len(), 1)
    assert_eq(w.models[0].name, "box1")
    assert_eq(w.models[0].links[0].name, "body")
    assert_eq(seen, ["https://fuel.gazebosim.org/1.0/me/models/fuel_box"])
    assert_true(SdfLoader([], resolver).resolve_uri("https://example.com/other") is null)
}

fn test_merge_and_relative_to_by_hand() -> void {
    let dir = home_dir() + "/Developer/projects/misc/jaithon"
    let text = "<sdf version='1.9'><model name='outer'><pose>1 0 0 0 0 0</pose><link name='a'><pose>0 0 1 0 0 0</pose></link>" +
        "<frame name='f' attached_to='a'><pose>0 2 0 0 0 0</pose></frame>" +
        "<link name='b'><pose relative_to='f'>0 0 3 0 0 0</pose></link>" +
        "<joint name='j' type='fixed'><parent>a</parent><child>b</child></joint>" +
        "<link name='c'><pose degrees='true'>0 0 0 0 0 90</pose></link></model></sdf>"
    let model = SdfLoader().parse(text).model() ?? (throw KeyError("model"))
    assert_eq(model.xyzrpy("a"), [0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert_eq(model.xyzrpy("f"), [0.0, 2.0, 1.0, 0.0, 0.0, 0.0])
    assert_eq(model.xyzrpy("b"), [0.0, 2.0, 4.0, 0.0, 0.0, 0.0])
    assert_eq(model.xyzrpy("j"), [0.0, 2.0, 4.0, 0.0, 0.0, 0.0])
    assert_near(model.xyzrpy("c")[5], PI / 2.0, 1e-12)
    let rel = model.resolve_pose("b", "a")
    assert_near(rel.origin.y, 2.0, 1e-12)
    assert_near(rel.origin.z, 3.0, 1e-12)
}

fn test_pose_formats_and_errors() -> void {
    let quat = "<sdf version='1.9'><model name='m'><link name='l'><pose rotation_format='quat_xyzw'>1 2 3 0 0 0.7071067811865476 0.7071067811865476</pose></link></model></sdf>"
    let model = SdfLoader().parse(quat).model() ?? (throw KeyError("model"))
    assert_near(model.xyzrpy("l")[5], PI / 2.0, 1e-12)
    assert_eq(model.xyzrpy("l")[0], 1.0)
    let cycle = "<sdf version='1.9'><model name='m'><link name='a'><pose relative_to='b'>0 0 0 0 0 0</pose></link><link name='b'><pose relative_to='a'>0 0 0 0 0 0</pose></link></model></sdf>"
    let loop_model = SdfLoader().parse(cycle).model() ?? (throw KeyError("model"))
    assert_throws(SdfError, || loop_model.xyzrpy("a"))
    let missing = SdfLoader().parse("<sdf version='1.9'><model name='m'><link name='a'><pose relative_to='ghost'>0 0 0 0 0 0</pose></link></model></sdf>").model() ?? (throw KeyError("model"))
    assert_throws(SdfError, || missing.xyzrpy("a"))
    let e = assert_throws(
        SdfError,
        || SdfLoader().parse("<sdf version='1.9'>\n<model name='m'>\n<link name='a'><pose>1 2</pose></link></model></sdf>")
    )
    assert_eq(e.line, 3)
    assert_throws(SdfError, || SdfLoader().parse("<model/>"))
    assert_throws(
        SdfError,
        || SdfLoader().parse("<sdf><model name='m'><include><uri>model://nowhere</uri></include></model></sdf>")
    )
    assert_eq(SdfLoader().resolve_uri("https://fuel.example/x"), null)
}

fn test_nested_models_and_includes_by_hand() -> void {
    let loader = _loader()
    let text = "<sdf version='1.9'><world name='w'><include><uri>model://x500_base</uri><name>drone</name><pose>5 0 0 0 0 0</pose></include><model name='box'><pose>0 1 0 0 0 0</pose><model name='inner'><pose>0 0 2 0 0 0</pose><link name='l'/></model></model></world></sdf>"
    if not Path(_models_dir()).exists() { return }
    let w = loader.parse(text).world() ?? (throw KeyError("world"))
    assert_eq(w.models.map(|m| m.name), ["drone", "box"])
    assert_eq(w.model_pose("drone").origin.x, 5.0)
    assert_eq(w.model_pose("box").origin.y, 1.0)
    let box = w.model("box") ?? (throw KeyError("box"))
    assert_eq(box.xyzrpy("inner")[2], 2.0)
}
