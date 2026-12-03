#: jaiZebo's viewer offscreen: keys toggle overlays, pause, step and reset; contact and frame overlays draw; a box
#: settles on the floor in view; `record` writes an MP4 through ffmpeg (skipped without Metal or ffmpeg).
from std.io import Path
from std.render import Camera, Renderer, Target, is_available, look_at
from std.linalg import vec3
import std.os as os
from jaizebo.phys.multibody import Builder, GEOM_BOX, GEOM_PLANE, JNT_FREE
from jaizebo.phys.world import World
from jaizebo.viewer import FFMPEG, KEY_CONTACTS, KEY_FRAMES, KEY_PAUSE, KEY_RESET, KEY_STEP, SimViewer, body_bounds, record
from std.test import assert_eq, assert_near, assert_true

fn _box_world() -> World {
    let b = Builder("drop")
    b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    let body = b.add_body("box", 0, [0.0, 0.0, 0.3], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("free", body, JNT_FREE)
    b.add_geom("cube", body, GEOM_BOX, [0.1, 0.1, 0.1]).rgba = [0.2, 0.3, 0.9, 1.0]
    return World(b.build())
}

fn _count(px: any, n: int, want: fn(int, int, int) -> bool) -> int {
    let raw = px.raw()
    var c = 0
    for i in 0..n {
        let p = raw[i]
        if want(p & 255, p >> 8 & 255, p >> 16 & 255) { c += 1 }
    }
    return c
}

fn _blue(r: int, g: int, b: int) -> bool { return b > r + 40 and b > g + 30 }

fn _yellow(r: int, g: int, b: int) -> bool { return r > 180 and g > 160 and r > b + 80 }

fn _red(r: int, g: int, b: int) -> bool { return r > 180 and r > g + 80 and r > b + 80 }

fn _shot(v: SimViewer, cam: Camera) -> any {
    let target = Target.offscreen_target(160, 120)
    let r = Renderer(target)
    v.refresh()
    r.render(v.sync.scene, cam, wait: true)
    let px = target.capture()
    px.sync()
    target.free()
    return px
}

fn test_body_bounds() -> void {
    let w = _box_world()
    w.sync()
    let (c, r) = body_bounds(w)
    assert_near(c.z, 0.3, 1e-6)
    assert_near(r, 0.25, 1e-12)
}

fn test_keys_toggle_overlays_pause_step_and_reset() -> void {
    if not is_available() { return }
    let w = _box_world()
    let v = SimViewer(w)
    assert_true(v.key(KEY_CONTACTS) and v.overlays.show_contacts)
    assert_true(v.key(KEY_FRAMES) and v.overlays.show_frames)
    assert_true(v.key(KEY_PAUSE) and v.paused)
    v.advance(0.1)
    assert_eq(w.steps, 0, "paused worlds do not advance")
    v.key(KEY_STEP)
    assert_eq(w.steps, 1, "N steps once while paused")
    v.key(KEY_PAUSE)
    v.advance(0.1)
    assert_eq(w.steps, 51)
    v.key(KEY_RESET)
    assert_eq((w.steps, w.time, w.qpos[2]), (0, 0.0, 0.3))
    assert_true(not v.key(999))
    v.sync.free()
}

fn test_the_box_settles_in_view_and_contact_overlays_draw() -> void {
    if not is_available() { return }
    let w = _box_world()
    let v = SimViewer(w)
    w.run(1000)
    assert_near(w.qpos[2], 0.1, 2e-3, "the box rests on the floor")
    assert_true(w.ncon >= 4)
    let cam = Camera(look_at(vec3(0.8, -0.8, 0.6), vec3(0.0, 0.0, 0.1)), fov_y: 0.6)
    let plain = _shot(v, cam)
    assert_true(_count(plain, 160 * 120, _blue) > 300, "the box is in view")
    assert_eq(_count(plain, 160 * 120, _yellow), 0)
    v.overlays.show_contacts = true
    v.overlays.contact_radius = 0.02
    v.overlays.normal_length = 0.3
    let marked = _shot(v, cam)
    assert_true(_count(marked, 160 * 120, _yellow) > 20, "contact normals are drawn")
    v.overlays.show_contacts = false
    v.overlays.show_frames = true
    v.overlays.frame_length = 0.4
    assert_true(_count(_shot(v, cam), 160 * 120, _red) > 20, "the body's x axis is drawn")
    v.sync.free()
}

fn test_record_writes_an_mp4() -> void {
    if not is_available() or not Path(FFMPEG).exists() { return }
    let dir = f"{os.temp_dir()}/jaizebo-test-viewer"
    let _mk = os.run(["mkdir", "-p", dir])
    let out = f"{dir}/drop.mp4"
    let n = record(_box_world(), out, 0.5, fps: 10, width: 96, height: 64, keep_frames: true)
    assert_eq(n, 5)
    assert_true(Path(out).exists())
    assert_true(Path(f"{dir}/drop_frames/frame_0004.png").exists())
    let probe = os.run([FFMPEG, "-i", out])
    assert_true(probe.stderr.contains("96x64"), "ffmpeg reads back a 96x64 video")
    let _rm = os.run(["rm", "-rf", dir])
}
