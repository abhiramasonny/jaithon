#: std.render video: a rotating PBR scene recorded to HEVC and checked with ffprobe, extracted frames
#: compared with the rendered target, odd-size H.264 .mov from pixels, and the argument errors.
from std.gpu.launch import CPU, U32, array
from std.io import Path
from std.linalg import quat, transform, vec3
from std.os import pid, run, set_env, temp_dir, unset_env
from std.render import Camera, Material, PointLight, Renderer, Scene, Target, VideoWriter, box
from std.render import contact_sheet, extract_frames, is_available, look_at, plane, probe
from std.render import read_frame, record_scene, sphere
from std.test import assert_eq, assert_near, assert_throws, assert_true
import std.math

fn _ffprobe() -> str {
    for candidate in ["/opt/homebrew/bin/ffprobe", "ffprobe"] {
        try {
            if run([candidate, "-version"]).exit_code == 0 { return candidate }
        } catch FileNotFoundError {
        }
    }
    return ""
}

fn _entry(tool: str, path: str, what: str) -> str {
    let r = run(
        [
            tool,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            what,
            "-of",
            "csv=p=0",
            path,
        ]
    )
    return r.stdout.strip()
}

fn _work_dir(name: str) -> str {
    let dir = f"{temp_dir()}/jaithon_video_{pid()}_{name}"
    Path(dir).mkdir(parents: true, exist_ok: true)
    return dir
}

fn _scene() -> Scene {
    let scene = Scene()
    scene.add_mesh(plane(40.0, 40.0), Material([0.35, 0.36, 0.4, 1.0], roughness: 0.8))
    scene.add_mesh(
        sphere(0.8),
        Material([0.9, 0.7, 0.3, 1.0], metallic: 1.0, roughness: 0.25),
        transform(quat(), vec3(0.0, 0.0, 0.8))
    )
    scene.add_mesh(
        box(1.0, 1.0, 1.0),
        Material([0.8, 0.15, 0.12, 1.0], roughness: 0.4),
        transform(quat.from_axis_angle(vec3(0.0, 0.0, 1.0), 0.6), vec3(2.0, 1.0, 0.5))
    )
    scene.add_light(
        PointLight(vec3(-1.0, -2.0, 3.0), [1.0, 0.8, 0.6], intensity: 15.0, range: 12.0)
    )
    return scene
}

fn _camera(t: float) -> Camera {
    let a = 0.4 + 1.2 * t
    return Camera(look_at(vec3(6.0 * math.cos(a), 6.0 * math.sin(a), 2.5), vec3(0.0, 0.0, 0.7)))
}

fn _mean_abs_diff(a: array[any], b: array[any], count: int) -> float {
    let x = a.raw()
    let y = b.raw()
    var total = 0.0
    var n = 0
    var i = 0
    while i < count {
        let p = x[i]
        let q = y[i]
        total += math.abs((p & 255) - (q & 255)) + math.abs((p >> 8 & 255) - (q >> 8 & 255))
        total += math.abs((p >> 16 & 255) - (q >> 16 & 255))
        n += 3
        i += 5
    }
    return total / n
}

fn test_a_rotating_scene_records_to_hevc() -> void {
    let probe_tool = _ffprobe()
    if not is_available() or probe_tool == "" { return }
    let dir = _work_dir("hevc")
    defer { Path(dir).remove(recursive: true) }
    let scene = _scene()
    defer { scene.free() }
    let path = f"{dir}/rot.mp4"
    assert_eq(
        record_scene(scene, _camera, path, frames: 60, width: 640, height: 360, fps: 30.0),
        60
    )
    assert_eq(_entry(probe_tool, path, "stream=codec_name"), "hevc")
    assert_eq(_entry(probe_tool, path, "stream=nb_read_frames"), "60")
    assert_eq(_entry(probe_tool, path, "stream=width"), "640")
    assert_eq(_entry(probe_tool, path, "stream=height"), "360")
    assert_near(float(_entry(probe_tool, path, "stream=duration")), 2.0, 0.04)
    let info = probe(path)
    assert_eq((info.width, info.height), (640, 360))
    assert_near(info.fps, 30.0, 0.01)

    let frames = extract_frames(path, f"{dir}/frames", 0.5)
    assert_eq(frames.len(), 4)
    for f in frames { assert_true(Path(f).exists()) }

    let (first, w, h) = read_frame(path, 0.0)
    let (mid, _w, _h) = read_frame(path, 1.0)
    let (late, _w2, _h2) = read_frame(path, 1.9)
    assert_true(_mean_abs_diff(first, mid, w * h) > 2.0)
    assert_true(_mean_abs_diff(mid, late, w * h) > 2.0)

    let target = Target.offscreen_target(640, 360)
    defer { target.free() }
    let renderer = Renderer(target)
    renderer.render(scene, _camera(0.0), wait: true)
    let reference = target.capture()
    assert_true(_mean_abs_diff(first, reference, w * h) < 3.0)
    assert_true(_mean_abs_diff(first, reference, w * h) < _mean_abs_diff(mid, reference, w * h))

    let sheet = contact_sheet(path, f"{dir}/sheet.png", count: 6, columns: 3, thumb_width: 160)
    assert_true(Path(sheet).exists())
}

fn test_pixels_write_an_odd_sized_h264_mov_with_explicit_times() -> void {
    let probe_tool = _ffprobe()
    if not is_available() or probe_tool == "" { return }
    let dir = _work_dir("odd")
    defer { Path(dir).remove(recursive: true) }
    let path = f"{dir}/odd.mov"
    let video = VideoWriter(path, 101, 75, fps: 10.0, codec: "h264", quality: 0.9)
    let pixels = array(U32, 101 * 75, device: CPU)
    for i in 0..101 * 75 { pixels[i] = 0xFF2020F0 }
    for k in 0..10 { video.write(pixels, time: k * 0.1) }
    assert_eq(video.close(), 10)
    assert_eq(video.close(), 10)
    assert_eq(_entry(probe_tool, path, "stream=codec_name"), "h264")
    assert_eq(_entry(probe_tool, path, "stream=nb_read_frames"), "10")
    assert_eq(_entry(probe_tool, path, "stream=width"), "102")
    assert_eq(_entry(probe_tool, path, "stream=height"), "76")
    let (px, w, h) = read_frame(path, 0.5)
    let p = px.raw()[h // 2 * w + w // 2]
    assert_near(p & 255, 0xF0, 12.0)
    assert_near(p >> 16 & 255, 0x20, 12.0)
}

fn test_video_writer_rejects_bad_use() -> void {
    if not is_available() { return }
    let dir = _work_dir("bad")
    defer { Path(dir).remove(recursive: true) }
    assert_throws(ValueError, || VideoWriter(f"{dir}/a.mp4", 64, 64, codec: "vp9"))
    assert_throws(ValueError, || VideoWriter(f"{dir}/b.mp4", 0, 64))
    let video = VideoWriter(f"{dir}/c.mp4", 16, 16, fps: 10.0)
    let pixels = array(U32, 256, device: CPU)
    video.write(pixels, time: 1.0)
    assert_throws(RuntimeError, || video.write(pixels, time: 0.5))
    assert_throws(ValueError, || video.write(array(U32, 100, device: CPU)))
    let wrong = Target.offscreen_target(32, 32)
    defer { wrong.free() }
    assert_throws(RuntimeError, || video.write(wrong))
    video.close()
    assert_throws(RuntimeError, || video.write(pixels))
}

fn test_the_ffmpeg_pipe_fallback_writes_an_odd_sized_video() -> void {
    let probe_tool = _ffprobe()
    if probe_tool == "" or run(["ffmpeg", "-version"]).exit_code != 0 { return }
    let dir = _work_dir("pipe")
    defer { Path(dir).remove(recursive: true) }
    let path = f"{dir}/pipe.mp4"
    set_env("JAITHON_VIDEO_FFMPEG", "1")
    defer { unset_env("JAITHON_VIDEO_FFMPEG") }
    let video = VideoWriter(path, 101, 75, fps: 10.0, codec: "hevc")
    let pixels = array(U32, 101 * 75, device: CPU)
    for i in 0..101 * 75 { pixels[i] = 0xFF2020F0 }
    for _ in 0..5 { video.write(pixels) }
    assert_eq(video.close(), 5)
    assert_eq(_entry(probe_tool, path, "stream=codec_name"), "hevc")
    assert_eq(_entry(probe_tool, path, "stream=nb_read_frames"), "5")
    assert_eq(_entry(probe_tool, path, "stream=width"), "102")
    assert_eq(_entry(probe_tool, path, "stream=height"), "76")
}
