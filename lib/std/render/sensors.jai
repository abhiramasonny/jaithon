#: Offscreen, deterministic sensors: an RGB, depth and segmentation camera with plumb-bob distortion and a
#: ray-traced lidar, writing `std.gpu` arrays in place (reading one waits for the render).
from std.gpu.launch import F32, GPU, Launch, U32, adopt, array
from std.linalg import transform, vec3
from std.render.camera import Camera, Intrinsics, pose16, view_record
from std.render.frame import BASIC, RenderSettings, Renderer, Target
from std.render.scene import Scene
import std.math

#: A camera sensor. `rgb()` holds packed RGBA8 (red in the low byte, sRGB), `depth()` metric distance
#: along the optical axis in meters (+inf where nothing was hit), `instances()` and `classes()` the
#: segmentation ids of each pixel's node (0 for background). Row `v` starts at `v * width`.
#:
#: With `mode` `RASTER` or `PATHTRACE` the color image is photoreal: it renders through that `Renderer` mode
#: at exactly these intrinsics (distorted cameras render a wider pinhole image and undistort it, as in
#: `BASIC`), averaging `spp` jittered frames or path samples, with `settings` noise and exposure applied
#: before the display transform. Depth and segmentation always come from the exact geometry pass, so they
#: match the color image pixel for pixel, alpha masks and wind included.
pub class CameraSensor {
    pub let intrinsics: Intrinsics
    pub var near: float
    pub var far: float
    pub var exposure: float
    pub var samples: int
    pub var mode: int
    pub var settings: RenderSettings
    pub var spp: int
    var _target: Target?
    var _renderer: Renderer?
    var _staging: list[array[any]]
    let _rgb: array[any]?
    let _depth: array[any]?
    let _instances: array[any]?
    let _classes: array[any]?

    #: A sensor producing the outputs switched on, multisampled 4x for `rgb` unless `samples` is 1.
    pub fn init(
        self,
        intrinsics: Intrinsics,
        rgb: bool = true,
        depth: bool = false,
        segmentation: bool = false,
        near: float = 0.05,
        far: float = 200.0,
        exposure: float = 1.0,
        samples: int = 4,
        mode: int = BASIC,
        settings: RenderSettings? = null,
        spp: int = 8
    ) {
        self.intrinsics = intrinsics
        self.near = near
        self.far = far
        self.exposure = exposure
        self.samples = samples
        self.mode = mode
        self.settings = settings ?? RenderSettings()
        self.spp = spp
        self._target = null
        self._renderer = null
        self._staging = []
        let n = intrinsics.width * intrinsics.height
        self._rgb = if rgb { array(U32, n, device: GPU) } else { null }
        self._depth = if depth { array(F32, n, device: GPU) } else { null }
        self._instances = if segmentation { array(U32, n, device: GPU) } else { null }
        self._classes = if segmentation { array(U32, n, device: GPU) } else { null }
    }

    fn _need(self, a: array[any]?, what: str) -> array[any] {
        if a is null { throw ValueError(f"this camera was made without {what}") }
        return a
    }

    #: The color image, packed RGBA8 per pixel.
    pub fn rgb(self) -> array[any] { return self._need(self._rgb, "rgb") }

    #: The depth image in meters.
    pub fn depth(self) -> array[any] { return self._need(self._depth, "depth") }

    #: The per-pixel instance ids.
    pub fn instances(self) -> array[any] { return self._need(self._instances, "segmentation") }

    #: The per-pixel class ids.
    pub fn classes(self) -> array[any] { return self._need(self._classes, "segmentation") }

    #: The outputs that exist.
    pub fn outputs(self) -> list[array[any]] {
        var out: list[array[any]] = []
        for a in [self._rgb, self._depth, self._instances, self._classes] {
            if a is not null { out.push(a) }
        }
        return out
    }

    #: Render `scene` from `pose` (body to world, X forward). With `wait` the call returns after the
    #: GPU is done; otherwise reading an output waits.
    pub fn render(self, scene: Scene, pose: transform, wait: bool = true) -> Launch {
        let rec = view_record(
            pose,
            self.intrinsics,
            self.near,
            self.far,
            self.exposure,
            0.0,
            self.samples
        )
        let st = |a| if a is not null { a._storage() } else { null }
        if self.mode != BASIC {
            return self._photoreal(scene, pose, rec, wait)
        }
        let slot = __prim__.render_camera(
            scene.handle,
            rec,
            st(self._rgb),
            st(self._depth),
            st(self._instances),
            st(self._classes)
        )
        let l = adopt("camera", slot, self.outputs())
        if wait { l.wait() }
        return l
    }

    fn _photoreal(self, scene: Scene, pose: transform, rec: list[float], wait: bool) -> Launch {
        let st = |a| if a is not null { a._storage() } else { null }
        var last: Launch? = null
        if self._depth is not null or self._instances is not null {
            let slot = __prim__.render_camera(
                scene.handle,
                rec,
                null,
                st(self._depth),
                st(self._instances),
                st(self._classes)
            )
            var outs: list[array[any]] = []
            for a in [self._depth, self._instances, self._classes] {
                if a is not null { outs.push(a) }
            }
            last = adopt("camera", slot, outs)
        }
        let rgb = self._rgb
        if rgb is not null {
            let k = self.intrinsics
            let src = __prim__.render_source_intrinsics(rec)
            let warp = k.distorted()
            let w = if warp { int(src[4]) } else { k.width }
            let h = if warp { int(src[5]) } else { k.height }
            var t = self._target
            if t is null or t.size() != (w, h) {
                if t is not null { t.free() }
                let fresh = Target.offscreen_target(w, h, 1)
                self._target = fresh
                self._renderer = Renderer(fresh, self.mode, self.settings)
                t = fresh
            }
            let target = t ?? (throw RuntimeError("no target"))
            let r = self._renderer ?? (throw RuntimeError("no renderer"))
            r.mode = self.mode
            r.settings = self.settings
            let cam = Camera(pose, near: self.near, far: self.far, exposure: self.exposure)
            cam.lens = Intrinsics(w, h, src[0], src[1], src[2], src[3])
            r.render_still(scene, cam, self.spp)
            let slot = if warp {
                __prim__.render_target_remap(target.handle, rec, rgb._storage())
            } else {
                __prim__.render_capture(target.handle, rgb._storage())
            }
            last = adopt("camera", slot, [rgb])
        }
        let l = last ?? (throw ValueError("this camera has no outputs"))
        if wait {
            for a in self.outputs() { a.sync() }
        }
        return l
    }

    #: Render with a rolling shutter: rows are read top to bottom over `readout` seconds starting at `t`, in
    #: `bands` strips; strip `k` is rendered at its own time from `pose_at(time)`, which may also move the
    #: scene. Every output (color, depth, segmentation) gets the same row timing.
    pub fn render_rolling(
        self,
        scene: Scene,
        pose_at: fn(float) -> transform,
        t: float,
        readout: float,
        bands: int = 16
    ) -> void {
        let outs = self.outputs()
        let w = self.intrinsics.width
        let h = self.intrinsics.height
        if self._staging.len() != outs.len() {
            self._staging = [array(a.elem, a.len(), device: GPU) for a in outs]
        }
        let n = max(1, min(bands, h))
        for k in 0..n {
            let tk = t + readout * (k + 0.5) / n
            let _l = self.render(scene, pose_at(tk), wait: true)
            let r0 = k * h // n
            let r1 = (k + 1) * h // n
            for (i, src) in outs.enumerate() {
                let dst = self._staging[i]
                adopt("rows", __prim__.render_copy_bytes(src._storage(), dst._storage(), r0 * w * 4, (r1 - r0) * w * 4), [dst]).wait()
            }
        }
        for (i, dst) in outs.enumerate() {
            let src = self._staging[i]
            adopt("rows", __prim__.render_copy_bytes(src._storage(), dst._storage(), 0, w * h * 4), [dst]).wait()
        }
    }

    #: Release the photoreal render target, if one was made.
    pub fn free(self) -> void {
        let t = self._target
        if t is not null { t.free() }
        self._target = null
        self._renderer = null
    }
}

#: A spinning lidar ray traced against every triangle node. `ranges[c * samples + k]` is the
#: distance in meters along ray `k` of channel `c` (+inf for no return within `range_max`, -inf
#: closer than `range_min`), `intensities` the hit node's `retro`, and `points` (when asked for)
#: x, y, z, intensity in the sensor frame (NaN for no return).
pub class Lidar {
    pub let channels: int
    pub let samples: int
    pub var h_min: float
    pub var h_max: float
    pub var v_min: float
    pub var v_max: float
    pub var range_min: float
    pub var range_max: float
    pub var noise: float
    pub var seed: int
    pub var elevations: list[float]?
    pub var frame: int
    pub let ranges: array[any]
    pub let intensities: array[any]
    pub let points: array[any]?

    #: `channels` rings from `v_min` to `v_max` and `samples` azimuths from `h_min` to `h_max`
    #: (radians); a full circle spaces azimuths by `2 pi / samples`. `noise` is the Gaussian range
    #: standard deviation in meters, seeded by `seed` and the scan count.
    pub fn init(
        self,
        channels: int = 16,
        samples: int = 1024,
        v_min: float = -0.2618,
        v_max: float = 0.2618,
        h_min: float = -3.14159265358979,
        h_max: float = 3.14159265358979,
        range_min: float = 0.1,
        range_max: float = 100.0,
        noise: float = 0.0,
        seed: int = 1,
        with_points: bool = false
    ) {
        if channels <= 0 or samples <= 0 {
            throw ValueError("a lidar needs at least one channel and one sample")
        }
        self.channels = channels
        self.samples = samples
        self.v_min = v_min
        self.v_max = v_max
        self.h_min = h_min
        self.h_max = h_max
        self.range_min = range_min
        self.range_max = range_max
        self.noise = noise
        self.seed = seed
        self.elevations = null
        self.frame = 0
        let n = channels * samples
        self.ranges = array(F32, n, device: GPU)
        self.intensities = array(F32, n, device: GPU)
        self.points = if with_points { array(F32, n * 4, device: GPU) } else { null }
    }

    fn _full(self) -> bool { return self.h_max - self.h_min >= 2.0 * math.PI - 1e-4 }

    #: The azimuth of column `k` in radians.
    pub fn azimuth(self, k: int) -> float {
        if self.samples == 1 { return self.h_min }
        let span = self.h_max - self.h_min
        let step = if self._full() { span / self.samples } else { span / (self.samples - 1) }
        return self.h_min + step * k
    }

    #: The elevation of channel `c` in radians.
    pub fn elevation(self, c: int) -> float {
        let e = self.elevations
        if e is not null { return e[c] }
        if self.channels == 1 { return self.v_min }
        return self.v_min + (self.v_max - self.v_min) / (self.channels - 1) * c
    }

    #: The unit direction of ray (`c`, `k`) in the sensor frame.
    pub fn direction(self, c: int, k: int) -> vec3 {
        let el = self.elevation(c)
        let az = self.azimuth(k)
        return vec3(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    }

    #: Cast every ray from `pose` (sensor to world) into `scene`.
    pub fn scan(self, scene: Scene, pose: transform, wait: bool = true) -> Launch {
        scene.sync_instances()
        var rec = pose16(pose)
        rec.extend(
            [
                self.h_min,
                self.h_max,
                self.v_min,
                self.v_max,
                self.range_min,
                self.range_max,
                self.noise,
            ]
        )
        rec.extend([float(self.channels), float(self.samples), float(self.seed), float(self.frame)])
        self.frame += 1
        var outs: list[array[any]] = [self.ranges, self.intensities]
        let pts = self.points
        if pts is not null { outs.push(pts) }
        let ps = if pts is not null { pts._storage() } else { null }
        let slot = __prim__.render_lidar(
            scene.handle,
            rec,
            self.elevations,
            self.ranges._storage(),
            self.intensities._storage(),
            ps
        )
        let l = adopt("lidar", slot, outs)
        if wait { l.wait() }
        return l
    }
}

#: Cameras for many independent worlds in one GPU submission (vectorized simulation and RL). World `w` of
#: `scene` is every node whose instance array (`Scene.add_instances`) holds at least `worlds` elements, drawn
#: with element `w`, plus every non-instanced node, seen from element `w` of `poses` (an array of `transform`
#: or `mat44`, body to world, X forward). Outputs are world-major: pixel `(u, v)` of world `w` is at
#: `(w * height + v) * width + u` in `rgb()` (packed sRGB RGBA8), `depth()` (meters along the optical axis,
#: +inf for nothing) and `instances()`. Shading is sensor grade: sun, sky ambient and base color textures,
#: without shadows. Pose and instance arrays are read in place, so physics kernels can write them directly.
#:
#: ```
#: let cams = BatchCamera(Intrinsics(64, 64, 50.0, 50.0, 31.5, 31.5), 4096, depth: true)
#: cams.render(scene, poses)
#: ```
pub class BatchCamera {
    pub let intrinsics: Intrinsics
    pub let worlds: int
    pub var near: float
    pub var far: float
    pub var exposure: float
    let _rgb: array[any]?
    let _depth: array[any]?
    let _instances: array[any]?

    #: Cameras of `intrinsics` for `worlds` worlds producing the outputs switched on.
    pub fn init(
        self,
        intrinsics: Intrinsics,
        worlds: int,
        rgb: bool = true,
        depth: bool = false,
        segmentation: bool = false,
        near: float = 0.05,
        far: float = 100.0,
        exposure: float = 1.0
    ) {
        self.intrinsics = intrinsics
        self.worlds = worlds
        self.near = near
        self.far = far
        self.exposure = exposure
        let n = intrinsics.width * intrinsics.height * worlds
        self._rgb = if rgb { array(U32, n, device: GPU) } else { null }
        self._depth = if depth { array(F32, n, device: GPU) } else { null }
        self._instances = if segmentation { array(U32, n, device: GPU) } else { null }
    }

    #: Every world's color image, packed RGBA8.
    pub fn rgb(self) -> array[any] {
        let a = self._rgb
        if a is null { throw ValueError("these cameras were made without rgb") }
        return a
    }

    #: Every world's depth image in meters.
    pub fn depth(self) -> array[any] {
        let a = self._depth
        if a is null { throw ValueError("these cameras were made without depth") }
        return a
    }

    #: Every world's instance ids.
    pub fn instances(self) -> array[any] {
        let a = self._instances
        if a is null { throw ValueError("these cameras were made without segmentation") }
        return a
    }

    #: Render every world from its pose in `poses`. With `wait` the call returns after the GPU is done.
    pub fn render(self, scene: Scene, poses: array[any], wait: bool = true) -> Launch {
        let name = poses.elem.name
        let fmt = if name == "mat44" { 1 } elif name == "transform" { 2 } else { 0 }
        if fmt == 0 { throw TypeError("poses must be an array of transform or mat44") }
        if poses.len() < self.worlds {
            throw ValueError(f"poses holds {poses.len()} of {self.worlds} worlds")
        }
        let rec = view_record(
            transform(),
            self.intrinsics,
            self.near,
            self.far,
            self.exposure,
            0.0,
            1
        )
        let st = |a| if a is not null { a._storage() } else { null }
        let slot = __prim__.render_batch(
            scene.handle,
            rec,
            poses._storage(),
            fmt,
            self.worlds,
            st(self._rgb),
            st(self._depth),
            st(self._instances)
        )
        var outs: list[array[any]] = []
        for a in [self._rgb, self._depth, self._instances] {
            if a is not null { outs.push(a) }
        }
        let l = adopt("batch", slot, outs)
        if wait { l.wait() }
        return l
    }
}
