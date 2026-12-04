#: nav2_smac_planner::Smoother: gradient descent on a path (data fidelity against smoothness over the 3 point
#: neighborhood) with Nav2's collision rollback, refinement passes and approximate path orientations. The
#: update arithmetic keeps the fused operations of the arm64 build of Nav2 1.3.14.
from std.math import atan2
from std.time import monotonic_ns
from jairos.msg.nav_msgs import Path
from jairos.msg.geometry_msgs import PoseStamped
from ..util.geometry import orientation_around_z_axis
from ..util.robot_utils import yaw_of
from ..util.fmath import fma

const PI: float = 3.141592653589793

#: One sweep of smoothImpl's inner loop over points 1..n-2. `nx`/`ny` are the points being updated, `ox`/`oy` the
#: data (the path the smoothing started from). Returns the summed change, or -1 when a point landed in an obstacle.
#: `mxy` carries the last in-bounds map cell (worldToMap leaves it untouched when out of bounds).
@compile
pub fn k_smooth_pass(
    ox: list[float],
    oy: list[float],
    nx: list[float],
    ny: list[float],
    n: int,
    data_w: float,
    smooth_w: float,
    cm: list[int],
    size_x: int,
    size_y: int,
    origin_x: float,
    origin_y: float,
    res: float,
    mxy: list[int]
) -> float {
    var change: float = 0.0
    for i in 1..n - 1 {
        let xi: float = ox[i]
        var yi: float = nx[i]
        var t: float = nx[i + 1] + nx[i - 1] - 2.0 * yi
        var y_new: float = yi + fma(data_w, xi - yi, smooth_w * t)
        var d: float = y_new - yi
        if d < 0.0 { d = -d }
        change = change + d
        nx[i] = y_new
        let yj: float = ny[i]
        t = ny[i + 1] + ny[i - 1] - 2.0 * yj
        let y2: float = yj + fma(data_w, oy[i] - yj, smooth_w * t)
        d = y2 - yj
        if d < 0.0 { d = -d }
        change = change + d
        ny[i] = y2
        if nx[i] >= origin_x and ny[i] >= origin_y {
            let mx: int = int((nx[i] - origin_x) / res)
            let my: int = int((ny[i] - origin_y) / res)
            if mx < size_x and my < size_y {
                mxy[0] = mx
                mxy[1] = my
            }
        }
        let cost: int = cm[mxy[1] * size_x + mxy[0]]
        if cost > 252 and cost != 255 { return -1.0 }
    }
    return change
}

pub class SmacSmoother {
    pub var tolerance: float
    pub var max_its: int
    pub var data_w: float
    pub var smooth_w: float
    pub var holonomic: bool
    pub var do_refinement: bool
    pub var refinement_num: int
    pub var min_turning_rad: float
    var _ctr: int
    var _mxy: list[int]

    pub fn init(self, params: dict[str, any]) {
        self.tolerance = params["tolerance"]
        self.max_its = params["max_iterations"]
        self.data_w = params["w_data"]
        self.smooth_w = params["w_smooth"]
        self.holonomic = params["holonomic"]
        self.do_refinement = params["do_refinement"]
        self.refinement_num = params["refinement_num"]
        self.min_turning_rad = 0.0
        self._ctr = 0
        self._mxy = [0, 0]
    }

    pub fn initialize(self, min_turning_radius: float) -> void {
        self.min_turning_rad = min_turning_radius
    }

    #: Smooth the path in place; returns whether every segment succeeded.
    pub fn smooth(self, path: Path, costmap: any, max_time: float) -> bool {
        if self.max_its == 0 { return false }
        let start = monotonic_ns()
        var success = true
        let segments = self.find_directional_path_segments(path)
        for seg in segments {
            if seg[1] - seg[0] > 10 {
                let n = seg[1] - seg[0] + 1
                var xs: list[float] = []
                var ys: list[float] = []
                for i in seg[0]..seg[1] + 1 {
                    xs.push(path.poses[i].pose.position.x)
                    ys.push(path.poses[i].pose.position.y)
                }
                let remaining = max_time - float(monotonic_ns() - start) / 1e9
                self._ctr = 0
                let ok = self.smooth_impl(xs, ys, costmap, remaining)
                success = success and ok
                for i in 0..n {
                    path.poses[seg[0] + i].pose.position.x = xs[i]
                    path.poses[seg[0] + i].pose.position.y = ys[i]
                }
                self.update_approximate_orientations(path, seg[0], seg[1])
            }
        }
        return success
    }

    #: smoothImpl over the segment's coordinates; the result lands in xs/ys.
    fn smooth_impl(self, xs: list[float], ys: list[float], cm: any, max_time: float) -> bool {
        let t0 = monotonic_ns()
        let n = xs.len()
        var new_x = xs.copy()
        var new_y = ys.copy()
        var last_x = xs.copy()
        var last_y = ys.copy()
        var its = 0
        var change = self.tolerance
        while change >= self.tolerance {
            its += 1
            change = 0.0
            if its >= self.max_its {
                self._assign(xs, ys, last_x, last_y)
                return false
            }
            if float(monotonic_ns() - t0) / 1e9 > max_time {
                self._assign(xs, ys, last_x, last_y)
                return false
            }
            let c = k_smooth_pass(
                xs,
                ys,
                new_x,
                new_y,
                n,
                self.data_w,
                self.smooth_w,
                cm.costmap,
                cm.size_x,
                cm.size_y,
                cm.origin_x,
                cm.origin_y,
                cm.resolution,
                self._mxy
            )
            if c < 0.0 {
                self._assign(xs, ys, last_x, last_y)
                return false
            }
            change = c
            last_x = new_x.copy()
            last_y = new_y.copy()
        }
        if self.do_refinement and self._ctr < self.refinement_num {
            self._ctr += 1
            self.smooth_impl(new_x, new_y, cm, max_time)
        }
        self._assign(xs, ys, new_x, new_y)
        return true
    }

    fn _assign(self, xs: list[float], ys: list[float], ax: list[float], ay: list[float]) -> void {
        for i in 0..xs.len() {
            xs[i] = ax[i]
            ys[i] = ay[i]
        }
    }

    pub fn find_directional_path_segments(self, path: Path) -> list[list[int]] {
        if self.holonomic { return [[0, path.poses.len() - 1]] }
        throw RuntimeError("non-holonomic smoothing needs the boundary condition expansions")
    }

    #: updateApproximatePathOrientations on the segment [first, last] (the segment is a copy in Nav2, so the
    #: indices are relative to its start).
    fn update_approximate_orientations(self, path: Path, first: int, last: int) -> void {
        var reversing = false
        let p = path.poses
        var dx = p[first + 2].pose.position.x - p[first + 1].pose.position.x
        var dy = p[first + 2].pose.position.y - p[first + 1].pose.position.y
        if not self.holonomic {
            let theta = atan2(dy, dx)
            let pt_yaw = yaw_of(p[first + 1].pose.orientation)
            var d = theta - pt_yaw
            while d > PI { d -= 2.0 * PI }
            while d < -PI { d += 2.0 * PI }
            if abs(d) > PI * 0.5 { reversing = true }
        }
        for i in first..last {
            dx = p[i + 1].pose.position.x - p[i].pose.position.x
            dy = p[i + 1].pose.position.y - p[i].pose.position.y
            var theta = atan2(dy, dx)
            if abs(dx) < 1e-4 and abs(dy) < 1e-4 { continue }
            if reversing { theta += PI }
            p[i].pose.orientation = orientation_around_z_axis(theta)
        }
    }
}
