#: nav2_smac_planner::CostmapDownsampler: a coarser copy of the costmap (max or min cost over each block) that the
#: Smac planners search instead of the full resolution one.
from ..costmap.costmap_2d import Costmap2D, NO_INFORMATION
from ..costmap.costmap_2d_ros import Costmap2DPublisher

@compile
pub fn k_downsample(
    src: list[int],
    dst: list[int],
    size_x: int,
    size_y: int,
    dsx: int,
    dsy: int,
    factor: int,
    use_min: int
) -> void {
    for ny in 0..dsy {
        for nx in 0..dsx {
            var cost: int = 0
            if use_min == 1 { cost = 255 }
            for j in 0..factor {
                let my: int = ny * factor + j
                if my >= size_y { continue }
                for i in 0..factor {
                    let mx: int = nx * factor + i
                    if mx >= size_x { continue }
                    let v: int = src[my * size_x + mx]
                    if use_min == 1 {
                        if v < cost { cost = v }
                    } else {
                        if v > cost { cost = v }
                    }
                }
            }
            dst[ny * dsx + nx] = cost
        }
    }
}

fn _ceil_div_f32(n: int, f: int) -> int {
    let q = __prim__.f32_round(float(n)) / float(f)
    let r = int(q)
    return if float(r) < q { r + 1 } else { r }
}

pub class CostmapDownsampler {
    pub var costmap: any
    pub var factor: int
    pub var use_min_cost_neighbor: bool
    pub var downsampled: Costmap2D?
    pub var publisher: Costmap2DPublisher?
    pub var dsx: int
    pub var dsy: int
    pub var dres: float

    pub fn init(self) {
        self.costmap = null
        self.factor = 1
        self.use_min_cost_neighbor = false
        self.downsampled = null
        self.publisher = null
        self.dsx = 0
        self.dsy = 0
        self.dres = 0.0
    }

    fn _update_size(self) -> void {
        self.dsx = _ceil_div_f32(self.costmap.size_x, self.factor)
        self.dsy = _ceil_div_f32(self.costmap.size_y, self.factor)
        self.dres = float(self.factor) * self.costmap.resolution
    }

    pub fn on_configure(
        self,
        node: any,
        global_frame: str,
        topic_name: str,
        costmap: any,
        factor: int,
        use_min_cost_neighbor: bool = false
    ) -> void {
        self.costmap = costmap
        self.factor = factor
        self.use_min_cost_neighbor = use_min_cost_neighbor
        self._update_size()
        let d = Costmap2D(
            self.dsx,
            self.dsy,
            self.dres,
            costmap.origin_x,
            costmap.origin_y,
            NO_INFORMATION
        )
        self.downsampled = d
        if node is not null {
            self.publisher = Costmap2DPublisher(node, d, global_frame, topic_name, false, 0.0)
        }
    }

    fn _each_pub(self, activate: bool) -> void {
        let p = self.publisher
        if p is null { return }
        let q = p ?? (throw RuntimeError("publisher"))
        for lp in [q.costmap_pub, q.costmap_raw_pub, q.costmap_update_pub, q.costmap_raw_update_pub] {
            if activate { lp.on_activate() } else { lp.on_deactivate() }
        }
    }

    pub fn on_activate(self) -> void { self._each_pub(true) }

    pub fn on_deactivate(self) -> void { self._each_pub(false) }

    pub fn on_cleanup(self) -> void {
        self.costmap = null
        self.downsampled = null
        self.publisher = null
    }

    pub fn downsample(self, factor: int) -> Costmap2D {
        self.factor = factor
        self._update_size()
        let d = self.downsampled ?? (throw RuntimeError("downsampler is not configured"))
        if d.size_x != self.dsx or d.size_y != self.dsy or d.resolution != self.dres {
            d.resize_map(
                self.dsx,
                self.dsy,
                self.dres,
                self.costmap.origin_x,
                self.costmap.origin_y
            )
        }
        k_downsample(self.costmap.costmap, d.costmap, self.costmap.size_x, self.costmap.size_y, self.dsx, self.dsy, self.factor, if self.use_min_cost_neighbor {
            1
        } else {
            0
        })
        let p = self.publisher
        if p is not null { (p ?? (throw RuntimeError("publisher"))).publish_costmap() }
        return d
    }
}
