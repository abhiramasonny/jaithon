#: NavFn phase timings on the TB3 sandbox costmap: ./jaithon run packages/jainav2/bench/bench_navfn.jai
from std.time import monotonic_ns
from jainav2.planners.navfn import NavFn, k_set_costmap, k_navfn, k_calc_path
from jainav2.map_server.map_io import load_map_from_yaml
from jainav2.costmap.costmap_2d import Costmap2D

fn ms(t0: int) -> float { return float(monotonic_ns() - t0) / 1e6 }

fn main() -> void {
    let (_s, g) = load_map_from_yaml("packages/jainav2/share/nav2_bringup/maps/tb3_sandbox.yaml")
    let c = Costmap2D.from_occupancy_grid(g ?? (throw ValueError("map")))
    for c0 in 0..c.costmap.len() {
        if c.costmap[c0] == 255 { c.costmap[c0] = 255 }
    }
    let nf = NavFn(c.size_x, c.size_y)
    for _r in 0..12 {
        var t = monotonic_ns()
        nf.set_nav_arr(c.size_x, c.size_y)
        let a = ms(t)
        t = monotonic_ns()
        nf.set_costmap(c.costmap, true)
        let b = ms(t)
        nf.set_start([120, 130])
        nf.set_goal([250, 260])
        t = monotonic_ns()
        nf.calc_nav_fn_dijkstra(true)
        let d = ms(t)
        t = monotonic_ns()
        let n = nf.calc_path(c.size_x * 4)
        let e = ms(t)
        print(
            f"alloc {a:.3f} ms, costmap {b:.3f} ms, propagate {d:.3f} ms ({nf.cycles_used} cycles), path {e:.3f} ms ({n} pts), tier {__prim__.tier_stats()}"
        )
    }
}
