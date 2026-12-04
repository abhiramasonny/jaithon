#: Theta* search time on the depot map (inflated like the planner scenarios): ./jaithon run packages/jainav2/bench/bench_theta.jai
from std.time import monotonic_ns
from jairos import Context
from jainav2.planners.theta_star import ThetaStar
from jainav2.map_server.map_io import load_map_from_yaml
from jainav2.costmap.costmap_2d import Costmap2D

fn ms(t0: int) -> float { return float(monotonic_ns() - t0) / 1e6 }

fn main() -> void {
    let (_s, g) = load_map_from_yaml("packages/jainav2/share/nav2_bringup/maps/depot.yaml")
    let c = Costmap2D.from_occupancy_grid(g ?? (throw ValueError("map")))
    let ts = ThetaStar()
    ts.costmap = c
    ts.w_euc_cost = 1.0
    ts.w_traversal_cost = 2.0
    for _r in 0..12 {
        ts.set_start_and_goal(280, 160, 80, 40)
        let t = monotonic_ns()
        let p = ts.generate_path(null)
        print(f"search {ms(t):.3f} ms, nodes {ts.nodes_opened}, cells {(p ?? []).len()}")
    }
}
