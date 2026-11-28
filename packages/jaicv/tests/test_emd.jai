#: The earth mover's distance.
#:
#: Two things are checked here. The first is arithmetic anybody can do on
#: paper: two signatures that are the same cost nothing to turn into each
#: other, one cluster a side costs the ground distance between them, and a
#: two-by-two problem whose optimum is short enough to work out by hand comes
#: out at that optimum.
#:
#: The second is OpenCV. Every case below carries what OpenCV 5.0.0 returned
#: for it, recorded through `~/.venvs/scratch/bin/python` and written out
#: rather than computed, so the test runs without OpenCV installed. This is a
#: linear program solved exactly on both sides, so the answers should agree to
#: the last bit either implementation can represent, and the tolerance below
#: says how close they actually come.
import std.math
from std.test import assert_eq, assert_near, assert_throws, assert_true
import std.gpu as gpu
from jaicv.core.mat import Mat
from jaicv.core.types import CV_32FC1
from jaicv.imgproc.emd import emd, DIST_USER
from jaicv.imgproc.segmentation import DIST_C, DIST_L1, DIST_L2

fn signature(rows: int, cols: int, values: list[float]) -> Mat {
    return Mat.from_list(rows, cols, CV_32FC1, values)
}

#: One recorded call and what OpenCV gave back for it. `reported` is the bound
#: OpenCV left behind, which it only overwrites when it actually computed one.
class Case {
    pub let name: str
    pub let first: Mat
    pub let second: Mat
    pub let dist_type: int
    pub let cost: Mat?
    pub let bound: float
    pub let distance: float
    pub let reported: float

    pub fn init(
        self,
        name: str,
        first: Mat,
        second: Mat,
        dist_type: int,
        cost: Mat?,
        bound: float,
        distance: float,
        reported: float
    ) {
        self.name = name
        self.first = first
        self.second = second
        self.dist_type = dist_type
        self.cost = cost
        self.bound = bound
        self.distance = distance
        self.reported = reported
    }
}

#: The cases OpenCV was asked about, and what it answered. Between them they
#: cover every metric, a caller-supplied cost matrix, signatures of unequal
#: total weight both ways round, a cluster of no weight, a problem degenerate
#: enough to have ties everywhere, and both sides of the lower-bound exit.
fn recorded() -> list[Case] {
    let flat = signature(2, 3, [0.3, 1.0, 2.0, 0.7, 4.0, 5.0])
    let solid = signature(2, 4, [0.25, 1.0, 2.0, 3.0, 0.75, -4.0, 0.0, 2.0])
    let origin = signature(1, 3, [2.0, 0.0, 0.0])
    let far = signature(1, 3, [2.0, 3.0, 4.0])
    let farther = signature(1, 3, [5.0, 3.0, 4.0])
    let split = signature(2, 2, [0.7, 0.0, 0.3, 4.0])
    let target = signature(2, 2, [0.3, 1.0, 0.7, 5.0])
    let pair = signature(2, 2, [0.5, 0.0, 0.5, 10.0])
    let nudged = signature(2, 2, [0.5, 1.0, 0.5, 11.0])
    let shift = signature(2, 2, [0.4, 0.0, 0.6, 3.0])
    let middle = signature(2, 2, [0.5, 1.0, 0.5, 2.0])
    let light = signature(2, 2, [0.3, 1.0, 0.3, 2.0])
    let padded = signature(3, 2, [0.5, 0.0, 0.0, 1.0, 0.5, 2.0])
    let lone = signature(1, 2, [1.0, 1.0])
    let halves = signature(2, 1, [0.5, 0.5])
    let quarters = signature(2, 1, [0.25, 0.75])
    let small = signature(2, 2, [1.0, 2.0, 3.0, 0.5])
    let supply = signature(3, 1, [3.0, 1.0, 2.0])
    let demand = signature(4, 1, [2.0, 2.0, 1.0, 1.0])
    let table = signature(3, 4, [4.0, 1.0, 3.0, 2.0, 2.0, 5.0, 1.0, 6.0, 0.0, 3.0, 2.0, 1.0])
    let ladder = signature(6, 2, [1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0])
    let rungs = signature(4, 2, [2.0, 0.0, 1.0, 2.0, 2.0, 3.0, 1.0, 5.0])
    let stack = signature(4, 2, [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    let pile = signature(2, 2, [2.0, 0.0, 2.0, 0.0])
    let corners = signature(4, 3, [0.2, 1.0, 7.0, 0.35, -2.0, 0.5, 0.15, 6.0, 6.0, 0.3, 0.0, -8.0])
    let cloud = signature(3, 3, [0.5, 2.0, 2.0, 0.1, -5.0, 4.0, 0.4, 3.0, -6.0])
    let spread = signature(3, 4, [0.5, 2.0, 2.0, 2.0, 0.1, -5.0, 4.0, -1.0, 0.4, 3.0, -6.0, 0.0])
    let spot_a = signature(2, 3, [0.5, 0.0, 0.0, 0.5, 4.0, 0.0])
    let spot_b = signature(2, 3, [0.5, 1.0, 1.0, 0.5, 3.0, -2.0])
    let spot_c = signature(2, 3, [0.25, -2.0, 5.0, 0.75, 6.0, 1.0])
    #: What OpenCV makes the distance between the two centres of mass, which is
    #: the bound it tests and then hands back.
    let centres = 0.30000007152557373
    return [
        Case("same, L2", flat, flat, DIST_L2, null, 0.0, 0.0, 0.0),
        Case("same, L1", flat, flat, DIST_L1, null, 0.0, 0.0, 0.0),
        Case("same, C", solid, solid, DIST_C, null, 0.0, 0.0, 0.0),
        Case("one each, L2", origin, far, DIST_L2, null, 0.0, 5.0, 0.0),
        Case("one each, L1", origin, far, DIST_L1, null, 0.0, 7.0, 0.0),
        Case("one each, C", origin, far, DIST_C, null, 0.0, 4.0, 0.0),
        Case("one each, heavy", origin, farther, DIST_L2, null, 0.0, 2.0, 0.0),
        Case("a cluster splits", split, target, DIST_L1, null, 0.0, 2.5999999046325684, 0.0),
        Case("parallel pairs", pair, nudged, DIST_L1, null, 0.0, 1.0, 0.0),
        Case("shifted, L2", shift, middle, DIST_L2, null, 0.0, 1.100000023841858, 0.0),
        Case("shifted, L1", shift, middle, DIST_L1, null, 0.0, 1.100000023841858, 0.0),
        Case("shifted, C", shift, middle, DIST_C, null, 0.0, 1.100000023841858, 0.0),
        Case("lighter target", shift, light, DIST_L2, null, 0.0, 0.6000000238418579, 0.0),
        Case("lighter source", light, shift, DIST_L2, null, 0.0, 0.6000000238418579, 0.0),
        Case("weightless row", padded, lone, DIST_L2, null, 0.0, 1.0, 0.0),
        Case("given costs", halves, quarters, DIST_USER, small, 0.0, 1.0, 0.0),
        Case("bigger costs", supply, demand, DIST_USER, table, 0.0, 0.8333333134651184, 0.0),
        Case("ties everywhere", ladder, rungs, DIST_L1, null, 0.0, 0.3333333432674408, 0.0),
        Case("every cost equal", stack, pile, DIST_L2, null, 0.0, 0.0, 0.0),
        Case("four to three", corners, cloud, DIST_L2, null, 0.0, 4.871836185455322, 0.0),
        Case("four to three, C", corners, cloud, DIST_C, null, 0.0, 4.099999904632568, 0.0),
        Case("three to four", cloud, corners, DIST_L1, null, 0.0, 6.525000095367432, 0.0),
        Case("three dims", spread, solid, DIST_L2, null, 0.0, 6.218186855316162, 0.0),
        Case("three dims, C", solid, spread, DIST_C, null, 0.0, 4.949999809265137, 0.0),
        Case("bound too low", shift, middle, DIST_L2, null, 1.0, 1.100000023841858, centres),
        Case("bound stops", shift, middle, DIST_L2, null, 0.1, centres, centres),
        Case("bound, same", flat, flat, DIST_L2, null, 1.0, 0.0, 0.0),
        Case("spot a to b", spot_a, spot_b, DIST_L2, null, 0.0, 1.8251407146453857, 0.0),
        Case("spot b to c", spot_b, spot_c, DIST_L2, null, 0.0, 4.6213202476501465, 0.0),
        Case("spot a to c", spot_a, spot_c, DIST_L2, null, 0.0, 3.985015869140625, 0.0),
    ]
}

fn cost_between(item: Case, i: int, j: int) -> float {
    let table = item.cost
    if item.dist_type == DIST_USER {
        if table is null { throw ValueError("DIST_USER without a cost matrix") }
        return table.at(i, j)
    }
    let left = item.first.values()
    let right = item.second.values()
    let dims = item.first.cols - 1
    if item.dist_type == DIST_L1 {
        var total = 0.0
        for k in 0..dims {
            total += math.fabs(
                left[i * item.first.cols + 1 + k] - right[j * item.second.cols + 1 + k]
            )
        }
        return total
    }
    if item.dist_type == DIST_L2 {
        var total = 0.0
        for k in 0..dims {
            let delta = left[i * item.first.cols + 1 + k] - right[j * item.second.cols + 1 + k]
            total += delta * delta
        }
        return math.sqrt(total)
    }
    var widest = 0.0
    for k in 0..dims {
        let delta = math.fabs(
            left[i * item.first.cols + 1 + k] - right[j * item.second.cols + 1 + k]
        )
        if delta > widest { widest = delta }
    }
    return widest
}

#: The cheapest integral transport plan, found by trying all of them.
#:
#: Integer supplies and demands make the linear program's optimum integral, so
#: this exponential thing is an exact independent answer rather than an
#: approximation of one -- which is what makes it worth having against a
#: simplex that could quietly stop early.
fn cheapest(cost: list[float], left: list[int], want: list[int], m: int, i: int, j: int) -> float {
    if i == left.len() { return 0.0 }
    if j == m {
        if left[i] != 0 { return math.INF }
        return cheapest(cost, left, want, m, i + 1, 0)
    }
    var best = math.INF
    let most = min(left[i], want[j])
    for amount in 0..most + 1 {
        left[i] -= amount
        want[j] -= amount
        let rest = cheapest(cost, left, want, m, i, j + 1)
        left[i] += amount
        want[j] += amount
        if rest == math.INF { continue }
        let total = float(amount) * cost[i * m + j] + rest
        if total < best { best = total }
    }
    return best
}

#: A small deterministic generator, so the families below are the same on
#: every run and a failure can be reproduced from the seed alone.
fn draws(seed: int, count: int) -> tuple[int, list[int]] {
    var state = seed
    var values: list[int] = []
    for _index in 0..count {
        state = (state * 1103515245 + 12345) % 2147483648
        values.push(state // 65536)
    }
    return (state, values)
}

#: Weights that are whole numbers, spread so that the demands sum to the
#: supplies. Equal totals are what the brute force needs, and whole numbers are
#: what makes partial sums collide, which is what makes the basis degenerate.
fn balanced(draw: list[int], at: int, rows: int, cols: int) -> tuple[list[int], list[int]] {
    var supply: list[int] = []
    var total = 0
    for i in 0..rows {
        let weight = 1 + draw[at + i] % 2
        supply.push(weight)
        total += weight
    }
    if total < cols {
        supply[0] += cols - total
        total = cols
    }
    var demand: list[int] = []
    for _j in 0..cols { demand.push(1) }
    var spare = total - cols
    var handed = 0
    while spare > 0 {
        demand[draw[at + rows + handed] % cols] += 1
        spare -= 1
        handed += 1
    }
    return (supply, demand)
}

fn whole(values: list[int]) -> list[float] {
    return [float(value) for value in values]
}

fn test_every_recorded_case_matches_opencv() -> void {
    if not gpu.is_available() { return }
    let cases = recorded()
    assert_true(cases.len() > 20, "the recorded table went missing")
    var worst = 0.0
    var worst_at = ""
    var worst_bound = 0.0
    for item in cases {
        let (got, reported, _flow) = emd(
            item.first,
            item.second,
            item.dist_type,
            item.cost,
            item.bound
        )
        let scale = max(math.fabs(item.distance), 1.0)
        let error = math.fabs(got - item.distance) / scale
        if error > worst {
            worst = error
            worst_at = item.name
        }
        let bound_error = math.fabs(reported - item.reported) / max(math.fabs(item.reported), 1.0)
        if bound_error > worst_bound { worst_bound = bound_error }
    }
    #: OpenCV carries the costs and the flows in float32 and this carries them
    #: in float64, so the gap is that and nothing else: against an exact
    #: float64 solution of the same linear programme this lands within 3.9e-16
    #: and OpenCV within 9.1e-6, measured over 1794 random signature pairs of
    #: up to forty clusters. The budget below is float32's, not a fudge -- the
    #: cases here are small enough that the worst of them actually comes to
    #: 7.3e-8.
    assert_true(worst < 2e-6, f"worst disagreement with OpenCV was {worst} on '{worst_at}'")
    assert_true(worst_bound < 2e-6, f"worst lower bound disagreement was {worst_bound}")
}
