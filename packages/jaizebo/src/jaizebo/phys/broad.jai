#: GPU sweep-and-prune for large scenes (a std.gpu kernel over float32 AABBs); the CPU broadphase lives in `kernels`.
from std.math import fabs
from std.gpu import GPU, F32, I32, array, atomic_add, kernel, launch, tid
from std.linalg import float32, i32
from .kernels import sort_by_min_x

@compile
fn _b_pack(
    n: int,
    aabb: list[float],
    order: list[int],
    box: list[float32],
    ids: list[i32]
) -> void {
    for i in 0..n {
        let g = order[i]
        ids[i] = g
        for k in 0..3 {
            let lo = aabb[6 * g + k]
            let hi = aabb[6 * g + 3 + k]
            box[6 * i + k] = lo - 1e-6 * (1.0 + fabs(lo))
            box[6 * i + 3 + k] = hi + 1e-6 * (1.0 + fabs(hi))
        }
    }
}

@compile
fn _b_unpack(m: int, found: list[i32], ids: list[i32], pairs: list[int]) -> void {
    for k in 0..m {
        let a = ids[found[2 * k]]
        let b = ids[found[2 * k + 1]]
        if a < b {
            pairs[2 * k] = a
            pairs[2 * k + 1] = b
        } else {
            pairs[2 * k] = b
            pairs[2 * k + 1] = a
        }
    }
}

@kernel
fn _b_sweep_kernel(box: array[float32], n: int, found: array[i32], count: array[i32], cap: int) {
    let i = tid()
    let ax1 = box[6 * i + 3]
    let ay0 = box[6 * i + 1]
    let az0 = box[6 * i + 2]
    let ay1 = box[6 * i + 4]
    let az1 = box[6 * i + 5]
    var j = i + 1
    while j < n {
        if box[6 * j] > ax1 { break }
        if box[6 * j + 1] <= ay1 and
            ay0 <= box[6 * j + 4] and
            box[6 * j + 2] <= az1 and
            az0 <= box[6 * j + 5] {
            let k = atomic_add(count, 0, 1)
            if k < cap {
                found[2 * k] = i
                found[2 * k + 1] = j
            }
        }
        j += 1
    }
}

#: Sweep-and-prune with the sweep on the GPU (Metal): the CPU sorts by min x, packs float32 boxes
#: (rounded outward), and one GPU thread per geom scans its x-overlaps. Same pairs as `sweep_and_prune`
#: up to float32 rounding (a superset); faster than the CPU sweep only for crowded scenes of many thousand geoms.
pub class GpuSweep {
    let _box: array[float32]
    let _ids: array[i32]
    let _found: array[i32]
    let _count: array[i32]
    let _n: int
    let _cap: int

    pub fn init(self, ngeom: int, cap: int) {
        self._n = ngeom
        self._cap = cap
        self._box = array(F32, 6 * ngeom, device: GPU)
        self._ids = array(I32, ngeom, device: GPU)
        self._found = array(I32, 2 * cap, device: GPU)
        self._count = array(I32, 1, device: GPU)
    }

    #: Candidate pairs into `pairs` (g1 < g2); `order` as for `sweep_and_prune`. Returns the count, or -1 past `cap`.
    pub fn pairs(self, aabb: list[float], order: list[int], pairs: list[int]) -> int {
        sort_by_min_x(self._n, aabb, order)
        _b_pack(self._n, aabb, order, self._box.raw(), self._ids.raw())
        self._count[0] = 0
        launch(_b_sweep_kernel, dim: self._n, inputs: [self._box, self._n, self._found, self._count, self._cap], device: GPU).wait()
        let m = self._count[0]
        if m > self._cap { return -1 }
        _b_unpack(m, self._found.raw(), self._ids.raw(), pairs)
        return m
    }
}
