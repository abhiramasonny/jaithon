#: nav2_voxel_grid::VoxelGrid: a column of 16 voxels per cell packed in a uint32 (low 16 bits "seen", high 16
#: "marked"), 3D Bresenham clearing into a 2D costmap, and column queries.
from std.math import sqrt

pub let FREE: int = 0
pub let UNKNOWN: int = 1
pub let MARKED: int = 2

const UNKNOWN_COL: int = 65535

@compile
pub fn k_bits_below(n0: int, threshold: int) -> bool {
    var n: int = n0
    var count: int = 0
    while n != 0 {
        count += 1
        if count > threshold { return false }
        n = n & n - 1
    }
    return true
}

#: VoxelGrid::raytraceLine with ClearVoxelInMap (mode 0), ClearVoxel (1) or MarkVoxel (2) over `data`/`costmap`.
@compile
pub fn k_voxel_line(
    data: list[int],
    costmap: list[int],
    size_x: int,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    max_length: int,
    min_length: int,
    mode: int,
    unknown_threshold: int,
    mark_threshold: int,
    free_cost: int,
    unknown_cost: int
) -> void {
    let dist: float = sqrt((x0 - x1) * (x0 - x1) + (y0 - y1) * (y0 - y1) + (z0 - z1) * (z0 - z1))
    if int(dist) < min_length { return }
    var scale: float = 1.0
    var mx0: float = x0
    var my0: float = y0
    var mz0: float = z0
    if dist > 0.0 {
        scale = float(max_length) / dist
        if scale > 1.0 { scale = 1.0 }
        mx0 = x0 + (x1 - x0) / dist * float(min_length)
        my0 = y0 + (y1 - y0) / dist * float(min_length)
        mz0 = z0 + (z1 - z0) / dist * float(min_length)
    }
    let dx: int = int(x1) - int(mx0)
    let dy: int = int(y1) - int(my0)
    let dz: int = int(z1) - int(mz0)
    var adx: int = dx
    if adx < 0 { adx = -adx }
    var ady: int = dy
    if ady < 0 { ady = -ady }
    var adz: int = dz
    if adz < 0 { adz = -adz }
    var sx: int = -1
    if dx > 0 { sx = 1 }
    var sy: int = -size_x
    if dy > 0 { sy = size_x }
    var sz: int = -1
    if dz > 0 { sz = 1 }
    var z_mask: int = 65537 << int(mz0) & 4294967295
    var offset: int = int(my0) * size_x + int(mx0)
    var da: int = 0
    var db: int = 0
    var dc: int = 0
    var kind: int = 0
    if adx >= ady and adx >= adz {
        da = adx
        db = ady
        dc = adz
        kind = 0
    } elif ady >= adz {
        da = ady
        db = adx
        dc = adz
        kind = 1
    } else {
        da = adz
        db = adx
        dc = ady
        kind = 2
    }
    var error_b: int = da // 2
    var error_c: int = da // 2
    let ml: int = int(scale * float(da))
    var end: int = da
    if ml < end { end = ml }
    for i in 0..end + 1 {
        if mode == 0 {
            var col: int = data[offset] & 4294967295 - z_mask
            data[offset] = col
            let unknown_bits: int = col >> 16 & 65535 ^ col & 65535
            let marked_bits: int = col >> 16
            if k_bits_below(marked_bits, mark_threshold) {
                if k_bits_below(unknown_bits, unknown_threshold) {
                    costmap[offset] = free_cost
                } else {
                    costmap[offset] = unknown_cost
                }
            }
        } elif mode == 1 {
            data[offset] = data[offset] & 4294967295 - z_mask
        } else {
            data[offset] = data[offset] | z_mask
        }
        if i == end { break }
        if kind == 0 {
            offset += sx
        } elif kind == 1 {
            offset += sy
        } else {
            if sz > 0 { z_mask = z_mask << 1 & 4294967295 } else { z_mask = z_mask >> 1 }
        }
        error_b += db
        error_c += dc
        if error_b >= da {
            if kind == 0 {
                offset += sy
            } else {
                offset += sx
            }
            error_b -= da
        }
        if error_c >= da {
            if kind == 2 {
                offset += sy
            } else {
                if sz > 0 { z_mask = z_mask << 1 & 4294967295 } else { z_mask = z_mask >> 1 }
            }
            error_c -= da
        }
    }
}

pub class VoxelGrid {
    pub var size_x: int
    pub var size_y: int
    pub var size_z: int
    pub var data: list[int]

    pub fn init(self, size_x: int, size_y: int, size_z: int) {
        self.size_x = size_x
        self.size_y = size_y
        self.size_z = min(size_z, 16)
        self.data = __prim__.list_filled(size_x * size_y, UNKNOWN_COL)
    }

    pub fn resize(self, size_x: int, size_y: int, size_z: int) -> void {
        if size_x == self.size_x and size_y == self.size_y and size_z == self.size_z {
            self.reset()
            return
        }
        self.size_x = size_x
        self.size_y = size_y
        self.size_z = min(size_z, 16)
        self.data = __prim__.list_filled(size_x * size_y, UNKNOWN_COL)
    }

    pub fn reset(self) -> void { for i in 0..self.data.len() { self.data[i] = UNKNOWN_COL } }

    pub fn mark_voxel(self, x: int, y: int, z: int) -> void {
        if x >= self.size_x or y >= self.size_y or z >= self.size_z { return }
        self.data[y * self.size_x + x] = self.data[y * self.size_x + x] | 65537 << z
    }

    #: Mark (x, y, z); true when the column now has more marked voxels than `marked_threshold`.
    pub fn mark_voxel_in_map(self, x: int, y: int, z: int, marked_threshold: int) -> bool {
        if x >= self.size_x or y >= self.size_y or z >= self.size_z { return false }
        let i = y * self.size_x + x
        self.data[i] = self.data[i] | 65537 << z
        return not k_bits_below(self.data[i] >> 16, marked_threshold)
    }

    pub fn clear_voxel(self, x: int, y: int, z: int) -> void {
        if x >= self.size_x or y >= self.size_y or z >= self.size_z { return }
        let i = y * self.size_x + x
        self.data[i] = self.data[i] & 4294967295 - (65537 << z)
    }

    pub fn clear_voxel_column(self, index: int) -> void { self.data[index] = 0 }

    fn _in(self, x: float, y: float, z: float) -> bool {
        return x < float(self.size_x) and y < float(self.size_y) and z < float(self.size_z)
    }

    pub fn clear_voxel_line_in_map(
        self,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
        costmap: list[int]?,
        unknown_threshold: int,
        mark_threshold: int,
        free_cost: int = 0,
        unknown_cost: int = 255,
        max_length: int = 4294967295,
        min_length: int = 0
    ) -> void {
        if not self._in(x0, y0, z0) or not self._in(x1, y1, z1) { return }
        if costmap is null {
            k_voxel_line(
                self.data,
                self.data,
                self.size_x,
                x0,
                y0,
                z0,
                x1,
                y1,
                z1,
                max_length,
                min_length,
                1,
                0,
                0,
                0,
                0
            )
            return
        }
        let c: list[int] = costmap ?? []
        k_voxel_line(
            self.data,
            c,
            self.size_x,
            x0,
            y0,
            z0,
            x1,
            y1,
            z1,
            max_length,
            min_length,
            0,
            unknown_threshold,
            mark_threshold,
            free_cost,
            unknown_cost
        )
    }

    pub fn mark_voxel_line(
        self,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
        max_length: int = 4294967295
    ) -> void {
        if not self._in(x0, y0, z0) or not self._in(x1, y1, z1) { return }
        k_voxel_line(
            self.data,
            self.data,
            self.size_x,
            x0,
            y0,
            z0,
            x1,
            y1,
            z1,
            max_length,
            0,
            2,
            0,
            0,
            0,
            0
        )
    }

    pub fn get_voxel(self, x: int, y: int, z: int) -> int {
        if x >= self.size_x or y >= self.size_y or z >= self.size_z { return UNKNOWN }
        var r = self.data[y * self.size_x + x] & 65537 << z
        var bits = 0
        while r != 0 {
            bits += 1
            r = r & r - 1
        }
        if bits < 1 { return FREE }
        if bits < 2 { return UNKNOWN }
        return MARKED
    }

    pub fn get_voxel_column(
        self,
        x: int,
        y: int,
        unknown_threshold: int = 0,
        marked_threshold: int = 0
    ) -> int {
        if x >= self.size_x or y >= self.size_y { return UNKNOWN }
        let col = self.data[y * self.size_x + x]
        let unknown_bits = col >> 16 & 65535 ^ col & 65535
        if not k_bits_below(col >> 16, marked_threshold) { return MARKED }
        if not k_bits_below(unknown_bits, unknown_threshold) { return UNKNOWN }
        return FREE
    }
}
