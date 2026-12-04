#: map_io against Nav2 Jazzy's map_io (tests/golden/map_io, made by tools/oracle/map_io/run.sh): loaded grids
#: cell for cell, the bringup maps by hash and histogram, and saved images and YAML for every mode and format.
from jainav2.map_server.map_io import load_map_from_yaml, save_map_to_file, SaveParameters, MapMode
from jainav2.map_server.map_io import LOAD_MAP_SUCCESS, MAP_DOES_NOT_EXIST, INVALID_MAP_METADATA, map_mode_from_string
from jainav2.map_server.image import read_image
from jairos.msg.nav_msgs import OccupancyGrid
from std.io import read_file, read_bytes, Path
from std.json import parse
from std.os import temp_dir
from std.test import assert_eq, assert_true

let _G = "packages/jainav2/tests/golden/map_io"

fn _golden() -> list[dict[str, any]] {
    var out: list[dict[str, any]] = []
    for line in read_file(f"{_G}/loaded.jsonl").split("\n") {
        if line.strip() != "" { out.push(parse(line)) }
    }
    return out
}

fn _yaml_for(name: str) -> str {
    let synthetic = f"{_G}/inputs/{name}.yaml"
    if Path(synthetic).exists() { return synthetic }
    return f"packages/jainav2/share/nav2_bringup/maps/{name}.yaml"
}

fn _fnv(data: list[int]) -> str {
    var h = 1469598103934665603
    for v in data { h = (h ^ v & 255) *% 1099511628211 }
    let hi = h >> 32 & 0xFFFFFFFF
    let lo = h & 0xFFFFFFFF
    return f"{hi:08x}{lo:08x}"
}

fn test_loaded_grids_match_nav2() -> void {
    let golden = _golden()
    assert_eq(golden.len(), 17)
    for g in golden {
        let name: str = g["name"]
        let (status, grid) = load_map_from_yaml(_yaml_for(name))
        assert_eq(status, LOAD_MAP_SUCCESS, name)
        let m: OccupancyGrid = grid ?? (throw ValueError(name))
        assert_eq(m.info.width, g["width"], name)
        assert_eq(m.info.height, g["height"], name)
        assert_eq(m.info.resolution, g["resolution"], name)
        let o: list[float] = g["origin"]
        assert_eq(m.info.origin.position.x, o[0], name)
        assert_eq(m.info.origin.position.y, o[1], name)
        assert_eq(m.info.origin.orientation.z, o[5], name)
        assert_eq(m.info.origin.orientation.w, o[6], name)
        if g.has("data") {
            let want: list[int] = g["data"]
            for i in 0..want.len() { assert_eq(m.data[i], want[i], f"{name} cell {i}") }
        }
        assert_eq(_fnv(m.data), g["fnv1a"], name)
        assert_eq(m.header.frame_id, "map")
    }
}

fn test_load_errors() -> void {
    let (s1, g1) = load_map_from_yaml("")
    assert_eq(s1, MAP_DOES_NOT_EXIST)
    assert_true(g1 is null)
    let (s2, _g2) = load_map_from_yaml(f"{_G}/inputs/does_not_exist.yaml")
    assert_eq(s2, INVALID_MAP_METADATA)
}

fn test_saved_maps_match_nav2() -> void {
    let dir = temp_dir()
    var count = 0
    for g in _golden() {
        let name: str = g["name"]
        if not g.has("data") { continue }
        let (_s, grid) = load_map_from_yaml(_yaml_for(name))
        let m: OccupancyGrid = grid ?? (throw ValueError(name))
        for mode in ["trinary", "scale", "raw"] {
            for fmt in ["pgm", "png"] {
                let base = f"{name}_{mode}_{fmt}"
                let p = SaveParameters(f"{dir}/{base}", fmt, 0.25, 0.65, map_mode_from_string(mode))
                assert_true(save_map_to_file(m, p), base)
                assert_eq(
                    read_file(f"{dir}/{base}.yaml"),
                    read_file(f"{_G}/saved/{base}.yaml"),
                    base
                )
                let ours = read_image(f"{dir}/{base}.{fmt}")
                let theirs = read_image(f"{_G}/saved/{base}.{fmt}")
                assert_eq(ours.width, theirs.width, base)
                assert_eq(ours.height, theirs.height, base)
                let n = ours.width * ours.height
                for i in 0..n {
                    for c in 0..theirs.channels {
                        let a = ours.pixels[i * ours.channels + min(c, ours.channels - 1)]
                        assert_eq(
                            a,
                            theirs.pixels[i * theirs.channels + c],
                            f"{base} pixel {i} channel {c}"
                        )
                    }
                }
                if fmt == "pgm" {
                    assert_eq(
                        read_bytes(f"{dir}/{base}.pgm"),
                        read_bytes(f"{_G}/saved/{base}.pgm"),
                        base
                    )
                }
                count += 1
            }
        }
    }
    assert_eq(count, 84)
}
