#: Metal rendering for simulators and visualizers (Z up, X forward): PBR scenes, image-based light,
#: photoreal raster and path-traced modes, window and offscreen targets, camera, depth, segmentation and
#: lidar sensors. Facade over `std/render/`.
from std.render.camera import Camera, Intrinsics, OrbitCamera, look_at, pose16, quat_from_columns
from std.render.camera import VIEW_FLOATS, view_record
from std.render.data import LINES, TRIANGLES, MaterialData, MeshData, ModelData, ModelPart
from std.render.data import compute_normals, identity16, mul16
from std.render.frame import Frame, FrameGraph, Pass, Renderer, Target, Viewer, record_scene
from std.render.frame import BASIC, PATHTRACE, RASTER, RenderSettings, TONEMAP_ACES, TONEMAP_AGX
from std.render.frame import TONEMAP_AGX_PUNCHY
from std.render.environment import GrassField, GrassPreset, Terrain, grass, rim, outdoor, pad, procedural_material, studio, texture_set
from std.render.environment import warehouse
from std.render.image import encode_depth, encode_ids, encode_rgba, save_png
from std.render.load import load_model
from std.render.usd import UsdCamera, UsdLight, UsdPrim, UsdStage, load_usd, parse_usda
from std.render.scene import INSTANCE_MAT44, INSTANCE_TRANSFORM, Material, Mesh, Node, PointLight
from std.render.scene import Scene, Sky, SpotLight, Texture, has_raytracing, is_available
from std.render.scene import EnvironmentMap, SKY_GRADIENT, SKY_MAP, SKY_PHYSICAL, SKY_STUDIO, SKY_WAREHOUSE
from std.render.scene import SURFACE_RIM, SURFACE_BLADE, SURFACE_ASPHALT, SURFACE_CARBON, SURFACE_CONCRETE, SURFACE_DIRT, SURFACE_GRASS
from std.render.scene import procedural_textures
from std.render.dataset import DatasetWriter, Label2D, Object3D, coco_rle, labels_2d
from std.render.sensors import BatchCamera, CameraSensor, Lidar, Randomization, SHADE_BASIC, SHADE_PBR
from std.render.shapes import arrow, axes, axis_matrix, box, capsule, cone, cylinder, grid, lines
from std.render.shapes import merged, plane, sphere, transformed, translation16
from std.render.video import VideoInfo, VideoWriter, contact_sheet, extract_frames, probe, read_frame

export { Camera, Intrinsics, OrbitCamera, look_at, pose16, quat_from_columns, VIEW_FLOATS }
export { view_record }
export { LINES, TRIANGLES, MaterialData, MeshData, ModelData, ModelPart, compute_normals }
export { identity16, mul16 }
export { UsdCamera, UsdLight, UsdPrim, UsdStage, load_usd, parse_usda }
export { Frame, FrameGraph, Pass, Renderer, Target, Viewer, record_scene }
export { BASIC, PATHTRACE, RASTER, RenderSettings, TONEMAP_ACES, TONEMAP_AGX, TONEMAP_AGX_PUNCHY }
export { EnvironmentMap, SKY_GRADIENT, SKY_MAP, SKY_PHYSICAL, SKY_STUDIO, SKY_WAREHOUSE }
export { SURFACE_RIM, SURFACE_BLADE, SURFACE_ASPHALT, SURFACE_CARBON, SURFACE_CONCRETE, SURFACE_DIRT, SURFACE_GRASS, procedural_textures }
export { VideoInfo, VideoWriter, contact_sheet, extract_frames, probe, read_frame }
export { encode_depth, encode_ids, encode_rgba, save_png }
export { load_model }
export { GrassField, GrassPreset, Terrain, grass, rim, outdoor, pad, procedural_material, studio, texture_set, warehouse }
export { INSTANCE_MAT44, INSTANCE_TRANSFORM, Material, Mesh, Node, PointLight, Scene, Sky }
export { SpotLight, Texture, has_raytracing, is_available }
export { DatasetWriter, Label2D, Object3D, coco_rle, labels_2d }
export { BatchCamera, CameraSensor, Lidar, Randomization, SHADE_BASIC, SHADE_PBR }
export { arrow, axes, axis_matrix, box, capsule, cone, cylinder, grid, lines, merged, plane }
export { sphere, transformed, translation16 }

#: Where compiled pipelines are cached (default `~/.cache/jaithon/render`, or `JAITHON_RENDER_CACHE`).
pub fn set_cache_dir(path: str) -> void { __prim__.render_cache_dir(path) }

#: Renderer counters: `[pipelines compiled, archive hits, archive misses, shader compile us, failed
#: command buffers, sensor outputs rendered in place, sensor outputs copied on the GPU, 0]`.
pub fn cache_stats() -> list[int] { return __prim__.render_cache_stats() }
