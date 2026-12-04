#: std.render model loaders: OBJ, STL, glTF/GLB and Collada fixtures, read back as ModelData.
from std.io import Path, read_bytes, read_file
from std.os import cwd, exe_path
from std.render.dae import load_dae, parse_dae
from std.render.data import ModelData
from std.render.gltf import load_gltf, parse_glb, parse_gltf
from std.render.load import load_model
from std.render.obj import load_obj, parse_obj
from std.render.stl import load_stl, parse_stl
from std.test import assert_eq, assert_near, assert_throws, assert_true

fn _fixture(name: str) -> str {
    let rel = "tests/stdlib/fixtures/render"
    for root in [Path(cwd()), Path(exe_path()).parent()] {
        let dir = root.join(rel)
        if dir.is_dir() { return dir.join(name).to_str() }
    }
    return Path(rel).join(name).to_str()
}

fn _near_all(actual: list[float], expected: list[float], message: str = "") -> void {
    assert_eq(actual.len(), expected.len(), message)
    for i in 0..actual.len() { assert_near(actual[i], expected[i], 1e-5, message) }
}

fn _bounds(model: ModelData) -> tuple[list[float], list[float]] {
    return model.parts[0].mesh.bounds()
}

fn test_obj_cube_parts_and_counts() {
    let model = load_obj(_fixture("cube.obj"))
    assert_eq(model.y_up, false)
    assert_eq(model.parts.len(), 2)
    let red = model.parts[0]
    let blue = model.parts[1]
    assert_eq(red.mesh.triangle_count(), 4)
    assert_eq(red.mesh.vertex_count(), 8)
    assert_eq(blue.mesh.triangle_count(), 8)
    assert_eq(blue.mesh.vertex_count(), 16)
    assert_eq(model.triangle_count(), 12)
    assert_eq(red.mesh.normals.len(), red.mesh.positions.len())
    assert_eq(red.mesh.uvs.len(), red.mesh.vertex_count() * 2)
    let (lo, hi) = _bounds(model)
    _near_all(lo, [-1.0, -1.0, -1.0])
    _near_all(hi, [1.0, 1.0, 1.0])
}

fn test_obj_negative_indices_and_normals() {
    let blue = load_obj(_fixture("cube.obj")).parts[1].mesh
    let last = blue.vertex_count() - 1
    _near_all(blue.positions[last * 3:last * 3 + 3], [-1.0, 1.0, -1.0])
    _near_all(blue.normals[last * 3:last * 3 + 3], [-1.0, 0.0, 0.0])
}

fn test_obj_mtl_materials() {
    let model = load_obj(_fixture("cube.obj"))
    let red = model.parts[0].material
    let blue = model.parts[1].material
    assert_eq(red.name, "red")
    _near_all(red.base_color, [1.0, 0.0, 0.0, 1.0])
    assert_near(red.roughness, 0.1414213562, 1e-6)
    assert_near(red.metallic, 0.5, 1e-9)
    assert_eq(blue.name, "blue")
    _near_all(blue.base_color, [0.0, 0.0, 1.0, 0.5])
    assert_near(blue.roughness, 0.75, 1e-9)
    _near_all(blue.emissive, [0.25, 0.5, 0.0])
}

fn test_parse_obj_text_without_normals() {
    let text = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nusemtl plain\nf 1 2 3 4\n"
    let model = parse_obj(text)
    assert_eq(model.parts.len(), 1)
    let mesh = model.parts[0].mesh
    assert_eq(mesh.triangle_count(), 2)
    assert_eq(mesh.vertex_count(), 4)
    assert_eq(mesh.uvs.len(), 0)
    _near_all(mesh.normals[0:3], [0.0, 0.0, 1.0])
    assert_eq(model.parts[0].material.name, "plain")
}

fn test_parse_obj_vertex_normal_form() {
    let text = "v 0 0 0\nv 0 1 0\nv 0 0 1\nvn 1 0 0\nf 1//1 2//1 3//1\nf 1//1 3//1 2//1\n"
    let mesh = parse_obj(text).parts[0].mesh
    assert_eq(mesh.vertex_count(), 3)
    assert_eq(mesh.triangle_count(), 2)
    _near_all(mesh.normals, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
}

fn test_parse_obj_relative_indices_per_block() {
    let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\nv 5 5 5\nv 6 5 5\nv 5 6 5\nf -3 -2 -1\n"
    let mesh = parse_obj(text).parts[0].mesh
    assert_eq(mesh.vertex_count(), 6)
    assert_eq(mesh.triangle_count(), 2)
    let (lo, hi) = mesh.bounds()
    _near_all(lo, [0.0, 0.0, 0.0])
    _near_all(hi, [6.0, 6.0, 5.0])
}

fn test_stl_ascii_tetrahedron() {
    let model = load_stl(_fixture("tetra.stl"))
    assert_eq(model.y_up, false)
    let mesh = model.parts[0].mesh
    assert_eq(mesh.triangle_count(), 4)
    assert_eq(mesh.vertex_count(), 12)
    _near_all(mesh.normals[0:3], [0.0, 0.0, -1.0])
    let s = 1.0 / 3.0 ** 0.5
    _near_all(mesh.normals[27:36], [s, s, s, s, s, s, s, s, s])
    let (lo, hi) = _bounds(model)
    _near_all(lo, [0.0, 0.0, 0.0])
    _near_all(hi, [1.0, 1.0, 1.0])
}

fn _binary_stl() -> bytes {
    let header = __prim__.str_encode("solid but binary").concat(__prim__.bytes_pack(0, "64xI", [2]))
    let first = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0]
    let second = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]
    return header.concat(__prim__.bytes_pack(0, "12fH12fH", [first, 0, second, 0]))
}

fn test_stl_binary_from_bytes() {
    let data = _binary_stl()
    assert_eq(data.len(), 184)
    let model = parse_stl(data)
    let mesh = model.parts[0].mesh
    assert_eq(mesh.triangle_count(), 2)
    assert_eq(mesh.vertex_count(), 6)
    _near_all(mesh.positions[9:18], [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0])
    _near_all(mesh.normals[0:3], [0.0, 0.0, 1.0])
    _near_all(mesh.normals[9:12], [1.0, 0.0, 0.0])
    let (lo, hi) = _bounds(model)
    _near_all(lo, [0.0, 0.0, 0.0])
    _near_all(hi, [2.0, 2.0, 3.0])
}

fn test_glb_nodes_share_one_mesh() {
    let model = load_gltf(_fixture("two_nodes.glb"))
    assert_eq(model.y_up, true)
    assert_eq(model.parts.len(), 2)
    let moved = model.parts[0]
    let turned = model.parts[1]
    assert_true(moved.mesh == turned.mesh, "both nodes reuse the same MeshData")
    assert_eq(moved.mesh.vertex_count(), 4)
    assert_eq(moved.mesh.indices, [0, 1, 2, 0, 2, 3])
    _near_all(moved.mesh.uvs, [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    _near_all(moved.mesh.normals[0:3], [0.0, 0.0, 1.0])
    let (lo, hi) = moved.mesh.bounds()
    _near_all(lo, [0.0, 0.0, 0.0])
    _near_all(hi, [1.0, 1.0, 0.0])
}

fn test_glb_node_matrices_are_row_major() {
    let model = load_gltf(_fixture("two_nodes.glb"))
    let identity_rotation = [
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        2.0,
        0.0,
        0.0,
        1.0,
        3.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    _near_all(model.parts[0].matrix, identity_rotation)
    let turned = [0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0, 0.0, 1.0]
    _near_all(model.parts[1].matrix, turned)
}

fn test_glb_material_and_texture() {
    let model = parse_glb(read_bytes(_fixture("two_nodes.glb")))
    let material = model.parts[0].material
    assert_eq(material.name, "paint")
    _near_all(material.base_color, [1.0, 0.5, 0.25, 1.0])
    assert_near(material.metallic, 0.0, 1e-9)
    assert_near(material.roughness, 0.5, 1e-9)
    _near_all(material.emissive, [0.0, 0.0, 1.0])
    let texture = material.base_color_texture ?? __prim__.bytes_new([])
    assert_eq(texture.len(), 18)
    assert_true(texture.starts_with(__prim__.bytes_new([137, 80, 78, 71])), "PNG signature")
}

fn test_gltf_embedded_base64_strided_uint8() {
    let model = load_gltf(_fixture("embedded.gltf"))
    assert_eq(model.y_up, true)
    assert_eq(model.parts.len(), 1)
    let part = model.parts[0]
    _near_all(part.mesh.positions, [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0])
    _near_all(part.mesh.normals, [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    assert_eq(part.mesh.indices, [0, 2, 1])
    _near_all(
        part.matrix,
        [1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 1.0, 6.0, 0.0, 0.0, 0.0, 1.0]
    )
    assert_eq(part.material.name, "")
    let again = parse_gltf(read_file(_fixture("embedded.gltf")))
    assert_eq(again.triangle_count(), 1)
}

fn test_dae_units_axes_and_polylist() {
    let model = load_dae(_fixture("scene.dae"))
    assert_eq(model.y_up, false)
    assert_eq(model.parts.len(), 2)
    let quad = model.parts[0]
    assert_eq(quad.mesh.vertex_count(), 4)
    assert_eq(quad.mesh.triangle_count(), 2)
    let (lo, hi) = quad.mesh.bounds()
    _near_all(lo, [0.0, 0.0, 0.0])
    _near_all(hi, [1.0, 1.0, 0.0])
    _near_all(quad.mesh.normals[9:12], [0.0, 0.0, 1.0])
    _near_all(
        quad.matrix,
        [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    )
}

fn test_dae_nested_nodes_and_materials() {
    let model = load_dae(_fixture("scene.dae"))
    let quad = model.parts[0]
    let tri = model.parts[1]
    assert_eq(quad.material.name, "green")
    _near_all(quad.material.base_color, [0.0, 1.0, 0.0, 1.0])
    assert_eq(tri.material.name, "red")
    _near_all(tri.material.base_color, [1.0, 0.0, 0.0, 1.0])
    _near_all(tri.material.emissive, [0.5, 0.0, 0.0])
    assert_eq(tri.mesh.triangle_count(), 1)
    _near_all(tri.mesh.positions, [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0])
    _near_all(
        tri.matrix,
        [0.0, -1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    )
}

fn test_dae_y_up_and_x_up() {
    let text = read_file(_fixture("scene.dae"))
    let y_up = parse_dae(text.replace("Z_UP", "Y_UP"))
    assert_eq(y_up.y_up, true)
    let x_up = parse_dae(text.replace("Z_UP", "X_UP"))
    assert_eq(x_up.y_up, false)
    let m = x_up.parts[0].matrix
    _near_all(
        [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]],
        [0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0]
    )
    _near_all([m[3], m[7], m[11]], [0.0, 0.0, 2.0])
}

fn test_load_model_dispatches_by_extension() {
    assert_eq(load_model(_fixture("cube.obj")).triangle_count(), 12)
    assert_eq(load_model(_fixture("tetra.stl")).triangle_count(), 4)
    assert_eq(load_model(_fixture("two_nodes.glb")).parts.len(), 2)
    assert_eq(load_model(_fixture("embedded.gltf")).triangle_count(), 1)
    assert_eq(load_model(_fixture("scene.dae")).parts.len(), 2)
    assert_throws(ValueError, || load_model("model.xyz"))
    assert_throws(ValueError, || load_model("model"))
}

fn test_load_model_extension_ignores_case() {
    let dir = Path(__prim__.os_env("TMPDIR") ?? "/tmp").join(
        f"jaithon-render-{__prim__.time_wall()}"
    )
    dir.mkdir(true, true)
    let copy = dir.join("TETRA.STL")
    Path(_fixture("tetra.stl")).copy(copy)
    assert_eq(load_model(copy.to_str()).triangle_count(), 4)
    dir.remove(true)
}

fn test_dae_diffuse_texture_loads_its_image_and_flips_v() {
    let text = """<?xml version="1.0"?>
<COLLADA><asset><up_axis>Z_UP</up_axis></asset>
<library_images><image id="img"><init_from>cube.mtl</init_from></image></library_images>
<library_effects><effect id="fx"><profile_COMMON>
<newparam sid="surf"><surface type="2D"><init_from>img</init_from></surface></newparam>
<newparam sid="samp"><sampler2D><source>surf</source></sampler2D></newparam>
<technique sid="common"><phong><diffuse><texture texture="samp" texcoord="UV"/></diffuse>
<shininess><float>50</float></shininess></phong></technique></profile_COMMON></effect></library_effects>
<library_materials><material id="mat"><instance_effect url="#fx"/></material></library_materials>
<library_geometries><geometry id="g"><mesh>
<source id="p"><float_array count="9">0 0 0 1 0 0 0 1 0</float_array><technique_common><accessor count="3" stride="3"/></technique_common></source>
<source id="t"><float_array count="6">0 0 1 0 0 1</float_array><technique_common><accessor count="3" stride="2"/></technique_common></source>
<vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
<triangles material="m" count="1"><input semantic="VERTEX" source="#v" offset="0"/><input semantic="TEXCOORD" source="#t" offset="0"/><p>0 1 2</p></triangles>
</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="s"><node><instance_geometry url="#g"><bind_material><technique_common>
<instance_material symbol="m" target="#mat"/></technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#s"/></scene></COLLADA>"""
    let dir = Path(_fixture("cube.mtl")).parent().to_str()
    let part = parse_dae(text, dir).parts[0]
    assert_eq(part.material.base_color_texture, read_bytes(_fixture("cube.mtl")))
    assert_eq(part.material.base_color, [1.0, 1.0, 1.0, 1.0])
    assert_true(part.material.roughness < 0.25)
    _near_all(part.mesh.uvs, [0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    assert_true(parse_dae(text).parts[0].material.base_color_texture is null)
}
