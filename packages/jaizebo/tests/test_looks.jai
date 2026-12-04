#: Appearance: MJCF materials and textures reach the model, color conversion, builtin and procedural textures,
#: `Builder.merge`, and file meshes rendered part by part with their own materials (render parts skip without Metal).
from std.render import is_available
from jaizebo.looks import builtin_png, linear_rgba, spec_roughness, srgb_to_linear, surface_png, terrain
from jaizebo.phys.appearance import MaterialSpec, TextureSpec
from jaizebo.phys.mjcf import load_mjcf_string
from jaizebo.phys.multibody import Builder, GEOM_BOX, GEOM_PLANE, JNT_FREE
from jaizebo.phys.world import World
from jaizebo.scene_sync import SceneSync, render_geoms
from std.test import assert_eq, assert_near, assert_true

let _SCENE = """
<mujoco>
  <asset>
    <texture type="2d" name="grid" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="64" height="64"/>
    <material name="floor" texture="grid" texrepeat="5 5" texuniform="true" reflectance="0.2"/>
    <material name="shiny" rgba="0.9 0.1 0.1 1" specular="0.9" shininess="0.9"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05" material="floor"/>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <geom name="red" type="box" size="0.1 0.1 0.1" material="shiny"/>
      <geom name="hidden" type="box" size="0.1 0.1 0.1" group="3"/>
    </body>
  </worldbody>
</mujoco>
"""

fn test_mjcf_materials_and_textures_reach_the_model() {
    let m = World(load_mjcf_string(_SCENE).build()).model
    let floor = m.materials["floor"]
    assert_eq(floor.texture, "grid")
    assert_eq(floor.texrepeat, [5.0, 5.0])
    assert_true(floor.texuniform)
    assert_near(floor.reflectance, 0.2, 1e-12)
    let t = m.textures["grid"]
    assert_eq(t.builtin, "checker")
    assert_eq(t.mark, "edge")
    assert_eq(m.geom_materials[m.geom_id("red")], "shiny")
    assert_near(m.geom_rgba[4 * m.geom_id("red")], 0.9, 1e-12)
}

fn test_group_three_is_hidden_when_the_body_has_other_geoms() {
    let m = World(load_mjcf_string(_SCENE).build()).model
    let drawn = render_geoms(m)
    assert_true(drawn.contains(m.geom_id("red")))
    assert_true(not drawn.contains(m.geom_id("hidden")))
}

fn test_color_conversion_and_roughness() {
    assert_near(srgb_to_linear(1.0), 1.0, 1e-12)
    assert_near(srgb_to_linear(0.5), 0.214, 1e-3)
    assert_eq(linear_rgba([0.0, 0.0, 0.0, 0.3])[3], 0.3)
    let glossy = MaterialSpec("a")
    glossy.shininess = 0.9
    glossy.specular = 0.9
    let matte = MaterialSpec("b")
    matte.shininess = 0.1
    matte.specular = 0.1
    assert_true(spec_roughness(glossy) < spec_roughness(matte))
    matte.roughness = 0.3
    assert_near(spec_roughness(matte), 0.3, 1e-12)
}

fn test_textures_encode_as_png() {
    let t = TextureSpec("c")
    t.builtin = "checker"
    t.mark = "edge"
    t.width = 64
    let png = builtin_png(t)
    assert_eq([png[1], png[2], png[3]], [80, 78, 71])
    let ground = surface_png("asphalt", 64)
    assert_eq([ground[1], ground[2], ground[3]], [80, 78, 71])
}

fn test_terrain_is_flat_near_the_origin_and_rises_outside() {
    let mesh = terrain(800.0, 41, 4.0, 90.0, 300.0, 30.0)
    assert_eq(mesh.vertex_count(), 41 * 41)
    let center = 20 * 41 + 20
    assert_eq(mesh.positions[3 * center + 2], 0.0)
    var top = 0.0
    for i in 0..mesh.vertex_count() { top = max(top, mesh.positions[3 * i + 2]) }
    assert_true(top > 5.0)
}

fn test_merge_offsets_indices_and_prefixes_names() {
    let a = Builder("a")
    a.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    let b = Builder("b")
    b.add_geom("ground", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    let body = b.add_body("cube", 0, [1.0, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("free", body, JNT_FREE)
    b.add_geom("cube_geom", body, GEOM_BOX, [0.1, 0.1, 0.1]).material = "red"
    b.materials["red"] = MaterialSpec("red", [1.0, 0.0, 0.0, 1.0])
    a.merge(b, "r1/", [0.0, 2.0, 0.0], [0.7071067811865476, 0.0, 0.0, 0.7071067811865476])
    let w = World(a.build())
    let m = w.model
    assert_eq(m.ngeom, 2)
    assert_eq(m.body_names[1], "r1/cube")
    assert_eq(m.geom_materials[1], "r1/red")
    assert_true(m.materials.has("r1/red"))
    w.sync()
    assert_near(w.xpos[3], 0.0, 1e-9)
    assert_near(w.xpos[4], 3.0, 1e-9)
    assert_near(w.xpos[5], 0.5, 1e-9)
}

fn test_scene_sync_draws_textured_materials() {
    if not is_available() { return }
    let w = World(load_mjcf_string(_SCENE).build())
    let sync = SceneSync(w)
    assert_eq(sync.nodes.len(), 2)
    assert_true(sync.part_nodes[0].material.texture is not null)
    assert_near(sync.part_nodes[1].material.base_color[0], srgb_to_linear(0.9), 1e-9)
    let skip = SceneSync(w, planes: false)
    assert_eq(skip.nodes.len(), 1)
    sync.free()
    skip.free()
}
