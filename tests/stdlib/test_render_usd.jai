# Tests for std.render.usd: text layer parsing, transforms, meshes, materials, cameras, lights and refusals.
from std.io import Path, write_bytes, write_file
from std.os import temp_dir
from std.render.usd import load_usd, parse_usda
from std.linalg import vec3
from std.test import assert_eq, assert_near, assert_true
from std.time import monotonic_ns

let _LAYER = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 0.5
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "Robot" (
        kind = "component"
    )
    {
        double3 xformOp:translate = (2, 0, 0)
        float3 xformOp:rotateXYZ = (0, 0, 90)
        float3 xformOp:scale = (1, 1, 1)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]

        def Mesh "Panel" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {
            int[] faceVertexCounts = [5]
            int[] faceVertexIndices = [0, 1, 2, 3, 4]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0.5, 1.5, 0), (0, 1, 0)]
            texCoord2f[] primvars:st = [(0, 0), (1, 1)] (
                interpolation = "faceVarying"
            )
            int[] primvars:st:indices = [0, 1, 1, 1, 0]
            rel material:binding = </World/Looks/Paint>
        }

        def Cube "Box"
        {
            double size = 1
            double3 xformOp:translate = (0, 0, 3)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }

    def Scope "Looks"
    {
        def Material "Paint"
        {
            token outputs:surface.connect = </World/Looks/Paint/Surface.outputs:surface>

            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </World/Looks/Paint/Image.outputs:rgb>
                float inputs:metallic = 0.25
                float inputs:roughness = 0.75
                float inputs:opacityThreshold = 0.5
                token outputs:surface
            }

            def Shader "Image"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @textures/paint.png@
                float3 outputs:rgb
            }
        }
    }

    def Camera "Eye"
    {
        float focalLength = 18
        float horizontalAperture = 36
        float verticalAperture = 24
        float2 clippingRange = (0.1, 500)
        double3 xformOp:translate = (0, -10, 1)
        float3 xformOp:rotateXYZ = (90, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }

    def DistantLight "Sun"
    {
        float inputs:intensity = 3
        float inputs:exposure = 1
        color3f inputs:color = (1, 0.5, 0.25)
    }

    def SphereLight "Bulb" (
        active = false
    )
    {
        float inputs:radius = 0.1
    }

    def SphereLight "Lamp"
    {
        float inputs:radius = 0.2
        double3 xformOp:translate = (0, 0, 4)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"""

fn _part_point(stage: any, k: int, x: float, y: float, z: float) -> vec3 {
    let m = stage.model.parts[k].matrix
    return vec3(
        m[0] * x + m[1] * y + m[2] * z + m[3],
        m[4] * x + m[5] * y + m[6] * z + m[7],
        m[8] * x + m[9] * y + m[10] * z + m[11]
    )
}

fn test_usda_transforms_meshes_and_units() -> void {
    let st = parse_usda(_LAYER)
    assert_eq(st.model.parts.len(), 2)
    let panel = st.model.parts[0].mesh
    assert_eq(panel.indices.len(), 9, "a pentagon becomes three triangles")
    assert_eq(panel.positions.len(), 15, "faceVarying uvs split the corners")
    assert_near(panel.uvs[3], 0.0, 1e-6, "the indexed uv of corner 1 is (1, 1), v flipped to 0")
    let p = _part_point(st, 0, 1.0, 0.0, 0.0)
    assert_near(p.x, 1.0, 1e-5, "translate 2 units of 0.5 m, then +x turned to +y")
    assert_near(p.y, 0.5, 1e-5)
    let b = _part_point(st, 1, 0.0, 0.0, 0.0)
    assert_near(b.z, 1.5, 1e-5, "the cube sits 3 units up")
    assert_eq(st.model.parts[1].mesh.indices.len(), 36, "a cube is 12 triangles")
}

fn test_usda_preview_surface_textures_and_masks() -> void {
    let dir = f"{temp_dir()}/jai_usd_{monotonic_ns()}"
    let png = [137, 80, 78, 71, 13, 10, 26, 10]
    Path(f"{dir}/textures").mkdir(parents: true, exist_ok: true)
    write_file(f"{dir}/scene.usda", _LAYER)
    write_bytes(f"{dir}/textures/paint.png", bytes(png))
    let st = load_usd(f"{dir}/scene.usda")
    let m = st.model.parts[0].material
    assert_near(m.metallic, 0.25, 1e-6)
    assert_near(m.roughness, 0.75, 1e-6)
    assert_eq(m.alpha_mode, "mask")
    assert_true(m.base_color_texture is not null, "the diffuse texture loads relative to the layer")
    assert_eq(st.model.parts[1].material.base_color[0], 0.8, "unbound geometry is display gray")
}

fn test_usda_cameras_and_lights() -> void {
    let st = parse_usda(_LAYER)
    assert_eq(st.cameras.len(), 1)
    let cam = st.cameras[0]
    let k = cam.intrinsics(720, 480)
    assert_near(k.fx, 360.0, 1e-3, "focal 18 over aperture 36 at 720 px")
    let pose = cam.pose()
    let fwd = pose.q.rotate(vec3(1.0, 0.0, 0.0))
    assert_near(fwd.y, 1.0, 1e-4, "a camera turned 90 degrees about x looks along +y")
    assert_near(pose.p.y, -5.0, 1e-5)
    assert_eq(st.lights.len(), 2, "inactive prims are skipped")
    let lamp = st.lights[1]
    assert_near(lamp.radius, 0.1, 1e-6, "light radii are in layer units")
    assert_near(lamp.position().z, 2.0, 1e-6)
    assert_near(cam.far, 250.0, 1e-3, "clipping ranges are in layer units")
    let sun = st.lights[0]
    assert_eq(sun.kind, "DistantLight")
    assert_near(sun.radiance[0], 6.0, 1e-5, "intensity 3 at exposure 1")
    assert_near(sun.direction().z, -1.0, 1e-5, "distant lights shine down their -z")
}

fn test_usda_refuses_composition() -> void {
    let text = "#usda 1.0\ndef Xform \"A\" (\n    prepend references = @other.usda@\n)\n{\n}\n"
    var said = ""
    try {
        let _s = parse_usda(text)
    } catch e {
        said = str(e)
    }
    assert_true(said.contains("references"), f"references are refused: {said}")
    let v = "#usda 1.0\ndef Xform \"A\"\n{\n    variantSet \"look\" = {\n        \"red\" {\n        }\n    }\n}\n"
    said = ""
    try {
        let _s = parse_usda(v)
    } catch e {
        said = str(e)
    }
    assert_true(said.contains("variant"), f"variants are refused: {said}")
}
