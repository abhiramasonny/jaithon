#: How geoms look, as the loaders read it: MJCF `<material>` and `<texture>` (builtin and file) and SDF visual
#: materials, kept apart from the physics so renderers can turn them into PBR materials.

#: A texture: MJCF `type` 2d, cube or skybox; `builtin` none, checker, gradient or flat (with `rgb1`, `rgb2`,
#: `mark`, `markrgb`), or an image `file`.
pub class TextureSpec {
    pub var name: str
    pub var kind: str
    pub var builtin: str
    pub var file: str
    pub var rgb1: list[float]
    pub var rgb2: list[float]
    pub var mark: str
    pub var markrgb: list[float]
    pub var width: int
    pub var height: int

    #: A texture called `name` of MJCF type `kind`.
    pub fn init(self, name: str, kind: str = "2d") {
        self.name = name
        self.kind = kind
        self.builtin = "none"
        self.file = ""
        self.rgb1 = [0.8, 0.8, 0.8]
        self.rgb2 = [0.5, 0.5, 0.5]
        self.mark = "none"
        self.markrgb = [0.0, 0.0, 0.0]
        self.width = 0
        self.height = 0
    }
}

#: A surface: display-space `rgba`, an optional `texture` (by name) or `texture_file`, MJCF's `texrepeat`,
#: `texuniform`, `specular`, `shininess`, `reflectance`, `emission`, explicit PBR `metallic`/`roughness` when
#: given (negative otherwise), and the name of a Gazebo material script, if any.
pub class MaterialSpec {
    pub var name: str
    pub var rgba: list[float]
    pub var texture: str
    pub var texture_file: str
    pub var texrepeat: list[float]
    pub var texuniform: bool
    pub var specular: float
    pub var shininess: float
    pub var reflectance: float
    pub var emission: float
    pub var metallic: float
    pub var roughness: float
    pub var script: str
    pub var cast_shadows: bool

    #: MuJoCo's material defaults.
    pub fn init(self, name: str, rgba: list[float] = [1.0, 1.0, 1.0, 1.0]) {
        self.name = name
        self.rgba = rgba
        self.texture = ""
        self.texture_file = ""
        self.texrepeat = [1.0, 1.0]
        self.texuniform = false
        self.specular = 0.5
        self.shininess = 0.5
        self.reflectance = 0.0
        self.emission = 0.0
        self.metallic = -1.0
        self.roughness = -1.0
        self.script = ""
        self.cast_shadows = true
    }
}
