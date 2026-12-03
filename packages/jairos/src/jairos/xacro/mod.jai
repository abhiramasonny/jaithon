#: jaiROS xacro: macros, properties, `${}` expressions, includes, conditionals and substitution args, producing URDF text.
#: `load_urdf` goes from a xacro file to a parsed `Robot` in one call.
from .expr import XacroError, evaluate
from .process import Xacro, render
from jairos.urdf import Robot, parse as parse_urdf

export { XacroError, evaluate }
export { Xacro, render }

#: Process the xacro file at `path` with `args` and `package_paths`, then parse the URDF it produces.
pub fn load_urdf(
    path: str,
    args: dict[str, str]? = null,
    package_paths: dict[str, str]? = null
) -> Robot {
    return parse_urdf(Xacro(package_paths, args).process_file(path))
}
