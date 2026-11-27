#: The extension a module's own file carries: `std.gui` is `std/gui.jai`.
pub const MODULE_EXT: str = ".jai"

#: The file that stands in for a directory-shaped module: `std/gui/mod.jai`.
pub const PACKAGE_FILE: str = "mod.jai"

#: The marker file for a workspace package whose import root is `src`.
pub const PROJECT_MANIFEST: str = "jaithon.package.json"

#: Split a dotted module name into its leading dots and a relative path.
#: `splitModuleName` in src/runtime/modules/module.c. `..` and path separators are
#: refused, so a name out of source text cannot escape a search directory.
pub fn split_module_name(dotted: str) -> tuple[int, str]? {
    if dotted == "" { return null }
    var dots = 0
    while dots < dotted.len() and dotted[dots] == "." { dots += 1 }
    if dots >= dotted.len() { return null }

    let parts = dotted[dots:].split(".")
    for part in parts {
        if part == "" { return null }
        for character in part {
            if not _is_name_char(character) { return null }
        }
    }
    return (dots, "/".join(parts))
}

#: Resolve `dotted` to a file the way `jaiResolveModulePath` does, minus its
#: reporting: `<dir>/std/gui.jai` wins over the package `<dir>/std/gui/mod.jai`.
pub fn resolve_module_path(dotted: str, from_dir: str = "", search: list[str] = []) -> str? {
    let split = split_module_name(dotted)
    if split is null { return null }
    let dots = split[0]
    let relative = split[1]

    if dots > 0 {
        let base = _relative_base(from_dir, dots)
        if base is null { return null }
        return _try_directory(base, relative)
    }

    if from_dir != "" {
        let here = _try_directory(from_dir, relative)
        if here is not null { return here }
    }
    for dir in search {
        let found = _try_directory(dir, relative)
        if found is not null { return found }
    }
    return null
}

#: The search path `jaiModulePathInit` would build. `exec_dir` must be supplied,
#: since Jaithon cannot reach the interpreter's path, or `./lib` is missed.
pub fn default_search_path(exec_dir: str? = null) -> list[str] {
    var dirs: list[str] = []

    let configured = __prim__.os_env("JAITHON_PATH")
    if configured != null {
        for entry in configured.split(":") { _add_dir(dirs, entry) }
    }
    if exec_dir != null and exec_dir != "" {
        for suffix in ["lib", "../lib", "../share/jaithon/lib", "../share/jaithon"] {
            _add_lib_dir(dirs, _join(exec_dir, suffix))
        }
        for suffix in ["packages", "../packages", "../share/jaithon/packages"] {
            _add_package_dirs(dirs, _join(exec_dir, suffix))
        }
    }
    for fixed in [
        "/usr/local/share/jaithon/lib",
        "/usr/local/share/jaithon",
        "/opt/homebrew/share/jaithon/lib",
        "/opt/homebrew/share/jaithon",
    ] {
        _add_lib_dir(dirs, fixed)
    }
    for fixed in ["/usr/local/share/jaithon/packages", "/opt/homebrew/share/jaithon/packages"] {
        _add_package_dirs(dirs, fixed)
    }
    return dirs
}

fn _try_directory(dir: str, relative: str) -> str? {
    let own = _join(dir, relative + MODULE_EXT)
    if _is_regular_file(own) { return _absolute(own) }
    let package = _join(dir, relative + "/" + PACKAGE_FILE)
    if _is_regular_file(package) { return _absolute(package) }
    return null
}

fn _relative_base(from_dir: str, dots: int) -> str? {
    var base = _absolute(if from_dir == "" { "." } else { from_dir })
    var level = 1
    while level < dots {
        let parent = _dirname(base)
        if parent == "" or parent == base { return null }
        base = _absolute(parent)
        level += 1
    }
    return base
}

fn _add_dir(dirs: list[str], dir: str) -> void {
    if dir == "" { return }
    let entry = _absolute(dir)
    if entry in dirs { return }
    dirs.push(entry)
}

fn _add_lib_dir(dirs: list[str], dir: str) -> void {
    if dir == "" or not _is_dir(dir) { return }
    _add_dir(dirs, dir)
}

fn _add_package_dirs(dirs: list[str], packages_dir: str) -> void {
    if not _is_dir(packages_dir) { return }
    for name in __prim__.io_listdir(packages_dir).sorted() {
        if name.starts_with(".") { continue }
        let package = _join(packages_dir, name)
        let manifest = _join(package, PROJECT_MANIFEST)
        let source = _join(package, "src")
        if _is_regular_file(manifest) { _add_lib_dir(dirs, source) }
    }
}

fn _is_name_char(character: str) -> bool {
    let point = ord(character)
    if point >= 0x80 { return true }
    if point >= 0x61 and point <= 0x7a { return true }  # a-z
    if point >= 0x41 and point <= 0x5a { return true }  # A-Z
    if point >= 0x30 and point <= 0x39 { return true }  # 0-9
    return point == 0x5f                                # _
}

fn _join(left: str, right: str) -> str {
    let head = if right.starts_with("/") { "" } else { left }
    var raw = head
    if head != "" and right != "" {
        raw = head + "/" + right
    } elif head == "" {
        raw = right
    }

    #: Collapsing the slashes with `out += character` made this quadratic in
    #: the path length, and it is called for every module path the loader
    #: considers: an attribution run put 73% of a probe in this one function.
    #: Splitting and rejoining is the same answer -- verified over every pair
    #: of sixteen path shapes, zero mismatches -- in one pass.
    var parts: list[str] = []
    for piece in raw.split("/") {
        if piece != "" { parts.push(piece) }
    }
    var out = "/".join(parts)
    if raw.starts_with("/") { out = "/" + out }
    while out.len() > 1 and out.ends_with("/") { out = out[:out.len() - 1] }
    return out
}

pub fn _dirname(path: str) -> str {
    var length = path.len()
    let original = length
    while length > 0 and path[length - 1] == "/" { length -= 1 }
    if length == 0 { return if original > 0 { "/" } else { "." } }
    while length > 0 and path[length - 1] != "/" { length -= 1 }
    if length == 0 { return "." }
    while length > 1 and path[length - 1] == "/" { length -= 1 }
    return path[:length]
}

#: As much of `jaiPathAbsolute` as there is a primitive for: `.` and `..` folded
#: lexically, no symlinks. Public so callers normalise `ModuleSig.path` alike.
pub fn absolute(path: str) -> str {
    return _absolute(path)
}

#: The path without its last component, `.` when there is none. `jaiPathDirname`.
pub fn dirname(path: str) -> str {
    return _dirname(path)
}

fn _absolute(path: str) -> str {
    let rooted = if path.starts_with("/") { path } else { _join(__prim__.os_cwd(), path) }
    var parts: list[str] = []
    for part in rooted.split("/") {
        if part == "" or part == "." { continue }
        if part == ".." {
            if parts.len() > 0 { let _dropped = parts.pop() }
            continue
        }
        parts.push(part)
    }
    return "/" + "/".join(parts)
}

pub fn _is_regular_file(path: str) -> bool {
    if path == "" { return false }
    let info = __prim__.io_stat(path, true)
    if info is null { return false }
    return info["kind"] != "dir"
}

pub fn _is_dir(path: str) -> bool {
    if path == "" { return false }
    let info = __prim__.io_stat(path, true)
    if info is null { return false }
    return info["kind"] == "dir"
}

pub fn read_source(path: str) -> str? {
    let raw = _read_bytes(path)
    if raw is null { return null }
    return _decode(raw)
}

pub fn _read_bytes(path: str) -> any {
    try {
        let handle = __prim__.io_open(path, "rb")
        let raw = __prim__.io_read(handle, -1)
        __prim__.io_close(handle)
        return raw
    } catch _failure: Error {
        return null
    }
}

pub fn _decode(raw: any) -> str? {
    try {
        return __prim__.str_decode(raw)
    } catch _failure: Error {
        return null
    }
}
