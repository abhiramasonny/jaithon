#: The package index behind `$(find-pkg-share)`, `jros run` and `jros pkg`: jaiROS packages with a
#: ROS `package.xml`, the vendored interface packages, Jaithon packages and ROS install prefixes.
import std.os as os
from std.io import read_file
from std.io.path import Path
from std.xml import parse as parse_xml, Element
from .model import LaunchError

#: How a package executable runs: `component` (a node class built by name), `container` (a
#: component container), `script` (a Jaithon program) or `program` (any executable file).
pub class Executable {
    pub let package: str
    pub let name: str
    pub let kind: str
    #: Module for `component`, path for `script` and `program`, container flavour for `container`.
    pub let target: str
    #: The registered component name for `component` executables.
    pub let plugin: str

    pub fn init(self, package: str, name: str, kind: str, target: str, plugin: str = "") {
        self.package = package
        self.name = name
        self.kind = kind
        self.target = target
        self.plugin = plugin
    }

    #: The path `ros2 pkg executables --full-path` prints.
    pub fn full_path(self, pkg: Package) -> str {
        if self.kind == "script" or self.kind == "program" { return self.target }
        return f"{pkg.prefix}/lib/{self.package}/{self.name}"
    }
}

#: One package: its name, share directory, install prefix, manifest and executables.
pub class Package {
    pub let name: str
    #: What `$(find-pkg-share)` returns.
    pub let share: str
    #: What `$(find-pkg-prefix)` and `ros2 pkg prefix` return.
    pub let prefix: str
    #: The `package.xml`, or "" when the package has none.
    pub let manifest: str
    pub var executables: dict[str, Executable]
    #: Modules that register this package's components (`<module name=...>` in the manifest).
    pub var modules: list[str]

    pub fn init(self, name: str, share: str, prefix: str, manifest: str) {
        self.name = name
        self.share = share
        self.prefix = prefix
        self.manifest = manifest
        self.executables = {}
        self.modules = []
    }
}

fn _module_dir() -> str { return Path(__prim__.function_source(_module_dir)[0]).parent().text }

#: The `packages/jairos` directory.
pub fn jairos_root() -> str { return Path(_module_dir()).join("..", "..", "..").normalize().text }

fn _children(dir: str) -> list[str] {
    let p = Path(dir)
    if not p.is_dir() { return [] }
    var out: list[str] = []
    for c in p.list() {
        if c.is_dir() { out.push(c.text) }
    }
    return sorted(out)
}

fn _text(e: Element?) -> str { return if e == null { "" } else { e.text_content().strip() } }

fn _read_manifest(path: str) -> Element? {
    try {
        return parse_xml(read_file(path))
    } catch e: Error {
        throw LaunchError([f"{path}: cannot read package manifest: {e.message}"])
    }
}

#: Every package jaiROS can see, by name.
pub class PackageIndex {
    pub var packages: dict[str, Package]

    #: Build the index. `extra` maps package names to directories and wins over everything;
    #: then come the directories in `JAIROS_PACKAGE_PATH` (package directories or directories of
    #: packages), jaiROS's own `share/` and `interfaces/`, the Jaithon packages beside jairos, and
    #: `share/<name>` of every prefix in `AMENT_PREFIX_PATH`.
    pub fn init(self, extra: dict[str, str] = {}) {
        self.packages = {}
        let root = jairos_root()
        for prefix in (os.env("AMENT_PREFIX_PATH") ?? "").split(":").reversed() {
            if prefix == "" { continue }
            for d in _children(f"{prefix}/share") {
                if Path(d).join("package.xml").exists() { self.add_dir(d, prefix) }
            }
        }
        for d in _children(Path(root).parent().text) {
            if Path(d).join("jaithon.package.json").exists() { self.add_dir(d, d) }
        }
        for d in _children(f"{root}/interfaces") { self.add_dir(d, root) }
        for d in _children(f"{root}/share") { self.add_dir(d, root) }
        for entry in (os.env("JAIROS_PACKAGE_PATH") ?? "").split(":").reversed() {
            if entry == "" { continue }
            if Path(entry).join("package.xml").exists() {
                self.add_dir(entry, entry)
            } else {
                for d in _children(entry) { self.add_dir(d, d) }
            }
        }
        for (name, dir) in extra.items() { self.add_dir(dir, dir, name) }
    }

    #: Add the package in directory `dir` (named by its manifest, else `name`, else the directory).
    pub fn add_dir(self, dir: str, prefix: str, name: str = "") -> void {
        let manifest_path = Path(dir).join("package.xml").text
        let has_manifest = Path(manifest_path).exists()
        var pkg_name = name
        var root: Element? = null
        if has_manifest {
            root = _read_manifest(manifest_path)
            if pkg_name == "" { pkg_name = _text(root.find("name")) }
        }
        if pkg_name == "" { pkg_name = Path(dir).name() }
        let pkg = Package(pkg_name, dir, prefix, if has_manifest { manifest_path } else { "" })
        if root != null { _exports(pkg, root, dir) }
        for sub in ["bin", f"lib/{pkg_name}"] {
            let d = Path(dir).join(sub)
            if not d.is_dir() { continue }
            for f in d.list() {
                if f.is_file() and f.is_executable() and not pkg.executables.has(f.name()) {
                    pkg.executables[f.name()] = Executable(pkg_name, f.name(), "program", f.text)
                }
            }
        }
        let lib = Path(prefix).join("lib", pkg_name)
        if prefix != dir and lib.is_dir() {
            for f in lib.list() {
                if f.is_file() and f.is_executable() and not pkg.executables.has(f.name()) {
                    pkg.executables[f.name()] = Executable(pkg_name, f.name(), "program", f.text)
                }
            }
        }
        self.packages[pkg_name] = pkg
    }

    #: The package `name`, or null.
    pub fn find(self, name: str) -> Package? { return self.packages.get(name) }

    #: The package `name`; raises `LaunchError` naming the known packages when there is none.
    pub fn get(self, name: str) -> Package {
        let p = self.packages.get(name)
        if p == null {
            throw LaunchError(
                [
                    f"package '{name}' not found; add its directory to JAIROS_PACKAGE_PATH (known: {', '.join(sorted(self.packages.keys()))})",
                ]
            )
        }
        return p
    }

    #: Executable `exe` of package `package`; raises `LaunchError` listing the package's
    #: executables when it is missing.
    pub fn executable(self, package: str, exe: str) -> Executable {
        let p = self.get(package)
        let e = p.executables.get(exe)
        if e == null {
            throw LaunchError(
                [
                    f"package '{package}' has no executable '{exe}' (it has: {', '.join(sorted(p.executables.keys()))})",
                ]
            )
        }
        return e
    }

    #: Every package name, sorted.
    pub fn names(self) -> list[str] { return sorted(self.packages.keys()) }
}

fn _exports(pkg: Package, root: Element, dir: str) -> void {
    let exports = root.find("export")
    if exports == null { return }
    let j = exports.find("jairos")
    if j == null { return }
    for m in j.find_all("module") { pkg.modules.push(m.get("name") ?? "") }
    for e in j.find_all("executable") {
        let name = e.get("name") ?? ""
        if name == "" { continue }
        if e.has("component") {
            pkg.executables[name] = Executable(
                pkg.name,
                name,
                "component",
                e.get("component") ?? "",
                e.get("plugin") ?? ""
            )
        } elif e.has("container") {
            pkg.executables[name] = Executable(
                pkg.name,
                name,
                "container",
                e.get("container") ?? "single"
            )
        } elif e.has("script") {
            let s = e.get("script") ?? ""
            let path = if s.starts_with("/") { s } else { Path(dir).join(s).normalize().text }
            pkg.executables[name] = Executable(pkg.name, name, "script", path)
        }
    }
}

var _index: PackageIndex? = null
var _index_extra: dict[str, str] = {}

#: The package index of this isolate, built on first use; `extra` (a package path map) rebuilds
#: it when it differs from the last one.
pub fn package_index(extra: dict[str, str] = {}) -> PackageIndex {
    let known = _index
    if known != null and extra == _index_extra { return known }
    let made = PackageIndex(extra)
    _index = made
    _index_extra = extra
    return made
}
