#: Systems and the plugin registry: an SDF `<plugin filename=... name=...>` resolves to a Jaithon `System` the way
#: gz-sim resolves a shared library, accepting gz, ignition and library-file spellings.
from std.xml import Element
from .ecs import Ecm, UpdateInfo

#: A gz-sim system. Override the phases it takes part in; `priority` orders systems within a phase (lower first),
#: as gz's `ISystemConfigurePriority`.
pub class System {
    pub var name: str
    pub var priority: int
    pub var entity: int

    pub fn init(self) {
        self.name = ""
        self.priority = 0
        self.entity = 0
    }

    #: Called once with the entity the plugin is attached to, its `<plugin>` element (null when added by code),
    #: the ECM and the server (`SimServer`), as gz's `Configure`.
    pub fn configure(self, entity: int, sdf: Element?, ecm: Ecm, server: any) -> void { }

    pub fn pre_update(self, info: UpdateInfo, ecm: Ecm) -> void { }

    pub fn update(self, info: UpdateInfo, ecm: Ecm) -> void { }

    pub fn post_update(self, info: UpdateInfo, ecm: Ecm) -> void { }

    pub fn reset(self, info: UpdateInfo, ecm: Ecm) -> void { }

    #: Which of `pre_update`, `update`, `post_update` this system implements; the server skips the others.
    pub fn phases(self) -> list[str] { return ["pre", "update", "post"] }
}

#: The canonical key of a plugin library name: `libgz-sim8-diff-drive-system.dylib`, `gz-sim-diff-drive-system`
#: and `ignition-gazebo-diff-drive-system` all become `diff-drive`.
pub fn plugin_key(filename: str) -> str {
    var s = filename.strip()
    let slash = s.rfind("/")
    if slash >= 0 { s = s.slice(slash + 1, s.len()) }
    for ext in [".so", ".dylib", ".dll"] {
        if s.ends_with(ext) { s = s.slice(0, s.len() - ext.len()) }
    }
    if s.starts_with("lib") { s = s.slice(3, s.len()) }
    for prefix in ["gz-sim", "ignition-gazebo"] {
        if s.starts_with(prefix) {
            s = s.slice(prefix.len(), s.len())
            while s.len() > 0 and "0123456789".contains(s[0]) { s = s.slice(1, s.len()) }
            if s.starts_with("-") { s = s.slice(1, s.len()) }
        }
    }
    if s.ends_with("-system") { s = s.slice(0, s.len() - 7) }
    if s.ends_with("_system") { s = s.slice(0, s.len() - 7) }
    return s.replace("_", "-").lower()
}

#: The class part of `gz::sim::systems::DiffDrive` or `ignition::gazebo::systems::DiffDrive`: `DiffDrive`.
pub fn plugin_class(name: str) -> str {
    let at = name.rfind("::")
    return if at < 0 { name.strip() } else { name.slice(at + 2, name.len()).strip() }
}

#: Maps plugin library keys and class names to system factories.
pub class SystemRegistry {
    var _by_key: dict[str, fn() -> System]
    var _class_key: dict[str, str]

    pub fn init(self) {
        self._by_key = {}
        self._class_key = {}
    }

    #: Register `make` under library key `key` (see `plugin_key`) and gz class name `cls`.
    pub fn add(self, key: str, cls: str, make: fn() -> System) -> void {
        self._by_key[key] = make
        if cls != "" { self._class_key[cls] = key }
    }

    #: The registry key for a `<plugin>`'s `filename` and `name`, or "" when neither is known.
    pub fn key_for(self, filename: str, name: str) -> str {
        let k = plugin_key(filename)
        if self._by_key.has(k) { return k }
        let c = plugin_class(name)
        return self._class_key.get(c) ?? ""
    }

    #: A new system for the `<plugin>`, or null when it is not implemented.
    pub fn make(self, filename: str, name: str) -> System? {
        let k = self.key_for(filename, name)
        if k == "" { return null }
        let s = self._by_key[k]()
        s.name = k
        return s
    }

    #: Every registered key, sorted.
    pub fn keys(self) -> list[str] { return self._by_key.keys().sorted() }
}
