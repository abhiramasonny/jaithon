#: The systems catalog: every implemented gz-sim system registered under its library key and class name.
from .system import System, SystemRegistry
from .sys_physics import Physics
from .sys_drive import DiffDrive

#: gz's `server.config` defaults, loaded when a world names no world-level plugin.
pub let DEFAULT_SYSTEMS = ["physics", "user-commands", "scene-broadcaster"]

#: A registry holding every implemented system.
pub fn default_registry() -> SystemRegistry {
    let r = SystemRegistry()
    r.add("physics", "Physics", || Physics())
    r.add("diff-drive", "DiffDrive", || DiffDrive())
    return r
}
