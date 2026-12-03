#: The table of generated types by full name, filled as each generated module is imported.

var _entries: dict[str, any] = {}

#: Record `entry` (a message class or a service or action descriptor) under `name`.
pub fn register(name: str, entry: any) -> void {
    _entries[name] = entry
}

#: The entry registered under `name`, or a `KeyError` naming it.
pub fn lookup(name: str) -> any {
    if not _entries.has(name) {
        throw KeyError(f"no jairos type named {name}; import its module from jairos.msg first")
    }
    return _entries[name]
}

#: Every registered full name, sorted.
pub fn names() -> list[str] {
    return sorted(_entries.keys())
}
