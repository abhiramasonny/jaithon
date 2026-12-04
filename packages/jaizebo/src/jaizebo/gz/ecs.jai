#: gz-sim's entity-component manager: entities in a tree, components stored by gz component name, and the
#: new, removed and changed bookkeeping that systems and the scene broadcaster read each step.

#: The null entity, as gz's `kNullEntity`.
pub let NULL_ENTITY = 0

#: What a system sees each step, as gz's `UpdateInfo`: times in seconds, and sim time and dt in integer nanoseconds.
pub class UpdateInfo {
    pub var sim_time: float
    pub var real_time: float
    pub var dt: float
    pub var iterations: int
    pub var paused: bool
    pub var sim_ns: int
    pub var dt_ns: int

    pub fn init(self) {
        self.sim_ns = 0
        self.dt_ns = 0
        self.sim_time = 0.0
        self.real_time = 0.0
        self.dt = 0.0
        self.iterations = 0
        self.paused = true
    }
}

#: The entity-component manager. Components are values under a gz component name (`Name`, `Pose`, `Link`, ...);
#: marker components such as `Model` hold `true`. Removal is requested and applied at the end of a step.
pub class Ecm {
    pub var parent: dict[int, int]
    pub var children: dict[int, list[int]]
    pub var created: list[int]
    pub var removed: list[int]
    pub var changed: dict[str, list[int]]
    var _next: int
    var _stores: dict[str, dict[int, any]]
    var _pending_remove: list[int]

    pub fn init(self) {
        self.parent = {}
        self.children = {}
        self.created = []
        self.removed = []
        self.changed = {}
        self._next = 1
        self._stores = {}
        self._pending_remove = []
    }

    #: A new entity under `parent` (`NULL_ENTITY` for a root).
    pub fn create(self, parent: int = 0) -> int {
        let e = self._next
        self._next += 1
        self.parent[e] = parent
        self.children[e] = []
        if parent != NULL_ENTITY and self.children.has(parent) { self.children[parent].push(e) }
        self.created.push(e)
        return e
    }

    #: True while `e` exists (a removal request still counts as existing until the step ends).
    pub fn exists(self, e: int) -> bool { return self.parent.has(e) }

    #: Move `e` under `parent`.
    pub fn set_parent(self, e: int, parent: int) -> void {
        let old = self.parent.get(e) ?? NULL_ENTITY
        if old != NULL_ENTITY and self.children.has(old) {
            self.children[old] = self.children[old].filter(|c| c != e)
        }
        self.parent[e] = parent
        if parent != NULL_ENTITY and self.children.has(parent) { self.children[parent].push(e) }
    }

    #: Request removal of `e` and its descendants; applied by `process_removals`.
    pub fn request_remove(self, e: int, recursive: bool = true) -> void {
        if not self.exists(e) or self._pending_remove.contains(e) { return }
        self._pending_remove.push(e)
        if recursive {
            for c in self.children.get(e) ?? [] { self.request_remove(c, true) }
        }
    }

    #: Entities whose removal was requested this step.
    pub fn removal_requested(self) -> list[int] { return self._pending_remove[:] }

    #: True if the removal of `e` was requested this step.
    pub fn is_removing(self, e: int) -> bool { return self._pending_remove.contains(e) }

    #: Drop the entities whose removal was requested; they show in `removed` until the next `clear_step`.
    pub fn process_removals(self) -> void {
        for e in self._pending_remove {
            for (_name, store) in self._stores.items() {
                if store.has(e) { store.remove(e) }
            }
            let p = self.parent.get(e) ?? NULL_ENTITY
            if p != NULL_ENTITY and self.children.has(p) {
                self.children[p] = self.children[p].filter(|c| c != e)
            }
            self.parent.remove(e)
            self.children.remove(e)
            self.removed.push(e)
        }
        self._pending_remove = []
    }

    #: Forget this step's created, removed and changed sets.
    pub fn clear_step(self) -> void {
        self.created = []
        self.removed = []
        self.changed = {}
    }

    #: Set component `name` of `e`; `changed` marks it as a one-time change (gz `OneTimeChange`).
    pub fn set(self, e: int, name: str, value: any, changed: bool = false) -> void {
        var store = self._stores.get(name)
        if store is null {
            let made: dict[int, any] = {}
            self._stores[name] = made
            store = made
        }
        let s = store ?? (throw RuntimeError("unreachable"))
        s[e] = value
        if changed { self.mark_changed(e, name) }
    }

    #: Mark component `name` of `e` as changed this step.
    pub fn mark_changed(self, e: int, name: str) -> void {
        var list = self.changed.get(name)
        if list is null {
            let made: list[int] = []
            self.changed[name] = made
            list = made
        }
        let l = list ?? []
        if not l.contains(e) { l.push(e) }
    }

    #: Component `name` of `e`, or null.
    pub fn get(self, e: int, name: str) -> any? {
        let store = self._stores.get(name)
        if store is null { return null }
        return (store ?? {}).get(e)
    }

    #: True if `e` has component `name`.
    pub fn has(self, e: int, name: str) -> bool {
        let store = self._stores.get(name)
        if store is null { return false }
        return (store ?? {}).has(e)
    }

    #: Remove component `name` from `e`.
    pub fn unset(self, e: int, name: str) -> void {
        let store = self._stores.get(name)
        if store is null { return }
        let s = store ?? {}
        if s.has(e) { s.remove(e) }
    }

    #: Entities that have every component in `names`, in creation order.
    pub fn each(self, names: list[str]) -> list[int] {
        if names.len() == 0 { return self.parent.keys().sorted() }
        let first = self._stores.get(names[0])
        if first is null { return [] }
        let out: list[int] = []
        for e in (first ?? {}).keys() {
            var ok = true
            for k in 1..names.len() {
                if not self.has(e, names[k]) {
                    ok = false
                    break
                }
            }
            if ok { out.push(e) }
        }
        return out.sorted()
    }

    #: Entities with component `name` equal to `value` (and every marker in `with`).
    pub fn find(self, name: str, value: any, with: list[str] = []) -> list[int] {
        return self.each([name] + with).filter(|e| self.get(e, name) == value)
    }

    #: The first child of `parent` with `Name` equal to `name` (and every marker in `with`), or `NULL_ENTITY`.
    pub fn child_by_name(self, parent: int, name: str, with: list[str] = []) -> int {
        for c in self.children.get(parent) ?? [] {
            if self.get(c, "Name") == name {
                var ok = true
                for m in with {
                    if not self.has(c, m) { ok = false }
                }
                if ok { return c }
            }
        }
        return NULL_ENTITY
    }

    #: Children of `e` carrying component `marker`.
    pub fn children_with(self, e: int, marker: str) -> list[int] {
        return (self.children.get(e) ?? []).filter(|c| self.has(c, marker))
    }

    #: All descendants of `e` carrying component `marker`, depth first.
    pub fn descendants_with(self, e: int, marker: str) -> list[int] {
        let out: list[int] = []
        for c in self.children.get(e) ?? [] {
            if self.has(c, marker) { out.push(c) }
            for d in self.descendants_with(c, marker) { out.push(d) }
        }
        return out
    }

    #: The nearest ancestor of `e` (not `e` itself) carrying `marker`, or `NULL_ENTITY`.
    pub fn ancestor_with(self, e: int, marker: str) -> int {
        var p = self.parent.get(e) ?? NULL_ENTITY
        while p != NULL_ENTITY {
            if self.has(p, marker) { return p }
            p = self.parent.get(p) ?? NULL_ENTITY
        }
        return NULL_ENTITY
    }

    #: gz's scoped name: `Name`s from the top model down to `e` joined by `delim`, without the world.
    pub fn scoped_name(self, e: int, delim: str = "::") -> str {
        let parts: list[str] = []
        var cur = e
        while cur != NULL_ENTITY and not self.has(cur, "World") {
            let n = self.get(cur, "Name")
            if n is not null { parts.insert(0, str(n)) }
            cur = self.parent.get(cur) ?? NULL_ENTITY
        }
        return delim.join(parts)
    }

    #: The entity named by a scoped name (`model::link`), searched from the world or `start`.
    pub fn by_scoped_name(self, scoped: str, start: int = 0) -> int {
        var cur = if start == NULL_ENTITY { self.world() } else { start }
        for part in scoped.split("::") {
            cur = self.child_by_name(cur, part)
            if cur == NULL_ENTITY { return NULL_ENTITY }
        }
        return cur
    }

    #: The world entity, or `NULL_ENTITY`.
    pub fn world(self) -> int {
        let w = self.each(["World"])
        return if w.len() > 0 { w[0] } else { NULL_ENTITY }
    }

    #: Number of live entities.
    pub fn count(self) -> int { return self.parent.len() }

    #: Names of the components `e` carries.
    pub fn components_of(self, e: int) -> list[str] {
        let out: list[str] = []
        for (name, store) in self._stores.items() {
            if store.has(e) { out.push(name) }
        }
        return out.sorted()
    }
}
