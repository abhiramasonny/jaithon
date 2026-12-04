#: Hierarchical blackboard: typed entries with sequence ids, subtree remapping, autoremap and `@root` keys.
from std.time import monotonic_ns
from jainav2.bt.types import PortInfo, PortDirection, Result, LogicError, RuntimeError
from jainav2.bt.types import typeNameOf, castValue, demangleType, sameTypeName

#: Handle returned by subscriptions; `cancel()` removes the callback.
pub class Subscription {
    pub var owner: list[any]
    pub var callback: any

    pub fn init(self, owner: list[any], callback: any) {
        self.owner = owner
        self.callback = callback
    }

    pub fn cancel(self) -> void {
        var kept: list[any] = []
        for item in self.owner {
            if item is not self.callback { kept.push(item) }
        }
        self.owner.clear()
        for item in kept { self.owner.push(item) }
    }
}

#: One blackboard slot: value (null while uninitialised), type info, and change tracking.
pub class Entry {
    pub var value: any
    pub var info: PortInfo
    pub var sequenceId: int
    pub var stamp: int
    pub var updateCallbacks: list[any]

    pub fn init(self, info: PortInfo) {
        self.value = null
        self.info = info
        self.sequenceId = 0
        self.stamp = 0
        self.updateCallbacks = []
    }

    pub fn touch(self) -> void {
        self.sequenceId += 1
        self.stamp = monotonic_ns()
    }

    pub fn notifyUpdated(self) -> void {
        for cb in list(self.updateCallbacks) { cb() }
    }
}

fn isPrivateKey(key: str) -> bool { return key.len() >= 1 and key[0] == "_" }

fn typedInfo(value: any) -> PortInfo {
    let name = typeNameOf(value)
    let info = PortInfo(PortDirection.INOUT, name)
    return info
}

#: A scope of named values. Subtree blackboards point at their parent and remap keys into it.
pub class Blackboard {
    pub var storage: dict[str, Entry]
    pub var parentBb: Blackboard?
    pub var internalToExternal: dict[str, str]
    pub var autoremapping: bool

    pub fn init(self, parent: Blackboard? = null) {
        self.storage = {}
        self.parentBb = parent
        self.internalToExternal = {}
        self.autoremapping = false
    }

    pub static fn create(parent: Blackboard? = null) -> Blackboard { return Blackboard(parent) }

    pub fn enableAutoRemapping(self, enable: bool) -> void { self.autoremapping = enable }

    pub fn addSubtreeRemapping(self, internal: str, external: str) -> void {
        if not self.internalToExternal.has(internal) {
            self.internalToExternal[internal] = external
        }
    }

    pub fn parent(self) -> Blackboard? { return self.parentBb }

    pub fn rootBlackboard(self) -> Blackboard {
        var bb = self
        var up = bb.parentBb
        while up is not null {
            bb = up
            up = bb.parentBb
        }
        return bb
    }

    pub fn getEntry(self, key: str) -> Entry? {
        if key.starts_with("@") { return self.rootBlackboard().getEntry(key.slice(1)) }
        if self.storage.has(key) { return self.storage[key] }
        let parent = self.parentBb
        if parent is not null {
            if self.internalToExternal.has(key) {
                return parent.getEntry(self.internalToExternal[key])
            }
            if self.autoremapping and not isPrivateKey(key) { return parent.getEntry(key) }
        }
        return null
    }

    pub fn entryInfo(self, key: str) -> PortInfo? {
        let entry = self.getEntry(key)
        if entry is null { return null }
        return entry.info
    }

    pub fn createEntry(self, key: str, info: PortInfo) -> void {
        if key.starts_with("@") {
            if key.find("@", 1) >= 0 {
                throw LogicError("Character '@' used multiple times in the key")
            }
            self.rootBlackboard().createEntryImpl(key.slice(1), info)
        } else {
            self.createEntryImpl(key, info)
        }
    }

    pub fn createEntryImpl(self, key: str, info: PortInfo) -> Entry {
        if key.starts_with("@") { return self.rootBlackboard().createEntryImpl(key.slice(1), info) }
        if self.storage.has(key) {
            let prev = self.storage[key].info
            if not sameTypeName(prev.typeName, info.typeName) and
                prev.isStronglyTyped() and
                info.isStronglyTyped() {
                throw LogicError(
                    f"Blackboard entry [{key}]: once declared, the type of a port shall not change. Previously declared type [{demangleType(prev.typeName)}], current type [{demangleType(info.typeName)}]"
                )
            }
            return self.storage[key]
        }
        let parent = self.parentBb
        if self.internalToExternal.has(key) {
            if parent is null { throw RuntimeError("Missing parent blackboard") }
            return parent.createEntryImpl(self.internalToExternal[key], info)
        }
        if self.autoremapping and not isPrivateKey(key) {
            if parent is null { throw RuntimeError("Missing parent blackboard") }
            return parent.createEntryImpl(key, info)
        }
        let entry = Entry(info)
        self.storage[key] = entry
        return entry
    }

    #: Write a value. `anyValue` mimics upstream's `set<Any>`: no string parsing or numeric widening on a type mismatch.
    pub fn set(self, key: str, value: any, anyValue: bool = false) -> void {
        if key.starts_with("@") {
            self.rootBlackboard().set(key.slice(1), value, anyValue)
            return
        }
        var entry = self.getEntry(key)
        if entry is null {
            let info = if value is str and not anyValue {
                PortInfo(PortDirection.INOUT)
            } else {
                typedInfo(value)
            }
            entry = self.createEntryImpl(key, info)
            entry.value = value
        } elif value is null {
            entry.value = null
        } elif not entry.info.isStronglyTyped() {
            entry.info = typedInfo(value)
            entry.value = value
        } else {
            let prev = entry.info.typeName
            var newValue = value
            if prev != typeNameOf(value) and not sameFamily(prev, value) {
                var mismatching = true
                if not anyValue and value is str and entry.info.converter() is not null {
                    let parsed = entry.info.parseString(value)
                    if parsed is not null {
                        newValue = parsed
                        mismatching = false
                    }
                }
                if not anyValue and mismatching and isNumeric(prev) and isNumeric(typeNameOf(value)) {
                    try {
                        newValue = castValue(prev, value)
                        mismatching = false
                    } catch _e: RuntimeError {
                        mismatching = true
                    }
                }
                if mismatching {
                    throw LogicError(
                        f"Blackboard::set({key}): once declared, the type of a port shall not change. Previously declared type [{demangleType(prev)}], current type [{if anyValue { "BT::Any" } else { demangleType(typeNameOf(value)) }}]"
                    )
                }
            }
            entry.value = newValue
        }
        entry.touch()
        entry.notifyUpdated()
    }

    #: Value of an entry, or an error `Result` when missing or not yet initialised.
    pub fn getStamped(self, key: str) -> Result {
        let entry = self.getEntry(key)
        if entry is null {
            return Result(false, null, f"Blackboard::getStamped() error. Missing key [{key}]")
        }
        if entry.value is null {
            return Result(
                false,
                null,
                f"Blackboard::getStamped() error. Entry [{key}] hasn't been initialized, yet"
            )
        }
        let out = Result(true, entry.value)
        out.sequenceId = entry.sequenceId
        out.stamp = entry.stamp
        return out
    }

    #: Value of an entry; throws when it is missing or uninitialised.
    pub fn get(self, key: str) -> any {
        let entry = self.getEntry(key)
        if entry is null { throw RuntimeError(f"Blackboard::get() error. Missing key [{key}]") }
        if entry.value is null {
            throw RuntimeError(
                f"Blackboard::get() error. Entry [{key}] hasn't been initialized, yet"
            )
        }
        return entry.value
    }

    pub fn has(self, key: str) -> bool {
        let entry = self.getEntry(key)
        return entry is not null and entry.value is not null
    }

    pub fn unset(self, key: str) -> void {
        if self.storage.has(key) { self.storage.remove(key) }
    }

    pub fn subscribeToEntry(self, key: str, callback: fn() -> any) -> Subscription {
        var entry = self.getEntry(key)
        if entry is null { entry = self.createEntryImpl(key, PortInfo(PortDirection.INOUT)) }
        entry.updateCallbacks.push(callback)
        return Subscription(entry.updateCallbacks, callback)
    }

    pub fn notifyEntryUpdated(self, key: str) -> void {
        let entry = self.getEntry(key)
        if entry is not null { entry.notifyUpdated() }
    }

    pub fn getKeyNames(self) -> list[str] { return list(self.storage.keys()) }

    pub fn debugMessage(self) -> void {
        for key in self.storage.keys() {
            let entry = self.storage[key]
            var name = entry.info.typeName
            if name == "" { name = typeNameOf(entry.value) }
            print(f"{key} ({demangleType(name)})")
        }
        for internal in self.internalToExternal.keys() {
            print(
                f"[{internal}] remapped to port of parent tree [{self.internalToExternal[internal]}]"
            )
        }
    }

    #: Copy every entry into `dst` and drop the entries `dst` has that this one lacks.
    pub fn cloneInto(self, dst: Blackboard) -> void {
        for key in list(dst.storage.keys()) {
            if not self.storage.has(key) { dst.storage.remove(key) }
        }
        for key in self.storage.keys() {
            let src = self.storage[key]
            if dst.storage.has(key) {
                let target = dst.storage[key]
                target.value = src.value
                target.info = src.info
                target.touch()
                target.notifyUpdated()
            } else {
                let copy = Entry(src.info)
                copy.value = src.value
                dst.storage[key] = copy
            }
        }
    }
}

fn sameFamily(typeName: str, value: any) -> bool {
    let actual = typeNameOf(value)
    if typeName.starts_with("list[") and actual == "list" { return true }
    if typeName.starts_with("queue[") and actual == "list" { return true }
    if typeName == "uint" and actual == "int" { return true }
    return false
}

fn isNumeric(typeName: str) -> bool {
    return typeName == "int" or typeName == "uint" or typeName == "float" or typeName == "bool"
}
