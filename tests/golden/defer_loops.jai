# A defer in a loop keeps its iteration's values and runs once, in reverse order, at function exit.
class Box {
    pub let name: str
    pub var freed: bool

    pub fn init(self, name: str) {
        self.name = name
        self.freed = false
    }

    pub fn free(self) -> void {
        if self.freed { print(f"double free {self.name}") }
        self.freed = true
        print(f"freed {self.name}")
    }
}

fn report(tag: str, value: int) -> void {
    print(f"{tag} {value}")
}

fn for_loop() -> int {
    for index in 0..3 {
        let box = Box(f"for {index}")
        defer { box.free() }
    }
    let later = [1.0, 2.0]
    print(f"for body done, later has {later.len()}")
    return 0
}

fn while_loop() -> void {
    var i = 0
    while i < 3 {
        var seen = i
        defer { report("while", seen) }
        seen += 10
        i += 1
    }
    print("while body done")
}

fn with_break() -> void {
    for index in 0..10 {
        let box = Box(f"break {index}")
        defer { box.free() }
        if index == 2 { break }
    }
    print("break body done")
}

fn with_continue() -> void {
    for index in 0..5 {
        if index % 2 == 1 { continue }
        let box = Box(f"continue {index}")
        defer { box.free() }
        if index == 2 { continue }
        print(f"kept {index}")
    }
    print("continue body done")
}

fn early_return() -> int {
    var i = 0
    while true {
        let box = Box(f"return {i}")
        defer { box.free() }
        if i == 2 { return i * 100 }
        i += 1
    }
}

fn throw_caught_outside() -> void {
    try {
        for index in 0..5 {
            let box = Box(f"throw {index}")
            defer { box.free() }
            if index == 1 { throw ValueError("stop") }
        }
    } catch e: ValueError {
        print(f"caught {e.message}")
    }
    let later = [3.0]
    print(f"throw body done, later has {later.len()}")
}

fn throw_out_of_function() -> void {
    for index in 0..5 {
        let box = Box(f"escape {index}")
        defer { box.free() }
        if index == 1 { throw ValueError("escape") }
    }
}

fn nested_loops() -> void {
    for outer in 0..2 {
        let row = Box(f"row {outer}")
        defer { row.free() }
        for inner in 0..2 {
            defer { report(f"cell {outer}", inner) }
        }
    }
    print("nested body done")
}

fn reads_loop_variable() -> void {
    for index in 0..3 {
        defer { report("index", index) }
    }
    print("index body done")
}

class Owner {
    pub let tag: str

    pub fn init(self, tag: str) { self.tag = tag }

    pub fn run(self) -> void {
        for index in 0..2 {
            defer { print(f"{self.tag} {index}") }
        }
        print("method body done")
    }
}

class Child extends Owner {
    pub fn init(self, tag: str) { super.init(tag) }

    pub fn run(self) -> void {
        for _index in 0..2 {
            defer { super.run() }
        }
        print("child body done")
    }
}

fn writes_outer_var() -> int {
    var total = 0
    let add_all = fn() -> void {
        for index in 1..4 {
            defer {
                total += index
            }
        }
        print(f"inside lambda {total}")
    }
    add_all()
    print(f"after lambda {total}")
    defer { print(f"total at exit {total}") }
    total += 100
    return total
}

fn nested_defer() -> void {
    for index in 0..2 {
        defer {
            for inner in 0..2 {
                defer { report(f"inner of {index}", inner) }
            }
            print(f"outer {index}")
        }
    }
    print("nested defer body done")
}

print(f"for returned {for_loop()}")
while_loop()
with_break()
with_continue()
print(f"early return gave {early_return()}")
throw_caught_outside()
try {
    throw_out_of_function()
} catch e: ValueError {
    print(f"caller caught {e.message}")
}
nested_loops()
reads_loop_variable()
Owner("owner").run()
Child("child").run()
print(f"writes returned {writes_outer_var()}")
nested_defer()
