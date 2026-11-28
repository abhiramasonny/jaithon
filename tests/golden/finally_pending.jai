# A finally entered by an exception rethrows that exception, and only at its own end: an inner finally that ends normally, a return out of a finally, or another exception caught inside it changes nothing.
fn boom(message: str) -> int { throw ValueError(message) }

fn note(text: str) -> void { print(text) }

fn an_inner_finally_ends_normally() -> void {
    try {
        try {
            boom("outer")
        } finally {
            try {
                note("inner body")
            } finally {
                note("inner finally")
            }
            note("after the inner try")
        }
    } catch e: ValueError {
        print(f"caught {e.message}")
    }
}

fn tidy() -> void {
    try {
        note("callee body")
    } finally {
        note("callee finally")
    }
}

fn a_callee_finally_ends_normally() -> void {
    try {
        try {
            boom("outer")
        } finally {
            tidy()
            note("after the callee")
        }
    } catch e: ValueError {
        print(f"caught {e.message}")
    }
}

fn another_exception_caught_inside() -> void {
    try {
        try {
            boom("first")
        } finally {
            try {
                boom("second")
            } catch e: ValueError {
                print(f"inside the finally caught {e.message}")
            }
        }
    } catch e: ValueError {
        print(f"outside caught {e.message}")
    }
}

fn an_inner_finally_entered_by_its_own_exception() -> void {
    try {
        try {
            boom("first")
        } finally {
            try {
                try {
                    boom("second")
                } finally {
                    note("inner finally")
                }
            } catch e: ValueError {
                print(f"inside caught {e.message}")
            }
            for item in [1, 2] { note(f"item {item}") }
        }
    } catch e: ValueError {
        print(f"outside caught {e.message}")
    }
}

fn returns_from_a_finally() -> int {
    try {
        boom("swallowed")
    } finally {
        return 5
    }
}

fn a_return_from_a_finally_swallows_once() -> void {
    print(returns_from_a_finally())
    try {
        note("plain body")
    } finally {
        note("plain finally")
    }
    note("after the plain try")
}

an_inner_finally_ends_normally()
a_callee_finally_ends_normally()
another_exception_caught_inside()
an_inner_finally_entered_by_its_own_exception()
a_return_from_a_finally_swallows_once()
