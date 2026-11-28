# A try's handler guards only its own block: a finally left behind by its block, or one enclosing an inner try, never takes an exception meant for someone else.
fn boom(message: str) -> int { throw ValueError(message) }

fn catch_inside_finally_try() -> void {
    try {
        try {
            boom("inner")
        } catch e: ValueError {
            print(f"caught {e.message} inside a try with a finally")
        }
    } finally {
        print("its finally ran once")
    }
}

fn catch_inside_finally_try_in_a_loop() -> void {
    var caught = 0
    try {
        for round in 0..3 {
            try {
                boom(f"round {round}")
            } catch _e: ValueError {
                caught += 1
                continue
            }
        }
    } finally {
        print(f"caught {caught} rounds before the finally")
    }
}

fn catch_inside_a_catch_with_a_finally() -> void {
    try {
        boom("first")
    } catch _e: ValueError {
        try {
            boom("second")
        } catch e: ValueError {
            print(f"caught {e.message} inside a catch")
        }
    } finally {
        print("and the finally after it")
    }
}

fn catch_inside_a_finally() -> void {
    try {
        print("body")
    } finally {
        try {
            boom("in finally")
        } catch e: ValueError {
            print(f"caught {e.message}")
        }
    }
}

fn a_finally_runs_once_when_it_throws() -> void {
    var runs = 0
    try {
        try {
            print("body")
        } finally {
            runs += 1
            if runs < 3 { boom("from the finally") }
        }
    } catch e: ValueError {
        print(f"caught {e.message} after {runs} run")
    }
}

fn a_later_try_after_a_finished_finally() -> void {
    try {
        print("first try")
    } finally {
        print("first finally")
    }
    try {
        boom("later")
    } catch e: ValueError {
        print(f"the later try caught {e.message}")
    }
}

fn a_loop_of_finished_tries() -> int {
    var total = 0
    for i in 0..100000 {
        try {
            total += i
        } finally {
            total += 1
        }
    }
    try {
        boom("after the loop")
    } catch _e: ValueError {
        total += 1
    }
    return total
}

fn a_catch_around_a_finished_finally_in_a_loop() -> void {
    for _x in [1, 2] {
        try {
            try {
                print("inner body")
            } finally {
                print("inner finally")
            }
        } catch _e: ValueError {
            print("the stale catch ran")
        }
    }
    try {
        boom("after")
    } catch e: ValueError {
        print(f"caught {e.message} the loop")
    }
}

catch_inside_finally_try()
catch_inside_finally_try_in_a_loop()
catch_inside_a_catch_with_a_finally()
catch_inside_a_finally()
a_finally_runs_once_when_it_throws()
a_later_try_after_a_finished_finally()
print(a_loop_of_finished_tries())
a_catch_around_a_finished_finally_in_a_loop()
