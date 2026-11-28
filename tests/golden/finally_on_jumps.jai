# A break or continue that leaves a try runs its finally on the way out, and only the finallys it leaves.
fn continue_in_while() -> void {
    var i = 0
    while i < 2 {
        i += 1
        try {
            continue
        } finally {
            print(f"finally after continue {i}")
        }
    }
}

fn break_in_for() -> void {
    for i in 0..3 {
        try {
            if i == 1 { break }
            print(f"body {i}")
        } finally {
            print(f"finally {i}")
        }
    }
}

fn break_out_of_an_inner_loop() -> void {
    try {
        for i in 0..3 {
            try {
                for j in 0..3 {
                    if j == 1 { break }
                    print(f"cell {i} {j}")
                }
            } finally {
                print(f"row {i} finally")
            }
        }
    } finally {
        print("outer finally once")
    }
}

fn break_through_two_finallys() -> void {
    for i in 0..3 {
        try {
            try {
                if i == 1 { break }
            } finally {
                print(f"inner finally {i}")
            }
        } finally {
            print(f"outer finally {i}")
        }
    }
    print("after the break")
}

fn continue_then_throw() -> void {
    var ran = 0
    for _i in 0..2 {
        try {
            continue
        } finally {
            ran += 1
        }
    }
    try {
        throw ValueError("after")
    } catch e: ValueError {
        print(f"caught {e.message} after {ran} finallys")
    }
}

continue_in_while()
break_in_for()
break_out_of_an_inner_loop()
break_through_two_finallys()
continue_then_throw()
