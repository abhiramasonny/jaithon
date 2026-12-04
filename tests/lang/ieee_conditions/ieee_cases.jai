@ieee
fn if_ge(x: float) -> float {
    if x >= 0.0 { return 1.0 }
    return 0.0
}

@ieee
fn if_elif(x: float) -> float {
    if x < 0.0 {
        return -1.0
    } elif x > 0.0 {
        return 1.0
    }
    return 0.0
}

@ieee
fn if_and_not(x: float, y: float) -> float {
    if x < y and y < 2.0 { return 1.0 }
    if not x <= y { return 2.0 }
    return 0.0
}

@ieee
fn loop_cond(x: float) -> float {
    var n = 0.0
    while x < 3.0 and n < 2.0 { n += 1.0 }
    let t = if x > 0.0 { 5.0 } else { 6.0 }
    return n + t
}
