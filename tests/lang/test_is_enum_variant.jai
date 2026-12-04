from std.test import assert_eq

enum Token { Num(value: float), Name(text: str), Op(text: str), End, Start }

enum Other { Name(text: str), End }

fn kinds(token: Token) -> str {
    if token is Token.Name { return "name" }
    if token is Token.Num { return "num" }
    if token is Token.End { return "end" }
    if token is not Token.Op and token is not Token.Start { return "?" }
    return "other"
}

fn test_is_tests_a_payload_variant() {
    assert_eq(Token.Name("x") is Token.Name, true)
    assert_eq(Token.Name("x") is Token.Op, false)
    assert_eq(Token.Num(1.5) is Token.Name, false)
}

fn test_is_not_tests_a_payload_variant() {
    assert_eq(Token.Name("x") is not Token.Name, false)
    assert_eq(Token.Op("+") is not Token.Name, true)
}

fn test_is_tests_a_payload_free_variant() {
    assert_eq(Token.End is Token.End, true)
    assert_eq(Token.End is Token.Start, false)
    assert_eq(Token.Name("x") is Token.End, false)
    assert_eq(Token.End is not Token.End, false)
}

fn test_a_variant_of_another_enum_never_matches() {
    assert_eq(Other.Name("x") is Token.Name, false)
    assert_eq(Other.End is Token.End, false)
}

fn test_non_enum_values_never_match() {
    let value: any = 3
    assert_eq(value is Token.Name, false)
    assert_eq(value is Token.End, false)
}

fn test_variant_tests_inside_a_hot_function() {
    var names = 0
    var ends = 0
    for i in 0..3000 {
        let token = if i % 3 == 0 {
            Token.Name("n")
        } else {
            if i % 3 == 1 {
                Token.End
            } else {
                Token.Num(1.0)
            }
        }
        let kind = kinds(token)
        if kind == "name" { names += 1 }
        if kind == "end" { ends += 1 }
    }
    assert_eq(names, 1000)
    assert_eq(ends, 1000)
}
