#: The scripting language, ported from BehaviorTree.CPP's script_parser_test.cpp.
from jainav2.bt.mod import Blackboard, ScriptEnv, parseScript, parseScriptAndExecute, validateScript, PortInfo
from jainav2.bt.mod import PortDirection, BehaviorTreeFactory, NodeStatus, RuntimeError, LogicError
from std.test import assert_eq, assert_true, assert_false, assert_throws, assert_near

fn newEnv() -> ScriptEnv { return ScriptEnv(Blackboard.create()) }

fn run(env: ScriptEnv, text: str) -> any {
    let parsed = parseScript(text)
    if not parsed.ok { throw RuntimeError(parsed.error) }
    return parsed.value.run(env)
}

fn fails(env: ScriptEnv, text: str) -> bool {
    try {
        run(env, text)
        return false
    } catch err: Error {
        return true
    }
}

fn value(env: ScriptEnv, text: str) -> any { return parseScriptAndExecute(env, text).value }

fn test_any_types_parser_test() -> void {
    let env = newEnv()
    assert_eq(value(env, "628"), 628)
    assert_eq(value(env, "-628"), -628)
    assert_eq(value(env, "0x100"), 256)
    assert_eq(value(env, "0X100"), 256)
    assert_near(value(env, "3.14"), 3.14, 1e-12)
    assert_near(value(env, "-3.14"), -3.14, 1e-12)
    assert_near(value(env, "3.14e2"), 314.0, 1e-9)
    assert_near(value(env, "3.14e-2"), 0.0314, 1e-12)
    assert_near(value(env, "3e2"), 300.0, 1e-9)
    assert_near(value(env, "3e-2"), 0.03, 1e-12)
    assert_eq(value(env, "'hello world '"), "hello world ")
    assert_eq(value(env, "true"), 1)
    assert_eq(value(env, "false"), 0)
}

fn test_any_types_failing_parser_test() -> void {
    assert_false(validateScript("0X100g").ok)
    assert_false(validateScript("0X100.").ok)
    assert_false(validateScript("3foo").ok)
    assert_false(validateScript("65.").ok)
    assert_false(validateScript("65.43foo").ok)
    assert_false(parseScriptAndExecute(newEnv(), "foo").ok)
}

fn test_integer_literal_out_of_range_is_rejected_parser_test() -> void {
    let env = newEnv()
    assert_false(validateScript("9223372036854775808").ok)
    assert_false(validateScript("99999999999999999999999").ok)
    assert_false(validateScript("0xFFFFFFFFFFFFFFFF").ok)
    assert_false(validateScript("0x8000000000000000").ok)
    assert_false(parseScriptAndExecute(env, "0xFFFFFFFFFFFFFFFF").ok)
    assert_eq(value(env, "9223372036854775807"), 9223372036854775807)
    assert_eq(value(env, "0x7FFFFFFFFFFFFFFF"), 9223372036854775807)
}

fn test_deeply_nested_script_is_rejected_parser_test() -> void {
    assert_false(validateScript("(".repeat(20000) + "0" + ")".repeat(20000)).ok)
    assert_false(validateScript("!".repeat(20000) + "0").ok)
    assert_true(validateScript("1" + "+1".repeat(200)).ok)
    assert_true(validateScript("((((1))))").ok)
}

fn test_long_flat_script_is_rejected_parser_test() -> void {
    let env = newEnv()
    assert_false(validateScript("x := 1" + "+1".repeat(5000)).ok)
    assert_false(validateScript("1" + "+1".repeat(300)).ok)
    assert_eq(value(env, "1" + "+1".repeat(200)), 201)
}

fn test_equations_parser_test() -> void {
    let env = newEnv()
    let vars = env.vars
    assert_eq(run(env, "x:= 3; y:=5; x+y"), 8.0)
    assert_eq(vars.getKeyNames().len(), 2)
    assert_eq(vars.get("x"), 3)
    assert_eq(vars.get("y"), 5)
    assert_eq(run(env, "x+=1"), 4.0)
    assert_eq(run(env, "x += 1"), 5.0)
    assert_eq(run(env, "x-=1"), 4.0)
    assert_eq(run(env, "x -= 1"), 3.0)
    assert_eq(run(env, "x*=2"), 6.0)
    assert_eq(run(env, "-x"), -6.0)
    assert_eq(run(env, "x/=2"), 3.0)
    assert_eq(vars.get("x"), 3)
    assert_eq(run(env, "y"), 5)
    assert_eq(run(env, "y/2"), 2.5)
    assert_eq(run(env, "y*2"), 10.0)
    assert_eq(run(env, "y-x"), 2.0)
    assert_eq(run(env, "y & x"), 1.0)
    assert_eq(run(env, "y | x"), 7.0)
    assert_eq(run(env, "y ^ x"), 6.0)
    assert_true(fails(env, "y ^ 5.1"))

    assert_eq(run(env, "A:='hello'; B:=' '; C:='world'; A+B+C"), "hello world")
    assert_eq(vars.getKeyNames().len(), 5)
    assert_eq(vars.get("A"), "hello")
    run(env, "A= '   right'; B= ' center '; C= 'left    '  ")
    assert_eq(vars.get("A"), "   right")
    assert_eq(vars.get("B"), " center ")
    assert_eq(vars.get("C"), "left    ")

    assert_true(fails(env, "x=A"))
    assert_true(fails(env, "x='msg'"))
    assert_true(fails(env, "A=1.0"))
    assert_true(fails(env, " 'hello' = 'world' "))
    assert_true(fails(env, " 'hello' = 2.0 "))
    assert_true(fails(env, " 3.0 = 2.0 "))
    let size = vars.getKeyNames().len()
    assert_true(fails(env, "new_var=69"))
    assert_eq(vars.getKeyNames().len(), size)

    assert_eq(run(env, "x < y"), 1.0)
    assert_eq(run(env, "y > x"), 1.0)
    assert_eq(run(env, "y != x"), 1.0)
    assert_eq(run(env, "y == x"), 0.0)
    assert_eq(run(env, " 'hello' == 'hello'"), 1.0)
    assert_eq(run(env, " 'hello' != 'world'"), 1.0)
    assert_eq(run(env, " 'hello' < 'world'"), 1.0)
    assert_eq(run(env, " 'hello' > 'world'"), 0.0)
    assert_eq(run(env, "y == x ? 'T' : 'F'"), "F")
    assert_eq(run(env, "y != x ? 'T' : 'F'"), "T")
    assert_eq(run(env, "y == 5"), 1.0)
    assert_eq(run(env, " 'true' "), "true")

    run(env, "v1:= true; v2:= false")
    assert_eq(vars.get("v1"), 1)
    assert_eq(vars.get("v2"), 0)
    assert_eq(run(env, " v2 = true "), 1.0)
    assert_eq(run(env, " v2 = !false "), 1.0)
    assert_eq(run(env, " v2 = !v2 "), 0.0)
    assert_eq(run(env, "v1 && v2"), 0.0)
    assert_eq(run(env, "v1 || v2"), 1.0)
    assert_eq(run(env, "(y == x) && (x == 3)"), 0.0)
    assert_eq(run(env, "(y == x) || (x == 3)"), 1.0)
    assert_eq(run(env, " y == x  &&  x == 3 "), 0.0)
    assert_eq(run(env, " y == x  ||  x == 3 "), 1.0)
    assert_eq(run(env, " par1:='3'; par2:=3; par1==par2"), 1.0)
    assert_eq(run(env, " par1:='3'; par2:=4; par1!=par2"), 1.0)
}

fn test_numeric_string_arithmetic_parser_test() -> void {
    let env = newEnv()
    env.vars.set("int_str", "42")
    env.vars.set("dbl_str", "1.5")
    env.vars.set("text", "hello")
    assert_eq(run(env, "int_str + 1"), 43.0)
    assert_eq(run(env, "1 + int_str"), 43.0)
    assert_eq(run(env, "int_str - 2"), 40.0)
    assert_eq(run(env, "int_str * 2"), 84.0)
    assert_eq(run(env, "3 / dbl_str"), 2.0)
    assert_eq(run(env, "'1e3' + 1"), 1001.0)
    assert_true(fails(env, "text + 1"))
    assert_true(fails(env, "'42abc' + 1"))
    assert_true(fails(env, "'true' + 1"))
    assert_true(fails(env, "' 42' + 1"))
    assert_eq(run(env, "int_str + int_str"), "4242")
    assert_eq(run(env, "int_str .. 1"), "421")
    assert_true(fails(env, "int_str & 1"))
}

fn test_not_initialized_comparison_parser_test() -> void {
    let env = newEnv()
    env.vars.createEntry("x", PortInfo(PortDirection.INOUT, "int"))
    assert_true(fails(env, "x < 0"))
    assert_true(fails(env, "x == 0"))
    assert_true(fails(env, "x > 0"))
    assert_true(fails(env, "x + 1"))
    assert_true(fails(env, "x += 1"))
}

fn test_enums_basic_parser_test() -> void {
    let env = ScriptEnv(Blackboard.create(), {"RED": 1, "BLUE": 3, "GREEN": 5})
    run(env, "A:=RED")
    run(env, "B:=RED")
    run(env, "C:=BLUE")
    assert_eq(run(env, "A==B"), 1.0)
    assert_eq(run(env, "A!=C"), 1.0)
    assert_eq(run(env, "A"), 1)
    assert_eq(run(env, "C"), 3)
}

fn test_enums_xml_parser_test() -> void {
    let factory = BehaviorTreeFactory()
    factory.registerScriptingEnum("THE_ANSWER", 42)
    factory.registerScriptingEnum("RED", 1)
    factory.registerScriptingEnum("BLUE", 3)
    factory.registerScriptingEnum("GREEN", 5)
    let tree = factory.createTreeFromText(
        "<root BTCPP_format=\"4\"><BehaviorTree ID=\"MainTree\"><Script code=\"A:=THE_ANSWER; color1:=RED; color2:=BLUE; color3:=GREEN\"/></BehaviorTree></root>"
    )
    assert_eq(tree.tickWhileRunning(), NodeStatus.SUCCESS)
    let bb = tree.rootBlackboard()
    assert_eq(bb.get("A"), 42)
    assert_eq(bb.get("color1"), 1)
    assert_eq(bb.get("color2"), 3)
    assert_eq(bb.get("color3"), 5)
}

fn test_registering_enum_twice_with_different_values_throws() -> void {
    let factory = BehaviorTreeFactory()
    factory.registerScriptingEnum("X", 1)
    factory.registerScriptingEnum("X", 1)
    assert_throws(LogicError, fn() -> any { factory.registerScriptingEnum("X", 2) })
}

fn test_comparisons_chain_and_precedence() -> void {
    let env = newEnv()
    assert_eq(run(env, "1 < 2 < 3"), 1.0)
    assert_eq(run(env, "1 < 3 < 2"), 0.0)
    assert_eq(run(env, "2 + 3 * 4"), 14.0)
    assert_eq(run(env, "(2 + 3) * 4"), 20.0)
    assert_eq(run(env, "~5"), -6.0)
    assert_eq(run(env, "1 == 1.0"), 1.0)
    assert_eq(run(env, "'a' .. 3 .. 'b'"), "a3b")
    assert_eq(run(env, "true ? 1 : 2"), 1)
    assert_eq(run(env, "false ? 1 : true ? 3 : 4"), 3)
}

fn test_script_error_messages() -> void {
    let env = newEnv()
    let parsed = parseScript("1 +")
    assert_false(parsed.ok)
    assert_eq(parsed.error, "Expected operand at position 3 (got '')")
    assert_eq(parseScript("").error, "Empty Script")
    assert_eq(parseScript("'abc").error, "Invalid token ''abc' at position 0")
    let missing = parseScriptAndExecute(env, "q = 1")
    assert_eq(
        missing.error,
        "Error in script [q = 1]\nThe blackboard entry [q] doesn't exist, yet.\nIf you want to create a new one, use the operator [:=] instead of [=]"
    )
}
