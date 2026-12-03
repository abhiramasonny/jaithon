#: `std.xml`: elements, attributes, text, entities, CDATA, comments, namespaces, positions and errors.
import std.xml as xml
from std.xml import XmlError
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn test_elements_attributes_and_text() -> void {
    let root = xml.parse(
        "<?xml version=\"1.0\"?>\n<!-- c -->\n<a x='1' y=\"two words\">\n  <b>hi</b><c/>tail<d k=\"v\" />\n</a>\n"
    )
    assert_eq(root.name, "a")
    assert_eq(root.get("x"), "1")
    assert_eq(root.get("y"), "two words")
    assert_eq(root.get("z", "dflt"), "dflt")
    assert_eq(root.children.len(), 3)
    assert_eq(root.find("b")?.text, "hi")
    assert_eq(root.find("c")?.tail, "tail")
    assert_eq(root.find("d")?.get("k"), "v")
    assert_eq(root.iter("d").len(), 1)
    assert_eq(root.iter().len(), 4)
}

fn test_entities_cdata_and_comments() -> void {
    let root = xml.parse(
        "<a t=\"&lt;&amp;&quot;&#65;&#x42;\">x &amp; y &#955;<![CDATA[<raw> & stuff]]><!-- gone -->z</a>"
    )
    assert_eq(root.get("t"), "<&\"AB")
    assert_eq(root.text, "x & y λ<raw> & stuff" + "z")
    let kept = xml.parse("<a><!--note--><b/></a>", true)
    assert_eq(kept.children[0].name, "#comment")
    assert_eq(kept.children[0].text, "note")
    assert_eq(kept.children.len(), 2)
}

fn test_namespaces_as_prefixes() -> void {
    let root = xml.parse(
        "<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\"><xacro:macro name=\"m\"/><plain/></robot>"
    )
    let macro = root.children[0]
    assert_eq(macro.name, "xacro:macro")
    assert_eq(macro.prefix(), "xacro")
    assert_eq(macro.local(), "macro")
    assert_eq(macro.namespace(), "http://www.ros.org/wiki/xacro")
    assert_eq(root.children[1].prefix(), "")
    assert_eq(root.children[1].namespace(), null)
}

fn test_line_and_column_positions() -> void {
    let root = xml.parse("<a>\n  <b>\n    <c/>\n  </b>\n</a>")
    assert_eq(root.line, 1)
    let c = root.find("b")?.find("c") ?? root
    assert_eq(c.line, 3)
    assert_eq(c.column, 5)
}

fn test_errors_carry_line_and_column() -> void {
    try {
        xml.parse("<a>\n  <b>\n</a>")
        assert_true(false)
    } catch e: XmlError {
        assert_eq(e.line, 3)
        assert_true(
            e.message.contains("mismatched closing tag </a>, expected </b> (opened at line 2)")
        )
    }
    assert_throws(XmlError, || xml.parse("<a>"))
    assert_throws(XmlError, || xml.parse("<a x=1/>"))
    assert_throws(XmlError, || xml.parse("<a x='1' x='2'/>"))
    assert_throws(XmlError, || xml.parse("<a>&nope;</a>"))
    assert_throws(XmlError, || xml.parse("<a/><b/>"))
    assert_throws(XmlError, || xml.parse("text<a/>"))
    assert_throws(XmlError, || xml.parse(""))
    try {
        xml.parse("<a>\n<b x=\"1\" y=\"2></b></a>")
        assert_true(false)
    } catch e: XmlError {
        assert_eq(e.line, 2)
    }
}

fn test_gt_inside_attribute_value() -> void {
    let root = xml.parse("<a expr=\"${1 > 0}\" q='say \"hi\"'/>")
    assert_eq(root.get("expr"), "${1 > 0}")
    assert_eq(root.get("q"), "say \"hi\"")
}

fn test_doctype_is_skipped() -> void {
    let root = xml.parse("<!DOCTYPE a [<!ENTITY x \"y\">]><a/>")
    assert_eq(root.name, "a")
}

fn test_round_trip_through_to_string() -> void {
    let root = xml.parse("<a k=\"&lt;1&gt;\"><b>t &amp; u</b><c/></a>")
    let again = xml.parse(xml.to_string(root))
    assert_eq(again.get("k"), "<1>")
    assert_eq(again.find("b")?.text, "t & u")
    assert_eq(xml.to_string(root, 0), "<a k=\"&lt;1&gt;\"><b>t &amp; u</b><c/></a>")
}

fn test_names_are_validated() -> void {
    assert_throws(XmlError, || xml.parse("<a b${x}=\"1\"/>"))
    assert_throws(XmlError, || xml.parse("<a$b/>"))
    assert_throws(XmlError, || xml.parse("<1a/>"))
    assert_eq(xml.parse("<ns:a-b.c_d x:y=\"1\"/>").get("x:y"), "1")
}

fn test_parses_a_large_document_quickly() -> void {
    var parts: list[str] = ["<root>"]
    for i in 0..20000 {
        parts.push(f"<link name=\"l{i}\"><origin xyz=\"0 0 {i}\" rpy=\"0 0 0\"/></link>")
    }
    parts.push("</root>")
    let root = xml.parse("".join(parts))
    assert_eq(root.children.len(), 20000)
}
