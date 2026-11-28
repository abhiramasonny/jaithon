#: `jaithon.tool.doc` — the pages `jaithon doc` writes.
#:
#: The tree is built by hand rather than read off disk: a renderer's job is to
#: turn a `ModuleDoc` into a page, and a test that first has to parse a file is
#: testing the parser. The one thing every case here is really checking is that
#: nothing public disappears — a member, a variant or a requirement that the
#: page leaves out is a lie about the API.
from std.test import assert_eq, assert_true, assert_false
from jaithon.tool.doc import DocComment, Entry, ModuleDoc, build_links, coverage
from jaithon.tool.doc import module_name_of, render_index, render_markdown, search_index

fn _documented(text: str) -> DocComment {
    return DocComment(text, [])
}

fn _shape() -> ModuleDoc {
    let colour = Entry(
        "Colour",
        "enum",
        "pub enum Colour",
        _documented("A colour."),
        3,
        [
            Entry("Red", "variant", "Red", _documented("The warm one."), 4),
            Entry("Blue", "variant", "Blue", null, 5),
        ]
    )
    let drawable = Entry(
        "Drawable",
        "trait",
        "pub trait Drawable",
        _documented("Anything that can be drawn."),
        10,
        [
            Entry(
                "draw",
                "method",
                "fn draw(self) -> void",
                _documented("Draw `self`."),
                11
            ),
        ]
    )
    let circle = Entry(
        "Circle",
        "class",
        "pub class Circle: Drawable",
        _documented("A round shape."),
        20,
        [
            Entry(
                "radius",
                "field",
                "pub let radius: float",
                _documented("Distance from the centre."),
                21
            ),
            Entry("draw", "method", "pub fn draw(self) -> void", null, 23),
        ]
    )
    let paint = Entry(
        "paint",
        "fn",
        "pub fn paint(shape: Circle, colour: Colour) -> void",
        _documented("Paint `shape`."),
        30
    )
    return ModuleDoc(
        "demo.shapes",
        "lib/demo/shapes.jai",
        _documented("Shapes and the colours they come in."),
        [colour, drawable, circle, paint]
    )
}

fn test_a_declaration_without_a_doc_comment_is_still_listed() -> void {
    let page = render_markdown(_shape(), [_shape()])
    assert_true("*Undocumented.*" in page)
    assert_true("`Blue` — *undocumented*" in page)
}
