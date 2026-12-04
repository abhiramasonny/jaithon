pub enum Color { Red, Green, Blue, Rgb(r: int, g: int, b: int) }

pub enum Shade { Dark(color: Color), Light(color: Color) }

pub class Point {
    pub var x: int
    pub var y: int

    pub fn init(self, x: int, y: int) {
        self.x = x
        self.y = y
    }
}

pub class Segment {
    pub var start: Point
    pub var end: Point

    pub fn init(self, start: Point, end: Point) {
        self.start = start
        self.end = end
    }
}

pub let LIMIT: int = 10
pub let OFFSET: int = 20
pub let TOP: int = 30
pub let NAME: str = "shapes"

pub fn red() -> Color { return Color.Red }

pub fn shaded(color: Color) -> Shade { return Shade.Dark(color) }
