pub enum Color { Red, Rgb(r: int, g: int, b: int) }

pub class Point {
    pub var x: int
    pub var y: int

    pub fn init(self, x: int, y: int) {
        self.x = x
        self.y = y
    }
}
