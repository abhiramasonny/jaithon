#: vsc category=dynamic typed=yes
#: Object-heavy simulation: 400 Particle objects stepped 160000 times under four polymorphic Force subclasses.
const PARTICLES: int = 400
const STEPS: int = 160000
const DT: float = 0.001

class Particle {
    pub var x: float
    pub var y: float
    pub var vx: float
    pub var vy: float
    pub var ax: float
    pub var ay: float

    fn init(self, x: float, y: float, vx: float, vy: float) {
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.ax = 0.0
        self.ay = 0.0
    }

    pub fn integrate(self, dt: float) {
        self.vx += self.ax * dt
        self.vy += self.ay * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.ax = 0.0
        self.ay = 0.0
    }
}

class Force {
    fn init(self) { }

    pub fn apply(self, p: Particle) { }
}

class Gravity extends Force {
    pub var g: float

    fn init(self, g: float) { self.g = g }

    pub fn apply(self, p: Particle) { p.ay -= self.g }
}

class Drag extends Force {
    pub var k: float

    fn init(self, k: float) { self.k = k }

    pub fn apply(self, p: Particle) {
        p.ax -= self.k * p.vx
        p.ay -= self.k * p.vy
    }
}

class Spring extends Force {
    pub var cx: float
    pub var cy: float
    pub var k: float

    fn init(self, cx: float, cy: float, k: float) {
        self.cx = cx
        self.cy = cy
        self.k = k
    }

    pub fn apply(self, p: Particle) {
        p.ax += self.k * (self.cx - p.x)
        p.ay += self.k * (self.cy - p.y)
    }
}

class Wind extends Force {
    pub var strength: float

    fn init(self, strength: float) { self.strength = strength }

    pub fn apply(self, p: Particle) {
        p.ax += self.strength * (1.0 - p.y * p.y * 0.01)
    }
}

@compile
fn step(ps: list[Particle], forces: list[Force], dt: float) {
    for p in ps {
        for f in forces { f.apply(p) }
        p.integrate(dt)
    }
}

fn main() -> int {
    var ps: list[Particle] = []
    for i in 0..PARTICLES {
        ps.push(
            Particle(
                float(i % 20) - 10.0,
                float(i // 20) - 10.0,
                float(i % 7) * 0.1,
                float(i % 5) * -0.1
            )
        )
    }
    let forces: list[Force] = [Gravity(9.81), Drag(0.1), Spring(0.0, 0.0, 2.0), Wind(0.5)]
    for _s in 0..STEPS { step(ps, forces, DT) }
    var sx: float = 0.0
    var sy: float = 0.0
    var sv: float = 0.0
    for p in ps {
        sx += p.x
        sy += p.y
        sv += p.vx * p.vx + p.vy * p.vy
    }
    print(f"{sx:.9g}")
    print(f"{sy:.9g}")
    print(f"{sv:.9g}")
    return 0
}
