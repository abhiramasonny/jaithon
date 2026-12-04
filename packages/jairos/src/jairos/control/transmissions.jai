#: transmission_interface: simple, differential and four-bar linkage transmissions mapping actuator
#: position, velocity and effort to joint space and back, and loaders that build them from `<transmission>`.
from .description import TransmissionInfo

#: A transmission description that cannot be loaded (wrong joint or actuator count, zero reduction).
pub class TransmissionError extends ValueError {
    pub fn init(self, message: str) { ValueError.init(self, message) }
}

#: The base transmission: `actuator_to_joint(kind, values)` and `joint_to_actuator(kind, values)` map one
#: quantity (`position`, `velocity`, `effort`, also `torque`/`force` as effort and `absolute_position` as
#: position); `bind` connects slots of a value list so `read`/`write` map every bound quantity at once.
pub class Transmission {
    pub var values: list[float]
    pub var joint_slots: dict[str, list[int]]
    pub var actuator_slots: dict[str, list[int]]

    pub fn init(self) { self.base_setup() }

    #: Set the base fields; subclasses call this from their own `init`.
    pub fn base_setup(self) -> void {
        self.values = []
        self.joint_slots = {}
        self.actuator_slots = {}
    }

    #: Joints on the joint side.
    pub fn num_joints(self) -> int { return 1 }

    #: Actuators on the actuator side.
    pub fn num_actuators(self) -> int { return 1 }

    #: Map actuator values of `kind` to joint values.
    pub fn actuator_to_joint(self, kind: str, a: list[float]) -> list[float] { return a }

    #: Map joint values of `kind` to actuator values.
    pub fn joint_to_actuator(self, kind: str, j: list[float]) -> list[float] { return j }

    #: Bind `values` and, per quantity, the joint and actuator slots (`{"position": [3], ...}`).
    pub fn bind(
        self,
        values: list[float],
        joint_slots: dict[str, list[int]],
        actuator_slots: dict[str, list[int]]
    ) -> void {
        self.values = values
        self.joint_slots = joint_slots
        self.actuator_slots = actuator_slots
    }

    fn map_all(self, to_joint: bool) -> void {
        for (kind, js) in self.joint_slots.items() {
            let acts = self.actuator_slots.get(kind)
            if acts == null { continue }
            let a: list[int] = acts ?? []
            if a.len() != self.num_actuators() or js.len() != self.num_joints() { continue }
            if to_joint {
                let out = self.actuator_to_joint(kind, a.map(|s| self.values[s]))
                for i in 0..js.len() { self.values[js[i]] = out[i] }
            } else {
                let out = self.joint_to_actuator(kind, js.map(|s| self.values[s]))
                for i in 0..a.len() { self.values[a[i]] = out[i] }
            }
        }
    }

    #: Actuator state slots to joint state slots for every bound quantity.
    pub fn read(self) -> void { self.map_all(true) }

    #: Joint command slots to actuator command slots for every bound quantity.
    pub fn write(self) -> void { self.map_all(false) }
}

fn _kind(kind: str) -> str {
    if kind == "torque" or kind == "force" { return "effort" }
    if kind == "absolute_position" { return "position" }
    return kind
}

fn _check(r: float, what: str) -> float {
    if r == 0.0 { throw TransmissionError(f"{what} reduction must not be zero") }
    return r
}

#: One actuator, one joint: joint = actuator / reduction + offset (position), / reduction (velocity),
#: * reduction (effort).
pub class SimpleTransmission extends Transmission {
    pub var reduction: float
    pub var offset: float

    pub fn init(self, reduction: float, offset: float = 0.0) {
        self.base_setup()
        self.reduction = _check(reduction, "joint")
        self.offset = offset
    }

    pub fn actuator_to_joint(self, kind: str, a: list[float]) -> list[float] {
        let k = _kind(kind)
        if k == "position" { return [a[0] / self.reduction + self.offset] }
        if k == "velocity" { return [a[0] / self.reduction] }
        return [a[0] * self.reduction]
    }

    pub fn joint_to_actuator(self, kind: str, j: list[float]) -> list[float] {
        let k = _kind(kind)
        if k == "position" { return [(j[0] - self.offset) * self.reduction] }
        if k == "velocity" { return [j[0] * self.reduction] }
        return [j[0] / self.reduction]
    }
}

#: Two actuators driving two joints through a differential (`actuator_reduction`, `joint_reduction`, `joint_offset`).
pub class DifferentialTransmission extends Transmission {
    pub var ar: list[float]
    pub var jr: list[float]
    pub var offset: list[float]

    pub fn init(
        self,
        actuator_reduction: list[float],
        joint_reduction: list[float],
        joint_offset: list[float] = [0.0, 0.0]
    ) {
        self.base_setup()
        self.ar = actuator_reduction.map(|r| _check(r, "actuator"))
        self.jr = joint_reduction.map(|r| _check(r, "joint"))
        self.offset = joint_offset
    }

    pub fn num_joints(self) -> int { return 2 }

    pub fn num_actuators(self) -> int { return 2 }

    pub fn actuator_to_joint(self, kind: str, a: list[float]) -> list[float] {
        let k = _kind(kind)
        let ar = self.ar
        let jr = self.jr
        if k == "effort" {
            return [jr[0] * (a[0] * ar[0] + a[1] * ar[1]), jr[1] * (a[0] * ar[0] - a[1] * ar[1])]
        }
        let off = if k == "position" { self.offset } else { [0.0, 0.0] }
        return [
            (a[0] / ar[0] + a[1] / ar[1]) / (2.0 * jr[0]) + off[0],
            (a[0] / ar[0] - a[1] / ar[1]) / (2.0 * jr[1]) + off[1],
        ]
    }

    pub fn joint_to_actuator(self, kind: str, j: list[float]) -> list[float] {
        let k = _kind(kind)
        let ar = self.ar
        let jr = self.jr
        if k == "effort" {
            return [
                (j[0] / jr[0] + j[1] / jr[1]) / (2.0 * ar[0]),
                (j[0] / jr[0] - j[1] / jr[1]) / (2.0 * ar[1]),
            ]
        }
        let off = if k == "position" { self.offset } else { [0.0, 0.0] }
        let q0 = j[0] - off[0]
        let q1 = j[1] - off[1]
        return [(q0 * jr[0] + q1 * jr[1]) * ar[0], (q0 * jr[0] - q1 * jr[1]) * ar[1]]
    }
}

#: Two actuators driving two joints through a four-bar linkage (same parameters as the differential).
pub class FourBarLinkageTransmission extends Transmission {
    pub var ar: list[float]
    pub var jr: list[float]
    pub var offset: list[float]

    pub fn init(
        self,
        actuator_reduction: list[float],
        joint_reduction: list[float],
        joint_offset: list[float] = [0.0, 0.0]
    ) {
        self.base_setup()
        self.ar = actuator_reduction.map(|r| _check(r, "actuator"))
        self.jr = joint_reduction.map(|r| _check(r, "joint"))
        self.offset = joint_offset
    }

    pub fn num_joints(self) -> int { return 2 }

    pub fn num_actuators(self) -> int { return 2 }

    pub fn actuator_to_joint(self, kind: str, a: list[float]) -> list[float] {
        let k = _kind(kind)
        let ar = self.ar
        let jr = self.jr
        if k == "effort" { return [jr[0] * a[0] * ar[0] + a[1] * ar[1], jr[1] * a[1] * ar[1]] }
        let off = if k == "position" { self.offset } else { [0.0, 0.0] }
        let j0 = a[0] / (jr[0] * ar[0])
        return [j0 + off[0], (a[1] / ar[1] - j0) / jr[1] + off[1]]
    }

    pub fn joint_to_actuator(self, kind: str, j: list[float]) -> list[float] {
        let k = _kind(kind)
        let ar = self.ar
        let jr = self.jr
        if k == "effort" {
            return [(j[0] - j[1] / jr[1]) / (jr[0] * ar[0]), j[1] / (ar[1] * jr[1])]
        }
        let off = if k == "position" { self.offset } else { [0.0, 0.0] }
        let q0 = j[0] - off[0]
        let q1 = j[1] - off[1]
        return [q0 * jr[0] * ar[0], (q0 + q1 * jr[1]) * ar[1]]
    }
}

#: Build the transmission a `<transmission>` element describes (`transmission_interface/SimpleTransmission`,
#: `DifferentialTransmission` or `FourBarLinkageTransmission`), as the pluginlib loaders do.
pub fn load_transmission(info: TransmissionInfo) -> Transmission {
    let t = info.type_
    if t.ends_with("SimpleTransmission") {
        if info.joints.len() != 1 {
            throw TransmissionError(f"{info.name}: a simple transmission needs exactly one joint")
        }
        return SimpleTransmission(info.joints[0].mechanical_reduction, info.joints[0].offset)
    }
    let two = info.joints.len() == 2 and info.actuators.len() == 2
    if t.ends_with("DifferentialTransmission") or t.ends_with("FourBarLinkageTransmission") {
        if not two {
            throw TransmissionError(f"{info.name}: {t} needs two joints and two actuators")
        }
        let ar = info.actuators.map(|a| a.mechanical_reduction)
        let jr = info.joints.map(|j| j.mechanical_reduction)
        let off = info.joints.map(|j| j.offset)
        if t.ends_with("DifferentialTransmission") { return DifferentialTransmission(ar, jr, off) }
        return FourBarLinkageTransmission(ar, jr, off)
    }
    throw TransmissionError(f"{info.name}: unknown transmission plugin '{t}'")
}
