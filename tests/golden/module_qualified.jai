# Names reached through a module alias (bases, traits, generics, catches, guards), a module's own `init`, and same-named classes in two modules.
import fixtures.qual_ros as ros
import fixtures.qual_time as other
import fixtures.qual_relay as relay
from fixtures.qual_time import Time
from std.isolate import spawn

class Talker extends ros.Node {
    pub var chatter: ros.Publisher[str]

    pub fn init(self) -> void {
        super.init("talker", enable_rosout: false)
        self.chatter = ros.Publisher[str]("chatter")
    }
}

class Labelled: ros.Named {
    pub fn label(self) -> str { return "labelled" }
}

fn topic_of(p: ros.Publisher[str]) -> str { return p.topic }

fn label_of(n: ros.Named) -> str { return n.label() }

fn ros_seconds(t: ros.Time) -> int { return t.sec }

fn other_nsec(t: Time) -> int { return t.nsec }

fn echo(v: any) -> any { return v }

fn throw_ros(message: str) -> void { throw ros.RosError(message) }

fn rejects(label: str, body: fn() -> any) -> void {
    try {
        body()
        print(f"{label}: accepted")
    } catch e: TypeError {
        print(f"{label}: {e.message}")
    }
}

fn main() -> void {
    let t = Talker()
    print(t.name, t.rosout, t.describe(), t is ros.Node)
    print(topic_of(t.chatter))
    let p: ros.Publisher[int] = ros.Publisher[int]("ints")
    print(p.topic)
    print(label_of(Labelled()), Labelled() is ros.Named)

    try { throw_ros("table") } catch e: ros.RosError { print("caught", e.message) }
    for word in ["dispatch"] {
        try {
            throw_ros(word)
        } catch e: ros.RosError {
            print("caught", e.message)
        } finally {
            print("finally")
        }
    }

    print(ros.init(), ros.init(2), ros.init(offset: 3))
    let f = ros.init
    var total = 0
    for i in 0..2000 { total += f(i % 2) }
    print(total)

    let ros_any = ros.time_as_any(1)
    let other_any = other.time_as_any(2)
    print(ros_seconds(ros_any), other_nsec(other_any), ros.seconds(ros_any))
    rejects("other as ros", || ros_seconds(other_any))
    rejects("ros as other", || other_nsec(ros_any))
    rejects("other into ros.seconds", || ros.seconds(other_any))
    print(ros_any is ros.Time, ros_any is Time, other_any is Time, other_any is ros.Time)

    let relayed = relay.relayed_time(5)
    print(relayed is ros.Time, ros_seconds(relayed))

    let ros_back = spawn(echo, ros.Time(7)).join()
    let other_back = spawn(echo, other.Time(8)).join()
    print(ros_back is ros.Time, ros_back is Time, other_back is Time)
    print(ros_seconds(ros_back), other_nsec(other_back))
    rejects("ros back as other", || other_nsec(ros_back))
}
