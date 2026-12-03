#: The PX4 simulator_mavlink link: jaiZebo listens on TCP 127.0.0.1:4560+instance, PX4 connects,
#: and every 4 ms step is one HIL_SENSOR out and one HIL_ACTUATOR_CONTROLS back (lockstep).
from std.net import TcpListener, TcpStream
from std.time import monotonic_ns
import .mavlink as mav
from .sim import Sim
from .mavlink import Message, Parser

#: Serves one PX4 instance in lockstep with a `Sim`.
pub class Bridge {
    pub var sim: Sim
    pub var port: int
    pub var stream: TcpStream?
    pub var actuator_messages: int
    pub var timeouts: int
    pub var heartbeats: int
    pub var sim_ns: int
    var listener: TcpListener
    var parser: Parser
    var got_actuators: bool

    pub fn init(self, sim: Sim, instance: int = 0) {
        self.sim = sim
        self.port = 4560 + instance
        self.listener = TcpListener.bind("127.0.0.1", self.port)
        self.stream = null
        self.parser = Parser()
        self.actuator_messages = 0
        self.timeouts = 0
        self.heartbeats = 0
        self.sim_ns = 0
        self.got_actuators = false
    }

    #: Wait up to `timeout` seconds for PX4 to connect; true once connected.
    pub fn accept(self, timeout: float = 60.0) -> bool {
        let s = self.listener.try_accept(timeout)
        if s is null { return false }
        let stream = s ?? (throw ValueError("unreachable"))
        stream.set_nodelay(true)
        self.stream = stream
        return true
    }

    fn _handle(self, m: Message) -> bool {
        if m.msgid == mav.HEARTBEAT {
            self.heartbeats += 1
            return false
        }
        if m.msgid != mav.HIL_ACTUATOR_CONTROLS { return false }
        let controls: list[float] = m.get("controls")
        let mode: int = m.get("mode")
        self.sim.set_controls(controls, mode & 128 != 0)
        self.actuator_messages += 1
        self.got_actuators = true
        return true
    }

    #: Read whatever PX4 sent within `timeout` seconds; true when an actuator message arrived.
    pub fn poll(self, timeout: float) -> bool {
        let stream = self.stream ?? (throw ValueError("PX4 is not connected"))
        var got = false
        var wait = timeout
        loop {
            let data = stream.try_recv(65536, wait)
            if data is null { return got }
            let chunk = data ?? bytes([])
            if chunk.len() == 0 { throw OSError("PX4 closed the simulator link") }
            for m in self.parser.feed(chunk) {
                if self._handle(m) { got = true }
            }
            if got { return true }
        }
        return got
    }

    #: One lockstep step: send this step's sensors, wait for PX4's actuator reply, advance physics.
    #: Until PX4 has sent actuators the wait is `idle_wait` seconds (which also paces boot), then
    #: up to `reply_wait` seconds; a miss is counted in `timeouts` and the step goes ahead.
    pub fn step(self, idle_wait: float = 0.004, reply_wait: float = 1.0) -> void {
        let stream = self.stream ?? (throw ValueError("PX4 is not connected"))
        let t0 = monotonic_ns()
        let frames = self.sim.messages()
        let t1 = monotonic_ns()
        for f in frames { stream.send_all(f) }
        let wait = if self.got_actuators { reply_wait } else { idle_wait }
        if not self.poll(wait) and self.got_actuators { self.timeouts += 1 }
        let t2 = monotonic_ns()
        self.sim.step()
        self.sim_ns += t1 - t0 + monotonic_ns() - t2
    }

    #: Close the PX4 connection and stop listening.
    pub fn close(self) -> void {
        let s = self.stream
        if s is not null { (s ?? (throw ValueError("unreachable"))).close() }
        self.listener.close()
    }
}
