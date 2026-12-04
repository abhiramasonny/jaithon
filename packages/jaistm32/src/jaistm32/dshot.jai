#: DShot ESC protocol on a four-channel timer: frame encoding, the bit-pattern buffer the timer's
#: update DMA burst writes into CCR1 to CCR4, and the 1 to 2047 throttle mapping.
from .hw import reg_write
import .tim as tim
import .dma as dma

pub const BITS: int = 16
#: Two zero slots after the 16 bits leave the line low between frames.
pub const SLOTS: int = 18

#: A frame: 11-bit `value` (0 disarm, 1 to 47 commands, 48 to 2047 throttle), the telemetry bit
#: and the 4-bit XOR checksum, most significant bit first.
@compile
pub fn frame(value: int, telemetry: bool) -> int {
    let v = (value & 0x7FF) << 1 | (if telemetry { 1 } else { 0 })
    let crc = (v ^ v >> 4 ^ v >> 8) & 0xF
    return v << 4 | crc
}

#: The DShot value for a normalized motor command in [0, 1]; 0 stays 0 (motor stopped).
@compile
pub fn throttle(u: float) -> int {
    if not (u > 0.0) { return 0 }
    let x = if u > 1.0 { 1.0 } else { u }
    return 48 + int(x * 1999.0 + 0.5)
}

#: Timer ticks per bit and the high times of a 1 and a 0 for DShot `rate` (150, 300, 600, 1200)
#: from a timer clock of `clock_hz`, as `[period, one, zero]` written into `out`.
@compile
pub fn timing(clock_hz: int, rate: int, out: list[int]) -> void {
    let period = clock_hz // (rate * 1000)
    out[0] = period
    out[1] = period * 3 // 4
    out[2] = period * 3 // 8
}

#: Write the burst buffer at `addr` (SLOTS x 4 words, channel-interleaved) for four frames.
@compile
pub fn fill(addr: int, frames: list[int], one: int, zero: int) -> void {
    for slot in 0..SLOTS {
        for ch in 0..4 {
            var w = 0
            if slot < BITS {
                w = if frames[ch] >> (BITS - 1 - slot) & 1 == 1 { one } else { zero }
            }
            reg_write(addr + 16 * slot + 4 * ch, w)
        }
    }
}

#: Prepare `timer` (four PWM channels at the DShot bit period) and DMA1 `stream` on its update request.
@compile
pub fn init(timer: int, stream: int, request: int, period: int) -> void {
    tim.pwm_init(timer, 0, period - 1)
    tim.burst_ccr(timer)
    dma.route(stream, request)
}

#: Send the frames in the buffer at `addr`: one DMA burst of SLOTS x 4 words into the timer's DMAR.
@compile
pub fn send(timer: int, stream: int, addr: int) -> void {
    dma.start(stream, timer + 0x4C, addr, SLOTS * 4, 1, 2, false)
}
