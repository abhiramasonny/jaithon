#: STM32H7 I2C master (the F7/H7 block with NBYTES and AUTOEND): register writes and reads of
#: 7-bit-addressed devices such as barometers and magnetometers.
from .hw import reg_read, reg_write

pub const I2C1: int = 0x40005400
pub const I2C2: int = 0x40005800

pub const CR1: int = 0x00
pub const CR2: int = 0x04
pub const TIMINGR: int = 0x10
pub const ISR: int = 0x18
pub const ICR: int = 0x1C
pub const RXDR: int = 0x24
pub const TXDR: int = 0x28

pub const TXIS: int = 1 << 1
pub const RXNE: int = 1 << 2
pub const NACKF: int = 1 << 4
pub const STOPF: int = 1 << 5
pub const TC: int = 1 << 6
pub const SPIN: int = 100000

#: Enable `base` with timing word `timing` (0x10C0ECFF is 100 kHz from a 120 MHz kernel clock).
@compile
pub fn init(base: int, timing: int) -> void {
    reg_write(base + CR1, 0)
    reg_write(base + TIMINGR, timing)
    reg_write(base + CR1, 1)
}

fn _wait(base: int, mask: int) -> bool {
    for _k in 0..SPIN {
        let s = reg_read(base + ISR)
        if s & NACKF != 0 {
            reg_write(base + ICR, NACKF | STOPF)
            return false
        }
        if s & mask != 0 { return true }
    }
    return false
}

#: Write `n` bytes of `data` to device `addr` and stop; false on a NACK or a timeout.
@compile
pub fn write(base: int, addr: int, data: list[int], n: int) -> bool {
    reg_write(base + CR2, addr << 1 | n << 16 | 1 << 25 | 1 << 13)
    for k in 0..n {
        if not _wait(base, TXIS) { return false }
        reg_write(base + TXDR, data[k] & 0xFF)
    }
    if not _wait(base, STOPF) { return false }
    reg_write(base + ICR, STOPF)
    return true
}

#: Write register number `reg`, then read `n` bytes into `out` with a repeated start.
@compile
pub fn read_regs(base: int, addr: int, reg: int, out: list[int], n: int) -> bool {
    reg_write(base + CR2, addr << 1 | 1 << 16 | 1 << 13)
    if not _wait(base, TXIS) { return false }
    reg_write(base + TXDR, reg & 0xFF)
    if not _wait(base, TC) { return false }
    reg_write(base + CR2, addr << 1 | 1 << 10 | n << 16 | 1 << 25 | 1 << 13)
    for k in 0..n {
        if not _wait(base, RXNE) { return false }
        out[k] = reg_read(base + RXDR) & 0xFF
    }
    if not _wait(base, STOPF) { return false }
    reg_write(base + ICR, STOPF)
    return true
}
