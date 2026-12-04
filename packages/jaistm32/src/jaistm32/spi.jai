#: STM32H7 SPI (the H7 block with CSTART and TSIZE): 8-bit master transfers with a GPIO chip select,
#: and the register read and write framing IMUs use (bit 7 of the first byte set for a read).
from .hw import reg_read, reg_write, reg_read8, reg_write8
import .gpio as gpio

pub const SPI1: int = 0x40013000
pub const SPI4: int = 0x40013400

pub const CR1: int = 0x00
pub const CR2: int = 0x04
pub const CFG1: int = 0x08
pub const CFG2: int = 0x0C
pub const SR: int = 0x14
pub const IFCR: int = 0x18
pub const TXDR: int = 0x20
pub const RXDR: int = 0x30

pub const SPIN: int = 100000

#: Master, mode 3 (CPOL 1, CPHA 1), 8-bit frames, clock = kernel clock / 2**(`div_log2`), software NSS.
@compile
pub fn init(base: int, div_log2: int) -> void {
    reg_write(base + CR1, 0)
    reg_write(base + CFG1, (div_log2 - 1 & 7) << 28 | 7)
    reg_write(base + CFG2, 1 << 26 | 1 << 22 | 1 << 25 | 1 << 24)
    reg_write(base + CR1, 1 << 12)
}

#: Exchange `n` bytes: `tx[0..n]` out, `rx[0..n]` in, with chip select `cs_port`/`cs_pin` held low.
#: False on a timeout.
@compile
pub fn transfer(
    base: int,
    cs_port: int,
    cs_pin: int,
    tx: list[int],
    rx: list[int],
    n: int
) -> bool {
    gpio.write(cs_port, cs_pin, false)
    reg_write(base + CR2, n)
    reg_write(base + CR1, 1 << 12 | 1)
    reg_write(base + CR1, 1 << 12 | 1 << 9 | 1)
    var ok = true
    for k in 0..n {
        var spin = 0
        while reg_read(base + SR) & 2 == 0 and spin < SPIN { spin += 1 }
        reg_write8(base + TXDR, tx[k])
        spin = 0
        while reg_read(base + SR) & 1 == 0 and spin < SPIN { spin += 1 }
        if spin >= SPIN { ok = false }
        rx[k] = reg_read8(base + RXDR)
    }
    var spin = 0
    while reg_read(base + SR) & 8 == 0 and spin < SPIN { spin += 1 }
    reg_write(base + IFCR, 0x18)
    reg_write(base + CR1, 1 << 12)
    gpio.write(cs_port, cs_pin, true)
    return ok
}

#: Read register `reg` of a device on `base` (first byte `reg | 0x80`); -1 on a timeout.
@compile
pub fn read_reg(base: int, cs_port: int, cs_pin: int, reg: int, scratch: list[int]) -> int {
    scratch[0] = reg | 0x80
    scratch[1] = 0
    if not transfer(base, cs_port, cs_pin, scratch, scratch, 2) { return -1 }
    return scratch[1]
}

#: Write `value` to register `reg`.
@compile
pub fn write_reg(
    base: int,
    cs_port: int,
    cs_pin: int,
    reg: int,
    value: int,
    scratch: list[int]
) -> bool {
    scratch[0] = reg & 0x7F
    scratch[1] = value
    return transfer(base, cs_port, cs_pin, scratch, scratch, 2)
}
