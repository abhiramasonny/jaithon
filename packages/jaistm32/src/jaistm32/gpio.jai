#: STM32H7 GPIO: ports A to K at 0x58020000 + 0x400 * port, pins as outputs, inputs or alternate functions.
from .hw import reg_read, reg_write, reg_modify
from .rcc import enable

const _AHB4ENR: int = 0x58024400 + 0xE0

pub const PA: int = 0
pub const PB: int = 1
pub const PC: int = 2
pub const PD: int = 3
pub const PE: int = 4

pub const MODER: int = 0x00
pub const OSPEEDR: int = 0x08
pub const PUPDR: int = 0x0C
pub const IDR: int = 0x10
pub const ODR: int = 0x14
pub const BSRR: int = 0x18
pub const AFRL: int = 0x20

#: Base address of `port`.
@compile
pub fn base(port: int) -> int {
    return 0x58020000 + 0x400 * port
}

#: Clock the port and put `pin` in alternate function `af` (very high speed).
@compile
pub fn alternate(port: int, pin: int, af: int) -> void {
    enable(_AHB4ENR, port)
    let b = base(port)
    reg_modify(b + AFRL + pin // 8 * 4, 0xF << pin % 8 * 4, af << pin % 8 * 4)
    reg_modify(b + OSPEEDR, 3 << pin * 2, 3 << pin * 2)
    reg_modify(b + MODER, 3 << pin * 2, 2 << pin * 2)
}

#: Clock the port and make `pin` a push-pull output.
@compile
pub fn output(port: int, pin: int) -> void {
    enable(_AHB4ENR, port)
    reg_modify(base(port) + MODER, 3 << pin * 2, 1 << pin * 2)
}

#: Drive output `pin` high or low.
@compile
pub fn write(port: int, pin: int, high: bool) -> void {
    reg_write(base(port) + BSRR, if high { 1 << pin } else { 1 << pin + 16 })
}

#: The input level of `pin`.
@compile
pub fn read(port: int, pin: int) -> bool {
    return reg_read(base(port) + IDR) >> pin & 1 == 1
}

#: The output latch of `pin`.
@compile
pub fn latched(port: int, pin: int) -> bool {
    return reg_read(base(port) + ODR) >> pin & 1 == 1
}
