#: STM32F76x/F77x (Cortex-M7, RM0410) parts that differ from the H7: reset and clock control (PLL from HSI
#: to 216 MHz with over-drive), GPIO on AHB1, the older SPI block and DMA2 memory-to-memory transfers.
#: USART, I2C, timers and the core peripherals are the same blocks as on the H7 (`usart`, `i2c`, `tim`, `core`).
from .hw import reg_read, reg_write, reg_set, reg_modify, reg_read8, reg_write8, wait_bits, set_core_hz, dsb

pub const RCC: int = 0x40023800
pub const CR: int = RCC + 0x00
pub const PLLCFGR: int = RCC + 0x04
pub const CFGR: int = RCC + 0x08
pub const AHB1ENR: int = RCC + 0x30
pub const APB1ENR: int = RCC + 0x40
pub const APB2ENR: int = RCC + 0x44
pub const PWR_CR1: int = 0x40007000
pub const PWR_CSR1: int = 0x40007004
pub const FLASH_ACR: int = 0x40023C00

pub const SYSCLK_HZ: int = 216000000
#: APB1 at SYSCLK / 4, APB2 at SYSCLK / 2; timers on either see 108 and 216 MHz.
pub const PCLK1_HZ: int = 54000000
pub const PCLK2_HZ: int = 108000000
pub const TIMCLK1_HZ: int = 108000000

pub const SPIN: int = 1000000

#: Run the core at 216 MHz from the main PLL (HSI 16 MHz / 8 * 216 / 2), with over-drive, seven flash wait
#: states, APB1 at 54 MHz and APB2 at 108 MHz. False when a ready flag never came up.
@compile
pub fn clock_216() -> bool {
    reg_set(APB1ENR, 1 << 28)
    let _back = reg_read(APB1ENR)
    reg_set(CR, 1)
    if not wait_bits(CR, 1 << 1, 1 << 1, SPIN) { return false }
    reg_write(PLLCFGR, 8 | 216 << 6 | 0 << 16 | 0 << 22 | 9 << 24)
    reg_set(CR, 1 << 24)
    if not wait_bits(CR, 1 << 25, 1 << 25, SPIN) { return false }
    reg_set(PWR_CR1, 1 << 16)
    if not wait_bits(PWR_CSR1, 1 << 16, 1 << 16, SPIN) { return false }
    reg_set(PWR_CR1, 1 << 17)
    if not wait_bits(PWR_CSR1, 1 << 17, 1 << 17, SPIN) { return false }
    reg_modify(FLASH_ACR, 0xF, 7)
    if reg_read(FLASH_ACR) & 0xF != 7 { return false }
    reg_modify(CFGR, 0xFCF0, 5 << 10 | 4 << 13)
    reg_modify(CFGR, 0x3, 2)
    if not wait_bits(CFGR, 0xC, 2 << 2, SPIN) { return false }
    dsb()
    set_core_hz(SYSCLK_HZ)
    return true
}

#: The system clock source switch status: 0 HSI, 1 HSE, 2 PLL.
@compile
pub fn clock_source() -> int {
    return reg_read(CFGR) >> 2 & 3
}

#: Turn on clock gate `bit` of enable register `reg`.
@compile
pub fn enable(reg: int, bit: int) -> void {
    reg_set(reg, 1 << bit)
    let _back = reg_read(reg)
    dsb()
}

#: Base address of GPIO `port` (0 for A).
@compile
pub fn gpio_base(port: int) -> int {
    return 0x40020000 + 0x400 * port
}

#: Clock `port` and put `pin` in alternate function `af`.
@compile
pub fn alternate(port: int, pin: int, af: int) -> void {
    enable(AHB1ENR, port)
    let b = gpio_base(port)
    reg_modify(b + 0x20 + pin // 8 * 4, 0xF << pin % 8 * 4, af << pin % 8 * 4)
    reg_modify(b + 0x08, 3 << pin * 2, 3 << pin * 2)
    reg_modify(b, 3 << pin * 2, 2 << pin * 2)
}

#: Clock `port` and make `pin` a push-pull output.
@compile
pub fn output(port: int, pin: int) -> void {
    enable(AHB1ENR, port)
    reg_modify(gpio_base(port), 3 << pin * 2, 1 << pin * 2)
}

#: Drive output `pin` high or low.
@compile
pub fn write(port: int, pin: int, high: bool) -> void {
    reg_write(gpio_base(port) + 0x18, if high { 1 << pin } else { 1 << pin + 16 })
}

#: The output latch of `pin`.
@compile
pub fn latched(port: int, pin: int) -> bool {
    return reg_read(gpio_base(port) + 0x14) >> pin & 1 == 1
}

pub const SPI1: int = 0x40013000

#: Master, mode 3, 8-bit frames, clock = PCLK / 2**(`div_log2`), software NSS.
@compile
pub fn spi_init(base: int, div_log2: int) -> void {
    reg_write(base, 0)
    reg_write(base + 0x04, 7 << 8 | 1 << 12)
    reg_write(base, 1 << 9 | 1 << 8 | (div_log2 - 1 & 7) << 3 | 1 << 2 | 1 << 1 | 1)
    reg_set(base, 1 << 6)
}

#: Exchange one byte; -1 on a timeout.
@compile
pub fn spi_byte(base: int, out: int) -> int {
    var spin = 0
    while reg_read(base + 0x08) & 2 == 0 and spin < SPIN { spin += 1 }
    reg_write8(base + 0x0C, out)
    spin = 0
    while reg_read(base + 0x08) & 1 == 0 and spin < SPIN { spin += 1 }
    if spin >= SPIN { return -1 }
    return reg_read8(base + 0x0C)
}

#: Read register `reg` of the device behind chip select `cs_port`/`cs_pin` (first byte `reg | 0x80`).
@compile
pub fn spi_read_reg(base: int, cs_port: int, cs_pin: int, reg: int) -> int {
    write(cs_port, cs_pin, false)
    let _a = spi_byte(base, reg | 0x80)
    let v = spi_byte(base, 0)
    while reg_read(base + 0x08) & 1 << 7 != 0 { }
    write(cs_port, cs_pin, true)
    return v
}

pub const DMA2: int = 0x40026400

#: Copy `n` words from `src` to `dst` with DMA2 stream `stream` (memory to memory) and wait; false on an error.
@compile
pub fn dma_copy_words(stream: int, src: int, dst: int, n: int) -> bool {
    enable(AHB1ENR, 22)
    let cr = DMA2 + 0x10 + 0x18 * stream
    reg_write(cr, 0)
    while reg_read(cr) & 1 != 0 { }
    let shift = if stream % 4 == 0 {
        0
    } elif stream % 4 == 1 {
        6
    } elif stream % 4 == 2 {
        16
    } else {
        22
    }
    let ifcr = if stream < 4 { DMA2 + 0x08 } else { DMA2 + 0x0C }
    let isr = if stream < 4 { DMA2 } else { DMA2 + 0x04 }
    reg_write(ifcr, 0x3D << shift)
    reg_write(cr + 8, src)
    reg_write(cr + 12, dst)
    reg_write(cr + 4, n)
    dsb()
    reg_write(cr, 2 << 6 | 1 << 9 | 1 << 10 | 2 << 11 | 2 << 13 | 1)
    loop {
        let f = reg_read(isr) >> shift
        if f & 0x08 != 0 { return false }
        if f & 0x20 != 0 { break }
    }
    reg_write(ifcr, 0x3D << shift)
    return true
}
