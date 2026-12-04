#: STM32H743 reset and clock control: PLL1 from HSI to 480 MHz at VOS0, bus prescalers, flash
#: wait states and peripheral clock gates (RM0433 sections 6 to 8).
from .hw import reg_read, reg_write, reg_set, reg_modify, wait_bits, set_core_hz, dsb

pub const RCC: int = 0x58024400
pub const CR: int = RCC + 0x00
pub const CFGR: int = RCC + 0x10
pub const D1CFGR: int = RCC + 0x18
pub const D2CFGR: int = RCC + 0x1C
pub const D3CFGR: int = RCC + 0x20
pub const PLLCKSELR: int = RCC + 0x28
pub const PLLCFGR: int = RCC + 0x2C
pub const PLL1DIVR: int = RCC + 0x30
pub const AHB1ENR: int = RCC + 0xD8
pub const AHB2ENR: int = RCC + 0xDC
pub const AHB4ENR: int = RCC + 0xE0
pub const APB1LENR: int = RCC + 0xE8
pub const APB2ENR: int = RCC + 0xF0
pub const APB4ENR: int = RCC + 0xF4

pub const PWR_CR3: int = 0x58024800 + 0x0C
pub const PWR_D3CR: int = 0x58024800 + 0x18
pub const SYSCFG_PWRCR: int = 0x58000400 + 0x2C
pub const FLASH_ACR: int = 0x52002000

pub const HSI_HZ: int = 64000000
pub const SYSCLK_HZ: int = 480000000
pub const HCLK_HZ: int = 240000000
#: APB1 to APB4 run at HCLK / 2; timers on APB1 and APB2 see twice that.
pub const PCLK_HZ: int = 120000000
pub const TIMCLK_HZ: int = 240000000

pub const SPIN: int = 1000000

#: Run the core at 480 MHz from PLL1 (HSI 64 MHz / 4 * 60 / 2), AXI and AHB at 240 MHz, APBs at
#: 120 MHz, VOS0 and four flash wait states. False when a ready flag never came up.
@compile
pub fn clock_480() -> bool {
    reg_modify(PWR_CR3, 0x7, 0x2)
    reg_modify(PWR_D3CR, 0x3 << 14, 0x3 << 14)
    if not wait_bits(PWR_D3CR, 1 << 13, 1 << 13, SPIN) { return false }
    reg_set(APB4ENR, 1 << 1)
    reg_set(SYSCFG_PWRCR, 1)
    if not wait_bits(PWR_D3CR, 1 << 13, 1 << 13, SPIN) { return false }
    reg_set(CR, 1)
    if not wait_bits(CR, 1 << 2, 1 << 2, SPIN) { return false }
    reg_modify(PLLCKSELR, 0x3F3, 4 << 4)
    reg_modify(PLLCFGR, 0x7000F, 3 << 2 | 1 << 16 | 1 << 17 | 1 << 18)
    reg_write(PLL1DIVR, 59 | 1 << 9 | 3 << 16 | 1 << 24)
    reg_set(CR, 1 << 24)
    if not wait_bits(CR, 1 << 25, 1 << 25, SPIN) { return false }
    reg_modify(FLASH_ACR, 0x3F, 4 | 2 << 4)
    if reg_read(FLASH_ACR) & 0xF != 4 { return false }
    reg_modify(D1CFGR, 0xF7F, 8 | 4 << 4)
    reg_modify(D2CFGR, 0x770, 4 << 4 | 4 << 8)
    reg_modify(D3CFGR, 0x70, 4 << 4)
    reg_modify(CFGR, 0x7, 3)
    if not wait_bits(CFGR, 0x38, 3 << 3, SPIN) { return false }
    dsb()
    set_core_hz(SYSCLK_HZ)
    return true
}

#: The system clock source switch status: 0 HSI, 1 CSI, 2 HSE, 3 PLL1.
@compile
pub fn clock_source() -> int {
    return reg_read(CFGR) >> 3 & 7
}

#: Turn on the clock gate `bit` of enable register `reg` and wait for the write to land.
@compile
pub fn enable(reg: int, bit: int) -> void {
    reg_set(reg, 1 << bit)
    let _back = reg_read(reg)
    dsb()
}
