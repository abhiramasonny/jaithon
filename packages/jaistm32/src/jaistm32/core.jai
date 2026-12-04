#: Cortex-M7 core peripherals: NVIC enable, pending and priority, the DWT cycle counter and the
#: MPU region that makes DMA buffers non-cacheable.
from .hw import reg_read, reg_write, reg_set, dsb, isb

pub const NVIC_ISER: int = 0xE000E100
pub const NVIC_ICER: int = 0xE000E180
pub const NVIC_ISPR: int = 0xE000E200
pub const NVIC_ICPR: int = 0xE000E280
pub const NVIC_IPR: int = 0xE000E400
pub const DWT_CYCCNT: int = 0xE0001004
pub const MPU_CTRL: int = 0xE000ED94
pub const MPU_RNR: int = 0xE000ED98
pub const MPU_RBAR: int = 0xE000ED9C
pub const MPU_RASR: int = 0xE000EDA0
pub const SCB_SHCSR: int = 0xE000ED24

#: Enable external interrupt `irq` in the NVIC.
@compile
pub fn irq_enable(irq: int) -> void {
    reg_write(NVIC_ISER + irq // 32 * 4, 1 << irq % 32)
    dsb()
    isb()
}

#: Disable external interrupt `irq`.
@compile
pub fn irq_disable(irq: int) -> void {
    reg_write(NVIC_ICER + irq // 32 * 4, 1 << irq % 32)
    dsb()
    isb()
}

#: True when `irq` is enabled.
@compile
pub fn irq_enabled(irq: int) -> bool {
    return reg_read(NVIC_ISER + irq // 32 * 4) >> irq % 32 & 1 == 1
}

#: Clear a pending `irq`.
@compile
pub fn irq_unpend(irq: int) -> void {
    reg_write(NVIC_ICPR + irq // 32 * 4, 1 << irq % 32)
}

#: Set a pending `irq` (software trigger).
@compile
pub fn irq_trigger(irq: int) -> void {
    reg_write(NVIC_ISPR + irq // 32 * 4, 1 << irq % 32)
}

#: Priority of `irq`, 0 (highest) to 15; the H7 implements the top four bits.
@compile
pub fn irq_priority(irq: int, level: int) -> void {
    let addr = NVIC_IPR + irq // 4 * 4
    let shift = irq % 4 * 8
    reg_write(addr, reg_read(addr) & ~(0xFF << shift) | (level & 15) << 4 << shift)
}

#: The DWT cycle counter (32 bits, wraps).
@compile
pub fn cycle_count() -> int {
    return reg_read(DWT_CYCCNT)
}

#: Cycles from `start` to now, through one 32-bit wrap.
@compile
pub fn cycles_since(start: int) -> int {
    return reg_read(DWT_CYCCNT) - start & 0xFFFFFFFF
}

#: Make `[base, base + 2**size_log2)` normal non-cacheable memory with MPU region `region`, for
#: buffers DMA reads and writes; the default memory map stays in force elsewhere.
@compile
pub fn mpu_noncacheable(region: int, base: int, size_log2: int) -> void {
    dsb()
    reg_write(MPU_CTRL, 0)
    reg_write(MPU_RNR, region)
    reg_write(MPU_RBAR, base)
    reg_write(MPU_RASR, 1 << 28 | 3 << 24 | 1 << 19 | size_log2 - 1 << 1 | 1)
    reg_write(MPU_CTRL, 1 << 2 | 1)
    dsb()
    isb()
}
