#: STM32H7 timers: periodic update interrupts (TIM6/TIM7 and the general timers) and four-channel
#: PWM (TIM1, TIM2 to TIM5, TIM8), with the update DMA burst DShot uses.
from .hw import reg_read, reg_write, reg_set

pub const TIM1: int = 0x40010000
pub const TIM2: int = 0x40000000
pub const TIM3: int = 0x40000400
pub const TIM4: int = 0x40000800
pub const TIM5: int = 0x40000C00
pub const TIM6: int = 0x40001000
pub const TIM7: int = 0x40001400
pub const TIM8: int = 0x40010400

pub const IRQ_TIM6: int = 54
pub const IRQ_TIM7: int = 55
pub const IRQ_TIM1_UP: int = 25

pub const CR1: int = 0x00
pub const DIER: int = 0x0C
pub const SR: int = 0x10
pub const EGR: int = 0x14
pub const CCMR1: int = 0x18
pub const CCMR2: int = 0x1C
pub const CCER: int = 0x20
pub const CNT: int = 0x24
pub const PSC: int = 0x28
pub const ARR: int = 0x2C
pub const CCR1: int = 0x34
pub const BDTR: int = 0x44
pub const DCR: int = 0x48
pub const DMAR: int = 0x4C

#: Run `base` with prescaler `psc` and period `arr` + 1 ticks, raising the update interrupt.
@compile
pub fn periodic(base: int, psc: int, arr: int) -> void {
    reg_write(base + CR1, 0)
    reg_write(base + PSC, psc)
    reg_write(base + ARR, arr)
    reg_write(base + EGR, 1)
    reg_write(base + SR, 0)
    reg_write(base + DIER, 1)
    reg_write(base + CR1, 1 << 7 | 1)
}

#: Acknowledge the update flag; true when it was set.
@compile
pub fn ack_update(base: int) -> bool {
    let set = reg_read(base + SR) & 1 != 0
    reg_write(base + SR, ~1 & 0xFFFF)
    return set
}

#: Four PWM channels on `base`: tick = timer clock / (`psc` + 1), period `arr` + 1 ticks, all
#: outputs low until `set_compare`. Advanced timers (TIM1, TIM8) get their main output enabled.
@compile
pub fn pwm_init(base: int, psc: int, arr: int) -> void {
    reg_write(base + CR1, 0)
    reg_write(base + PSC, psc)
    reg_write(base + ARR, arr)
    let pwm1 = 6 << 4 | 1 << 3
    reg_write(base + CCMR1, pwm1 | pwm1 << 8)
    reg_write(base + CCMR2, pwm1 | pwm1 << 8)
    for ch in 0..4 { reg_write(base + CCR1 + 4 * ch, 0) }
    reg_write(base + CCER, 1 | 1 << 4 | 1 << 8 | 1 << 12)
    if base == TIM1 or base == TIM8 { reg_set(base + BDTR, 1 << 15) }
    reg_write(base + EGR, 1)
    reg_write(base + CR1, 1 << 7 | 1)
}

#: Set the compare value (high time in ticks) of channel `ch` (0 to 3).
@compile
pub fn set_compare(base: int, ch: int, ticks: int) -> void {
    reg_write(base + CCR1 + 4 * ch, ticks)
}

#: The compare value of channel `ch`.
@compile
pub fn compare(base: int, ch: int) -> int {
    return reg_read(base + CCR1 + 4 * ch)
}

#: Standard servo-style PWM in microseconds on channel `ch`, for a timer ticking at 1 MHz.
@compile
pub fn set_pulse_us(base: int, ch: int, us: int) -> void {
    set_compare(base, ch, us)
}

#: Point the update DMA request at a burst of the four compare registers (DMAR writes CCR1 to CCR4).
@compile
pub fn burst_ccr(base: int) -> void {
    reg_write(base + DCR, 3 << 8 | CCR1 // 4)
    reg_set(base + DIER, 1 << 8)
}
