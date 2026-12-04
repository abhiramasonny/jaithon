#: STM32H743 driver check for Renode (`make baremetal-test`): clock, NVIC and timer interrupts, GPIO, DMA,
#: interrupt-driven USART receive over a UART hub, PWM, DShot frames, SPI to an LSM6DSO and I2C to a BMP180.
from std.baremetal import attach_interrupt
from jaistm32.hw import reg_write, reg_write8, reg_read, shared_load, wfi, core_hz
from jaistm32.core import irq_enable, cycle_count, cycles_since
from jaistm32.rcc import clock_480, clock_source, enable, APB1LENR, APB2ENR, AHB2ENR, PCLK_HZ, TIMCLK_HZ
from jaistm32.gpio import output, write, latched, alternate, PB, PD, PE
from jaistm32.usart import init, putc, flush, on_rx_irq, ring_get, dma_tx_init, dma_send, dma_done, USART1, USART2, USART3
from jaistm32.tim import periodic, ack_update, pwm_init, set_compare, compare, TIM6, TIM1
from jaistm32.dma import copy_words, route, start, remaining, REQ_TIM1_UP, REQ_USART1_TX
import jaistm32.dma as dma
from jaistm32.dshot import frame, throttle, timing, fill, SLOTS
import jaistm32.spi as spi
import jaistm32.i2c as i2c

const SRAM1: int = 0x30000000
const IRQ_USART2: int = 38
const IRQ_TIM6: int = 54

fn b2i(b: bool) -> int {
    if b { return 1 }
    return 0
}

fn if_read(ok: bool, v: int) -> int {
    if ok { return v }
    return -1
}

fn on_tim6(t6: list[int]) -> void {
    if ack_update(TIM6) { t6[0] = t6[0] + 1 }
}

fn on_usart2(rx: list[int]) -> void { on_rx_irq(USART2, rx) }

fn main() -> void {
    var t6: list[int] = [0] * 2
    var rx: list[int] = [0] * 67
    var buf: list[int] = [0] * 8
    var frames: list[int] = [0] * 4
    var dsh: list[int] = [0] * 3
    var msg: list[int] = [74, 97, 105, 116, 104, 111, 110]
    let ok = clock_480()
    init(USART3, PCLK_HZ, 115200, false)
    print(f"clock ok {b2i(ok)} source {clock_source()} hz {core_hz()}")

    output(PB, 0)
    write(PB, 0, true)
    let hi = latched(PB, 0)
    write(PB, 0, false)
    print(f"gpio {b2i(hi)} {b2i(latched(PB, 0))}")

    attach_interrupt(IRQ_TIM6, on_tim6)
    enable(APB1LENR, 4)
    irq_enable(IRQ_TIM6)
    periodic(TIM6, TIMCLK_HZ // 1000000 - 1, 999)
    let c0 = cycle_count()
    while shared_load(t6, 0) < 5 { wfi() }
    print(f"tim6 interrupts {shared_load(t6, 0)} cycles {b2i(cycles_since(c0) > 0)}")

    dma.init()
    enable(AHB2ENR, 29)
    for k in 0..16 { reg_write(SRAM1 + 4 * k, k * 0x01010101 + 7) }
    let copied = copy_words(0, SRAM1, SRAM1 + 0x100, 16)
    var same = 0
    for k in 0..16 {
        if reg_read(SRAM1 + 0x100 + 4 * k) == k * 0x01010101 + 7 { same += 1 }
    }
    print(f"dma copy {b2i(copied)} words {same}")

    enable(APB2ENR, 4)
    enable(APB1LENR, 17)
    alternate(PD, 5, 7)
    alternate(PD, 6, 7)
    init(USART1, PCLK_HZ, 921600, false)
    attach_interrupt(IRQ_USART2, on_usart2)
    init(USART2, PCLK_HZ, 921600, true)
    irq_enable(IRQ_USART2)
    for k in 0..3 { putc(USART1, msg[k]) }
    flush(USART1)
    dma_tx_init(USART1, 3, REQ_USART1_TX)
    for k in 3..7 { reg_write8(SRAM1 + 0x200 + k - 3, msg[k]) }
    dma_send(USART1, 3, SRAM1 + 0x200, 4)
    var waits = 0
    while not dma_done(USART1, 3) and waits < 1000000 { waits += 1 }
    var got = 0
    var sum = 0
    var spins = 0
    while got < 7 and spins < 2000000 {
        let c = ring_get(rx)
        if c >= 0 {
            got += 1
            sum = sum * 3 + c
        }
        spins += 1
    }
    print(f"usart irq bytes {got} sum {sum} dropped {rx[2]}")

    enable(APB2ENR, 0)
    alternate(PE, 9, 1)
    alternate(PE, 11, 1)
    alternate(PE, 13, 1)
    alternate(PE, 14, 1)
    pwm_init(TIM1, TIMCLK_HZ // 1000000 - 1, 2499)
    for ch in 0..4 { set_compare(TIM1, ch, 1000 + 250 * ch) }
    print(f"pwm 400 Hz compare {compare(TIM1, 0)} {compare(TIM1, 3)}")

    timing(TIMCLK_HZ, 600, dsh)
    frames[0] = frame(1046, false)
    frames[1] = frame(throttle(0.5), false)
    frames[2] = frame(0, false)
    frames[3] = frame(throttle(1.0), true)
    fill(SRAM1 + 0x400, frames, dsh[1], dsh[2])
    print(
        f"dshot600 period {dsh[0]} one {dsh[1]} zero {dsh[2]} frames {frames[0]} {frames[1]} {frames[2]} {frames[3]}"
    )
    print(
        f"dshot slot0 {reg_read(SRAM1 + 0x400)} slot15 {reg_read(SRAM1 + 0x400 + 16 * 15)} slot17 {reg_read(SRAM1 + 0x400 + 16 * 17)}"
    )
    route(1, REQ_TIM1_UP)
    start(1, TIM1 + 0x4C, SRAM1 + 0x400, SLOTS * 4, 1, 2, false)
    print(f"dshot dma armed remaining {remaining(1)}")

    enable(APB2ENR, 13)
    alternate(PE, 2, 5)
    alternate(PE, 5, 5)
    alternate(PE, 6, 5)
    output(PE, 4)
    write(PE, 4, true)
    spi.init(spi.SPI4, 3)
    print(f"spi lsm6dso who_am_i {spi.read_reg(spi.SPI4, PE, 4, 0x0F, buf)}")

    enable(APB1LENR, 21)
    alternate(PB, 8, 4)
    alternate(PB, 9, 4)
    i2c.init(i2c.I2C1, 0x10C0ECFF)
    let read = i2c.read_regs(i2c.I2C1, 0x77, 0xD0, buf, 1)
    print(f"i2c bmp180 chip id {if_read(read, buf[0])}")
}
