#: STM32F767 (Nucleo-F767ZI) driver check for Renode (`make baremetal-test`): the second Cortex-M7 target.
#: Its RCC, GPIO, SPI and DMA are different blocks from the H7's (`jaistm32.f7`); USART, I2C, timers and the
#: NVIC are shared with the H7 drivers. An ICM-20948 sits on SPI1 and a BMP180 on I2C1; USART1 talks to USART2
#: through a Renode UART hub.
from std.baremetal import attach_interrupt
from jaistm32.hw import reg_write, reg_read, shared_load, wfi, core_hz
from jaistm32.core import irq_enable
from jaistm32.f7 import clock_216, clock_source, enable, alternate, output, write, latched, spi_init, spi_read_reg
from jaistm32.f7 import dma_copy_words, APB1ENR, APB2ENR, PCLK1_HZ, PCLK2_HZ, TIMCLK1_HZ, SPI1
from jaistm32.usart import init, putc, on_rx_irq, ring_get, USART1, USART2, USART3
from jaistm32.tim import periodic, ack_update, TIM6
import jaistm32.i2c as i2c

const PA: int = 0
const PB: int = 1
const PD: int = 3
const IRQ_TIM6: int = 54
const IRQ_USART2: int = 38
const SRAM2: int = 0x2007C000

fn b2i(b: bool) -> int {
    if b { return 1 }
    return 0
}

fn on_tim6(t6: list[int]) -> void {
    if ack_update(TIM6) { t6[0] = t6[0] + 1 }
}

fn on_usart2(rx: list[int]) -> void { on_rx_irq(USART2, rx) }

fn main() -> void {
    var t6: list[int] = [0] * 2
    var rx: list[int] = [0] * 35
    var buf: list[int] = [0] * 4
    let ok = clock_216()
    init(USART3, PCLK1_HZ, 115200, false)
    print(f"f767 clock ok {b2i(ok)} source {clock_source()} hz {core_hz()}")

    output(PB, 0)
    write(PB, 0, true)
    let hi = latched(PB, 0)
    write(PB, 0, false)
    print(f"gpio led {b2i(hi)} {b2i(latched(PB, 0))}")

    attach_interrupt(IRQ_TIM6, on_tim6)
    enable(APB1ENR, 4)
    irq_enable(IRQ_TIM6)
    periodic(TIM6, TIMCLK1_HZ // 1000000 - 1, 999)
    while shared_load(t6, 0) < 5 { wfi() }
    print(f"tim6 interrupts {shared_load(t6, 0)}")

    for k in 0..8 { reg_write(SRAM2 + 4 * k, 0x1000 + k) }
    let copied = dma_copy_words(0, SRAM2, SRAM2 + 0x40, 8)
    var same = 0
    for k in 0..8 {
        if reg_read(SRAM2 + 0x40 + 4 * k) == 0x1000 + k { same += 1 }
    }
    print(f"dma2 copy {b2i(copied)} words {same}")

    enable(APB1ENR, 17)
    alternate(PD, 5, 7)
    alternate(PD, 6, 7)
    attach_interrupt(IRQ_USART2, on_usart2)
    init(USART2, PCLK1_HZ, 115200, true)
    irq_enable(IRQ_USART2)
    enable(APB2ENR, 4)
    alternate(PA, 9, 7)
    alternate(PA, 10, 7)
    init(USART1, PCLK2_HZ, 115200, false)
    putc(USART1, 70)
    putc(USART1, 55)
    var got = 0
    var sum = 0
    var spins = 0
    while got < 2 and spins < 1000000 {
        let c = ring_get(rx)
        if c >= 0 {
            got += 1
            sum = sum * 256 + c
        }
        spins += 1
    }
    print(f"usart1 to usart2 irq bytes {got} value {sum}")

    enable(APB2ENR, 12)
    alternate(PA, 5, 5)
    alternate(PA, 6, 5)
    alternate(PA, 7, 5)
    output(PA, 4)
    write(PA, 4, true)
    spi_init(SPI1, 4)
    print(f"spi1 icm20948 who_am_i {spi_read_reg(SPI1, PA, 4, 0x00)}")

    enable(APB1ENR, 21)
    alternate(PB, 8, 4)
    alternate(PB, 9, 4)
    i2c.init(i2c.I2C1, 0x10C0ECFF)
    let read = i2c.read_regs(i2c.I2C1, 0x77, 0xD0, buf, 1)
    let chip: int = if read { buf[0] } else { -1 }
    print(f"i2c1 bmp180 chip id {chip}")
}
