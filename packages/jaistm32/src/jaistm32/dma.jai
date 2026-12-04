#: STM32H7 DMA1 streams 0 to 7 with DMAMUX1 request routing: peripheral and memory-to-memory
#: transfers, completion flags and the transfer-complete interrupt.
from .hw import reg_read, reg_write, dsb
from .rcc import enable

const _AHB1ENR: int = 0x58024400 + 0xD8

pub const DMA1: int = 0x40020000
pub const DMAMUX1: int = 0x40020800
pub const DIR_P2M: int = 0
pub const DIR_M2P: int = 1
pub const DIR_M2M: int = 2
pub const SIZE_BYTE: int = 0
pub const SIZE_HALF: int = 1
pub const SIZE_WORD: int = 2

pub const REQ_TIM1_UP: int = 15
pub const REQ_USART1_RX: int = 41
pub const REQ_USART1_TX: int = 42
pub const REQ_USART2_RX: int = 43
pub const REQ_USART2_TX: int = 44
pub const REQ_USART3_RX: int = 45
pub const REQ_USART3_TX: int = 46

#: NVIC numbers of the DMA1 stream interrupts.
pub const IRQ_STREAM0: int = 11
pub const IRQ_STREAM7: int = 47

#: The control register of `stream`; NDTR, PAR, M0AR follow at +4, +8, +12.
@compile
pub fn stream_cr(stream: int) -> int {
    return DMA1 + 0x10 + 0x18 * stream
}

#: The bit position of `stream`'s flag group in LISR/HISR.
@compile
fn _flag_shift(stream: int) -> int {
    let k = stream % 4
    return if k == 0 { 0 } elif k == 1 { 6 } elif k == 2 { 16 } else { 22 }
}

#: Clock DMA1 and DMAMUX1.
@compile
pub fn init() -> void {
    enable(_AHB1ENR, 0)
}

#: Route DMAMUX1 channel `stream` to peripheral request `request`.
@compile
pub fn route(stream: int, request: int) -> void {
    reg_write(DMAMUX1 + 4 * stream, request & 0x7F)
}

#: Clear every flag of `stream`.
@compile
pub fn clear(stream: int) -> void {
    let ifcr = if stream < 4 { DMA1 + 0x08 } else { DMA1 + 0x0C }
    reg_write(ifcr, 0x3D << _flag_shift(stream))
}

#: The flags of `stream`: bit 5 transfer complete, 4 half transfer, 3 transfer error, 0 FIFO error.
@compile
pub fn flags(stream: int) -> int {
    let isr = if stream < 4 { DMA1 } else { DMA1 + 0x04 }
    return reg_read(isr) >> _flag_shift(stream) & 0x3D
}

#: Stop `stream` and wait until it is off.
@compile
pub fn stop(stream: int) -> void {
    let cr = stream_cr(stream)
    reg_write(cr, reg_read(cr) & ~1)
    while reg_read(cr) & 1 != 0 { }
}

#: Start `n` items from `src` to `dst` (P2M and M2P: `src`/`dst` is the peripheral register as the
#: direction says) with element size `size`, optionally circular, the memory side incrementing.
@compile
pub fn start(
    stream: int,
    periph: int,
    mem: int,
    n: int,
    dir: int,
    size: int,
    circular: bool
) -> void {
    stop(stream)
    clear(stream)
    let cr = stream_cr(stream)
    reg_write(cr + 8, periph)
    reg_write(cr + 12, mem)
    reg_write(cr + 4, n)
    reg_write(cr + 20, 0)
    let pinc = if dir == DIR_M2M { 1 << 9 } else { 0 }
    let circ = if circular { 1 << 8 } else { 0 }
    dsb()
    reg_write(cr, dir << 6 | circ | pinc | 1 << 10 | size << 11 | size << 13 | 2 << 16 | 1)
}

#: Copy `n` words from `src` to `dst` by memory-to-memory DMA on `stream` and wait; false on a transfer error.
@compile
pub fn copy_words(stream: int, src: int, dst: int, n: int) -> bool {
    route(stream, 0)
    start(stream, src, dst, n, DIR_M2M, SIZE_WORD, false)
    loop {
        let f = flags(stream)
        if f & 0x08 != 0 { return false }
        if f & 0x20 != 0 { break }
    }
    clear(stream)
    return true
}

#: Items `stream` has still to move.
@compile
pub fn remaining(stream: int) -> int {
    return reg_read(stream_cr(stream) + 4) & 0xFFFF
}

#: True while `stream` is enabled and not complete.
@compile
pub fn busy(stream: int) -> bool {
    return reg_read(stream_cr(stream)) & 1 != 0 and flags(stream) & 0x20 == 0
}

#: Enable the transfer-complete interrupt of `stream`.
@compile
pub fn irq_on_complete(stream: int) -> void {
    let cr = stream_cr(stream)
    reg_write(cr, reg_read(cr) | 1 << 4)
}

#: NVIC number of `stream`'s interrupt.
@compile
pub fn irq_of(stream: int) -> int {
    return if stream == 7 { IRQ_STREAM7 } else { IRQ_STREAM0 + stream }
}
