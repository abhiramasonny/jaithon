#: STM32H7 USART: 8N1 setup, polled transmit, interrupt-driven receive into a ring list, and DMA transmit.
#: A ring is a `list[int]`: slot 0 the head (the handler writes it), 1 the tail (the reader), 2 the
#: count of bytes dropped on a full ring or a hardware overrun, then the bytes.
from .hw import reg_read, reg_write, reg_set, shared_load, shared_store
import .dma as dma

pub const USART1: int = 0x40011000
pub const USART2: int = 0x40004400
pub const USART3: int = 0x40004800

pub const CR1: int = 0x00
pub const CR3: int = 0x08
pub const BRR: int = 0x0C
pub const ISR: int = 0x1C
pub const ICR: int = 0x20
pub const RDR: int = 0x24
pub const TDR: int = 0x28

pub const RXNE: int = 1 << 5
pub const TC: int = 1 << 6
pub const TXE: int = 1 << 7
pub const ORE: int = 1 << 3

pub const RING_HEAD: int = 0
pub const RING_TAIL: int = 1
pub const RING_DROPPED: int = 2
pub const RING_DATA: int = 3

#: Enable transmit and receive at `baud` from kernel clock `clock_hz`, optionally with the RXNE interrupt.
@compile
pub fn init(base: int, clock_hz: int, baud: int, rx_irq: bool) -> void {
    reg_write(base + CR1, 0)
    reg_write(base + BRR, (clock_hz + baud // 2) // baud)
    reg_write(base + CR1, 1 | 1 << 2 | 1 << 3 | (if rx_irq { 1 << 5 } else { 0 }))
}

#: Send one byte, waiting for room.
@compile
pub fn putc(base: int, c: int) -> void {
    while reg_read(base + ISR) & TXE == 0 { }
    reg_write(base + TDR, c & 0xFF)
}

#: Wait until the last byte has left the shift register.
@compile
pub fn flush(base: int) -> void {
    while reg_read(base + ISR) & TC == 0 { }
}

#: The next received byte, or -1 when none is waiting (polled receive).
@compile
pub fn getc(base: int) -> int {
    let s = reg_read(base + ISR)
    if s & ORE != 0 { reg_write(base + ICR, ORE) }
    if s & RXNE == 0 { return -1 }
    return reg_read(base + RDR) & 0xFF
}

#: The receive interrupt body: move every waiting byte of `base` into `ring`.
@compile
pub fn on_rx_irq(base: int, ring: list[int]) -> void {
    let size = ring.len() - RING_DATA
    var head = ring[RING_HEAD]
    loop {
        let s = reg_read(base + ISR)
        if s & ORE != 0 {
            reg_write(base + ICR, ORE)
            ring[RING_DROPPED] = ring[RING_DROPPED] + 1
        }
        if s & RXNE == 0 { break }
        let c = reg_read(base + RDR) & 0xFF
        let next = (head + 1) % size
        if next == ring[RING_TAIL] {
            ring[RING_DROPPED] = ring[RING_DROPPED] + 1
        } else {
            ring[RING_DATA + head] = c
            head = next
        }
    }
    ring[RING_HEAD] = head
}

#: Bytes waiting in `ring`.
@compile
pub fn available(ring: list[int]) -> int {
    let size = ring.len() - RING_DATA
    return (shared_load(ring, RING_HEAD) - ring[RING_TAIL] + size) % size
}

#: The next byte of `ring`, or -1 when it is empty.
@compile
pub fn ring_get(ring: list[int]) -> int {
    let tail = ring[RING_TAIL]
    if tail == shared_load(ring, RING_HEAD) { return -1 }
    let c = shared_load(ring, RING_DATA + tail)
    shared_store(ring, RING_TAIL, (tail + 1) % (ring.len() - RING_DATA))
    return c
}

#: Route DMA1 stream `stream` to the transmitter of `base` (DMAMUX request `request`) and turn on DMAT.
@compile
pub fn dma_tx_init(base: int, stream: int, request: int) -> void {
    dma.route(stream, request)
    reg_set(base + CR3, 1 << 7)
}

#: Start sending the `n` bytes at `addr` through DMA1 `stream`; returns at once.
@compile
pub fn dma_send(base: int, stream: int, addr: int, n: int) -> void {
    reg_write(base + ICR, TC)
    dma.start(stream, base + TDR, addr, n, 1, 0, false)
}

#: True when the previous `dma_send` on `stream` finished and the line is idle.
@compile
pub fn dma_done(base: int, stream: int) -> bool {
    return not dma.busy(stream) and reg_read(base + ISR) & TC != 0
}
