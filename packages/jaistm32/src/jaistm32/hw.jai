#: Cortex-M7 register runtime: the only primitives the drivers build on. On bare metal each is one
#: volatile access or instruction (`jaithon.tier.baremetal` swaps the bodies); on the host they are inert.

#: Read the 32-bit register at `addr`.
@compile
@intrinsic
pub fn reg_read(addr: int) -> int {
    return 0
}

#: Write the low 32 bits of `value` to the register at `addr`.
@compile
@intrinsic
pub fn reg_write(addr: int, value: int) -> void {
    return
}

#: Read the 16-bit register at `addr`.
@compile
@intrinsic
pub fn reg_read16(addr: int) -> int {
    return 0
}

#: Write the low 16 bits of `value` to the register at `addr`.
@compile
@intrinsic
pub fn reg_write16(addr: int, value: int) -> void {
    return
}

#: Read the byte at `addr`.
@compile
@intrinsic
pub fn reg_read8(addr: int) -> int {
    return 0
}

#: Write the low 8 bits of `value` to `addr`.
@compile
@intrinsic
pub fn reg_write8(addr: int, value: int) -> void {
    return
}

#: Data synchronization barrier.
@compile
@intrinsic
pub fn dsb() -> void {
    return
}

#: Instruction synchronization barrier.
@compile
@intrinsic
pub fn isb() -> void {
    return
}

#: Sleep until the next interrupt.
@compile
@intrinsic
pub fn wfi() -> void {
    return
}

#: Mask interrupts; returns the previous PRIMASK for `irq_restore`.
@compile
@intrinsic
pub fn irq_off() -> int {
    return 0
}

#: Unmask interrupts if `mask` (from `irq_off`) says they were on.
@compile
@intrinsic
pub fn irq_restore(mask: int) -> void {
    return
}

#: `buf[i]` read from memory every time: for slots an interrupt handler writes.
@compile
@intrinsic
pub fn shared_load(buf: list[int], i: int) -> int {
    return buf[i]
}

#: `buf[i] = v` written through to memory: for slots an interrupt handler reads.
@compile
@intrinsic
pub fn shared_store(buf: list[int], i: int, v: int) -> void {
    buf[i] = v
}

#: The core clock in Hz the runtime assumes for SysTick.
@compile
@intrinsic
pub fn core_hz() -> int {
    return 480000000
}

#: Tell the runtime the core clock changed to `hz`; SysTick is reloaded for 1 kHz.
@compile
@intrinsic
pub fn set_core_hz(hz: int) -> void {
    return
}

#: Set the bits of `mask` in the register at `addr`.
@compile
pub fn reg_set(addr: int, mask: int) -> void {
    reg_write(addr, reg_read(addr) | mask)
}

#: Clear the bits of `mask` in the register at `addr`.
@compile
pub fn reg_clear(addr: int, mask: int) -> void {
    reg_write(addr, reg_read(addr) & ~mask)
}

#: Replace the bits of `mask` in the register at `addr` with those of `value`.
@compile
pub fn reg_modify(addr: int, mask: int, value: int) -> void {
    reg_write(addr, reg_read(addr) & ~mask | value & mask)
}

#: Spin until `reg & mask == want`, at most `limit` reads; true when it matched.
@compile
pub fn wait_bits(addr: int, mask: int, want: int, limit: int) -> bool {
    for _k in 0..limit {
        if reg_read(addr) & mask == want { return true }
    }
    return false
}

#: Which board the firmware was built for (`console.BOARD_*`); 0 on the host.
@compile
@intrinsic
pub fn board_id() -> int {
    return 0
}

#: Character `k` of string `id` in the firmware's string table (0 past its end); 0 on the host.
@compile
@intrinsic
pub fn str_char(id: int, k: int) -> int {
    return 0
}
