#: Timing intrinsics for bare-metal Jaithon. On the host they are stand-ins so a firmware program
#: also runs under `jaithon run`; `jaithon.tier.baremetal` replaces them with SysTick and DWT reads.
var _ticks: int = 0

#: Block until the next 1 kHz SysTick. On the host it only counts the call.
pub fn wait_tick() -> void { _ticks += 1 }

#: Milliseconds since boot (SysTick count). On the host, the number of `wait_tick` calls.
pub fn ticks() -> int { return _ticks }

#: The core cycle counter (DWT CYCCNT, 32 bits, wraps). Zero on the host.
pub fn cycles() -> int { return 0 }

#: SysTick periods a `wait_tick` found already past, that is, deadlines the loop missed. Zero on the host.
pub fn overruns() -> int { return 0 }

#: Bind `handler` to external interrupt `irq` (its NVIC number). The handler is a function of the
#: firmware file whose parameters name lists declared in `main`; it runs with those lists. On the
#: host nothing is bound. Enabling the interrupt in the NVIC is the driver's job.
pub fn attach_interrupt(irq: int, handler: any) -> void { return }
