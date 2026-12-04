/* Runtime glue for compiled Jaithon: SysTick, the cycle counter, and raw text for the fault path
   (program output, number formatting and panics are Jaithon, in jaistm32.text). */
#include "rt.h"

#define SYST_CSR (*(volatile uint32_t *)0xE000E010u)
#define SYST_RVR (*(volatile uint32_t *)0xE000E014u)
#define SYST_CVR (*(volatile uint32_t *)0xE000E018u)
#define DEMCR (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT (*(volatile uint32_t *)0xE0001004u)
#define DWT_LAR (*(volatile uint32_t *)0xE0001FB0u)

static volatile uint32_t tick_count;
static uint32_t seen_ticks;
static int ticks_synced;
static uint32_t overrun_count;
static int dwt_alive;

void bm_puts(const char *s)
{
    while (*s != 0) bm_uart_putc(*s++);
}

void bm_putnl(void)
{
    bm_uart_putc('\n');
}

void SysTick_Handler(void)
{
    tick_count++;
}

static uint32_t core_hz;

uint32_t bm_core_hz(void)
{
    return core_hz ? core_hz : bm_board_hz();
}

void bm_set_core_hz(uint32_t hz)
{
    core_hz = hz;
    SYST_RVR = bm_core_hz() / 1000u - 1u;
    SYST_CVR = 0;
}

void bm_systick_init(void)
{
    SYST_RVR = bm_core_hz() / 1000u - 1u;
    SYST_CVR = 0;
    SYST_CSR = 7u;
}

void bm_wait_tick(void)
{
    if (!ticks_synced) {
        ticks_synced = 1;
        seen_ticks = tick_count;
    }
    uint32_t target = seen_ticks + 1u;
    while ((int32_t)(tick_count - target) < 0) __asm volatile("wfi");
    if (tick_count != target) overrun_count += tick_count - target;
    seen_ticks = tick_count;
}

int64_t bm_ticks(void)
{
    return tick_count;
}

int64_t bm_overruns(void)
{
    return overrun_count;
}

void bm_cycles_init(void)
{
    DEMCR |= 1u << 24;
    DWT_LAR = 0xC5ACCE55u;
    DWT_CTRL |= 1u;
    uint32_t a = DWT_CYCCNT;
    __asm volatile("nop\n nop\n nop\n nop\n" ::: "memory");
    dwt_alive = DWT_CYCCNT != a;
}

int64_t bm_cycles(void)
{
    if (dwt_alive) return DWT_CYCCNT;
    uint32_t reload = SYST_RVR + 1u;
    uint32_t t1 = tick_count;
    uint32_t cv = SYST_CVR;
    uint32_t t2 = tick_count;
    if (t1 != t2) cv = SYST_CVR;
    return (int64_t)(uint32_t)(t2 * reload + (reload - 1u - cv));
}

int bm_cycles_are_dwt(void)
{
    return dwt_alive;
}
