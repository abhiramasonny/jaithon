/* Runtime services for compiled Jaithon: print, SysTick, cycle counter and the panic handler. */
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

void bm_putint(int64_t x)
{
    char buf[24];
    bm_fmt_int(buf, x);
    bm_puts(buf);
}

void bm_putf(double x, int64_t digits)
{
    char buf[400];
    bm_fmt_fixed(buf, x, (int)digits);
    bm_puts(buf);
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

static void say(const char *what, int64_t a, int64_t b, int nargs)
{
    bm_puts("panic: ");
    bm_puts(what);
    if (nargs > 0) bm_putint(a);
    if (nargs > 1) {
        bm_puts(" out of range for length ");
        bm_putint(b);
    }
    bm_putnl();
}

void bm_panic(const char *what)
{
    bm_puts("panic: ");
    bm_puts(what);
    bm_putnl();
    bm_exit(1);
}

void bm_panic_status(int64_t status, const int64_t *out)
{
    static const char *const ops[] = {"+", "-", "*", "//", "-", "**"};
    union {
        uint64_t u;
        double d;
    } d0 = {0};
    d0.u = (uint64_t)out[8];
    switch (status) {
    case 1: bm_panic("tier entry guard failed");
    case 2: say("IndexError: list index ", out[0], out[1], 2); break;
    case 3:
        if (out[0] == 4) {
            bm_panic("OverflowError: integer overflow in unary '-'");
        } else if (out[0] == 6 || out[0] == 7) {
            bm_panic("OverflowError: abs(INT_MIN) is 2**63, too large for an int");
        } else {
            bm_puts("panic: OverflowError: integer overflow in '");
            bm_puts(ops[out[0] < 6 ? out[0] : 0]);
            bm_puts("'; use '");
            bm_puts(ops[out[0] < 6 ? out[0] : 0]);
            bm_puts("%' to wrap");
            bm_putnl();
        }
        break;
    case 4: bm_panic("DivisionByZeroError: integer division by zero");
    case 5: bm_panic("DivisionByZeroError: float division by zero");
    case 8: bm_panic("DivisionByZeroError: division by zero");
    case 9: bm_panic("ValueError: negative shift count");
    case 10: bm_panic("TypeError: ordered comparison with NaN");
    case 6:
        bm_puts("panic: ValueError: sqrt is undefined for a negative argument, got ");
        bm_putf(d0.d, 6);
        bm_putnl();
        break;
    case 7:
        bm_puts("panic: ValueError: int() of a float outside the int range: ");
        bm_putf(d0.d, 6);
        bm_putnl();
        break;
    default:
        bm_puts("panic: runtime error, status ");
        bm_putint(status);
        bm_putnl();
    }
    bm_exit(1);
}
