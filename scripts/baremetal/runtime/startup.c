/* Cortex-M7 startup: vector table, reset handler, .data and .bss init, FPU and cache enable. */
#include "rt.h"

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
extern uint32_t _sibig, _sbigdata, _ebigdata, _sbigbss, _ebigbss;

#define SCB_CPACR (*(volatile uint32_t *)0xE000ED88u)
#define SCB_CCR (*(volatile uint32_t *)0xE000ED14u)
#define SCB_CFSR (*(volatile uint32_t *)0xE000ED28u)
#define SCB_ICIALLU (*(volatile uint32_t *)0xE000EF50u)
#define SCB_DCISW (*(volatile uint32_t *)0xE000EF60u)
#define SCB_CSSELR (*(volatile uint32_t *)0xE000ED84u)
#define SCB_CCSIDR (*(volatile uint32_t *)0xE000ED80u)

void Reset_Handler(void);
void SysTick_Handler(void);
static void fault(void);
static void irq_entry(void);

typedef void (*Vector)(void);

void (*bm_irq_handlers[BM_NUM_IRQS])(void);

#define IRQ8 irq_entry, irq_entry, irq_entry, irq_entry, irq_entry, irq_entry, irq_entry, irq_entry
#define IRQ32 IRQ8, IRQ8, IRQ8, IRQ8

__attribute__((section(".isr_vector"), used)) const Vector vectors[16 + BM_NUM_IRQS] = {
    (Vector)&_estack, Reset_Handler, fault, fault, fault, fault, fault, 0,
    0,                0,             0,     fault, fault, 0,     fault, SysTick_Handler,
    IRQ32, IRQ32, IRQ32, IRQ32, IRQ32,
};

/* Every external interrupt lands here and runs the Jaithon handler `attach_interrupt` bound. */
static void irq_entry(void)
{
    uint32_t ipsr;
    __asm volatile("mrs %0, ipsr" : "=r"(ipsr));
    uint32_t n = (ipsr & 0x1ffu) - 16u;
    if (n < BM_NUM_IRQS && bm_irq_handlers[n]) {
        bm_irq_handlers[n]();
        return;
    }
    bm_puts("unhandled interrupt ");
    char buf[24];
    bm_fmt_int(buf, (int64_t)n);
    bm_puts(buf);
    bm_putnl();
    bm_exit(3);
}

static void fault(void)
{
    bm_puts("fault: CFSR=");
    char buf[24];
    bm_fmt_int(buf, (int64_t)SCB_CFSR);
    bm_puts(buf);
    bm_putnl();
    bm_exit(2);
}

static void enable_caches(void)
{
    __asm volatile("dsb\n isb" ::: "memory");
    SCB_ICIALLU = 0;
    __asm volatile("dsb\n isb" ::: "memory");
    SCB_CCR |= 1u << 17;
    SCB_CSSELR = 0;
    __asm volatile("dsb" ::: "memory");
    uint32_t ccsidr = SCB_CCSIDR;
    uint32_t sets = (ccsidr >> 13) & 0x7fffu;
    uint32_t ways = (ccsidr >> 3) & 0x3ffu;
    uint32_t sshift = (ccsidr & 7u) + 4u;
    uint32_t wshift = (uint32_t)__builtin_clz(ways | 1u) & 0x1fu;
    for (uint32_t s = 0;; s++) {
        uint32_t w = ways;
        for (;;) {
            SCB_DCISW = ((sets - s) << sshift) | (w << wshift);
            if (w-- == 0) break;
        }
        if (s == sets) break;
    }
    __asm volatile("dsb" ::: "memory");
    SCB_CCR |= 1u << 16;
    __asm volatile("dsb\n isb" ::: "memory");
}

void Reset_Handler(void)
{
    SCB_CPACR |= 0xFu << 20;
    __asm volatile("dsb\n isb" ::: "memory");
    for (uint32_t *src = &_sidata, *dst = &_sdata; dst < &_edata;) *dst++ = *src++;
    for (uint32_t *dst = &_sbss; dst < &_ebss;) *dst++ = 0;
    for (uint32_t *src = &_sibig, *dst = &_sbigdata; dst < &_ebigdata;) *dst++ = *src++;
    for (uint32_t *dst = &_sbigbss; dst < &_ebigbss;) *dst++ = 0;
    bm_board_init();
    enable_caches();
    bm_cycles_init();
    bm_systick_init();
    int status = bm_main();
    bm_exit(status);
}
