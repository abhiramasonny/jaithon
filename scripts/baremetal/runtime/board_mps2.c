/* QEMU mps2-an500 (Cortex-M7) board glue: raw CMSDK UART0 output for the fault path, semihosting exit.
   The console is set up by jaistm32.console. */
#include "rt.h"

#define UART_DATA (*(volatile uint32_t *)0x40004000u)
#define UART_STATE (*(volatile uint32_t *)0x40004004u)

void bm_uart_putc(char c)
{
    while (UART_STATE & 1u) {
    }
    UART_DATA = (uint8_t)c;
}

uint32_t bm_board_hz(void)
{
    return 25000000u;
}

void bm_exit(int code)
{
    static uint32_t block[2];
    block[0] = 0x20026u;
    block[1] = (uint32_t)code;
    register uint32_t op __asm("r0") = 0x20;
    register uint32_t *arg __asm("r1") = block;
    __asm volatile("bkpt 0xAB" : "+r"(op) : "r"(arg) : "memory");
    for (;;) __asm volatile("wfi");
}
