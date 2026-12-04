/* STM32F767 board glue: HSI 16 MHz reset clock, raw USART3 output for the fault path, exit. The console
   is set up by jaistm32.console (USART3 on PD8/PD9, the Nucleo-F767ZI ST-LINK VCP pins). */
#include "rt.h"

#define USART3_ISR (*(volatile uint32_t *)0x4000481Cu)
#define USART3_TDR (*(volatile uint32_t *)0x40004828u)

void bm_uart_putc(char c)
{
    while (!(USART3_ISR & (1u << 7))) {
    }
    USART3_TDR = (uint8_t)c;
}

uint32_t bm_board_hz(void)
{
    return 16000000u;
}

void bm_exit(int code)
{
    (void)code;
    for (;;) __asm volatile("wfi");
}
