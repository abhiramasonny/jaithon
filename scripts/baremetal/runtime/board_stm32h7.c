/* STM32H743 board: 64 MHz HSI core clock, USART3 on PD8/PD9 (the Nucleo-H743 and ST-LINK VCP pins). */
#include "rt.h"

#define RCC_AHB4ENR (*(volatile uint32_t *)0x580244E0u)
#define RCC_APB1LENR (*(volatile uint32_t *)0x580244E8u)
#define GPIOD_MODER (*(volatile uint32_t *)0x58020C00u)
#define GPIOD_AFRH (*(volatile uint32_t *)0x58020C24u)
#define USART3_CR1 (*(volatile uint32_t *)0x40004800u)
#define USART3_BRR (*(volatile uint32_t *)0x4000480Cu)
#define USART3_ISR (*(volatile uint32_t *)0x4000481Cu)
#define USART3_TDR (*(volatile uint32_t *)0x40004828u)

void bm_board_init(void)
{
    RCC_AHB4ENR |= 1u << 3;
    RCC_APB1LENR |= 1u << 18;
    (void)RCC_APB1LENR;
    GPIOD_MODER = (GPIOD_MODER & ~((3u << 16) | (3u << 18))) | (2u << 16) | (2u << 18);
    GPIOD_AFRH = (GPIOD_AFRH & ~0xFFu) | 0x77u;
    USART3_BRR = bm_core_hz() / 115200u;
    USART3_CR1 = (1u << 3) | 1u;
}

void bm_uart_putc(char c)
{
    while (!(USART3_ISR & (1u << 7))) {
    }
    USART3_TDR = (uint8_t)c;
}

uint32_t bm_board_hz(void)
{
    return 64000000u;
}

void bm_exit(int code)
{
    (void)code;
    for (;;) __asm volatile("wfi");
}
