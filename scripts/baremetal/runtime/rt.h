/* Bare-metal Jaithon runtime interface shared by the startup, board and print code. */
#ifndef BM_RT_H
#define BM_RT_H
#include <stdint.h>

void bm_uart_putc(char c);
void bm_exit(int code) __attribute__((noreturn));
uint32_t bm_board_hz(void);
uint32_t bm_core_hz(void);
void bm_set_core_hz(uint32_t hz);

#define BM_NUM_IRQS 160
extern void (*bm_irq_handlers[BM_NUM_IRQS])(void);
extern void (*const bm_isr_table[])(void);

void bm_puts(const char *s);
void bm_putnl(void);
int bm_fmt_int(char *out, int64_t x);

void bm_systick_init(void);
void bm_wait_tick(void);
int64_t bm_ticks(void);
int64_t bm_cycles(void);
int64_t bm_overruns(void);
int bm_cycles_are_dwt(void);
void bm_cycles_init(void);

int bm_main(void);
#endif
