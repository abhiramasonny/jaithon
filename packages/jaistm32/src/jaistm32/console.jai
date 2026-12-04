#: The firmware console: UART setup and character output for the board the firmware was built for
#: (`board_id`: 1 STM32H743 USART3 on PD8/PD9, 2 QEMU mps2-an500 CMSDK UART0).
from .hw import reg_read, reg_write, reg_modify, board_id, core_hz

pub const BOARD_H743: int = 1
pub const BOARD_MPS2: int = 2

const _RCC_AHB4ENR: int = 0x580244E0
const _RCC_APB1LENR: int = 0x580244E8
const _GPIOD: int = 0x58020C00
const _USART3: int = 0x40004800
const _CMSDK_UART0: int = 0x40004000

#: Bring up the console UART at 115200 baud from the current core clock (H743: HSI 64 MHz until
#: `rcc.clock_480`, after which `usart.init` reprograms it from PCLK).
@compile
pub fn init() -> void {
    let board = board_id()
    if board == BOARD_H743 {
        reg_write(_RCC_AHB4ENR, reg_read(_RCC_AHB4ENR) | 1 << 3)
        reg_write(_RCC_APB1LENR, reg_read(_RCC_APB1LENR) | 1 << 18)
        let _back = reg_read(_RCC_APB1LENR)
        reg_modify(_GPIOD, 3 << 16 | 3 << 18, 2 << 16 | 2 << 18)
        reg_modify(_GPIOD + 0x24, 0xFF, 0x77)
        reg_write(_USART3 + 0x0C, core_hz() // 115200)
        reg_write(_USART3, 1 << 3 | 1)
    } elif board == BOARD_MPS2 {
        reg_write(_CMSDK_UART0 + 0x10, 16)
        reg_write(_CMSDK_UART0 + 0x08, 1)
    }
}

#: Send one character, waiting for room.
@compile
pub fn putc(c: int) -> void {
    let board = board_id()
    if board == BOARD_H743 {
        while reg_read(_USART3 + 0x1C) & 1 << 7 == 0 { }
        reg_write(_USART3 + 0x28, c & 0xFF)
    } elif board == BOARD_MPS2 {
        while reg_read(_CMSDK_UART0 + 0x04) & 1 != 0 { }
        reg_write(_CMSDK_UART0, c & 0xFF)
    }
}
