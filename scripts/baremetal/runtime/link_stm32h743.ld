/* Linker script for STM32H743: code in 2 MB flash, data, bss and stack in the 128 KB DTCM. */
ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 2M
    RAM (rwx)  : ORIGIN = 0x20000000, LENGTH = 128K
    AXI (rwx)  : ORIGIN = 0x24000000, LENGTH = 512K
}

_estack = ORIGIN(RAM) + LENGTH(RAM);

SECTIONS
{
    .text : ALIGN(4)
    {
        KEEP(*(.isr_vector))
        *(.text*)
        *(.rodata*)
        . = ALIGN(4);
    } > FLASH

    _sidata = LOADADDR(.data);

    .data : ALIGN(8)
    {
        _sdata = .;
        *(.data*)
        . = ALIGN(8);
        _edata = .;
    } > RAM AT > FLASH

    .bss (NOLOAD) : ALIGN(8)
    {
        _sbss = .;
        *(.bss*)
        *(COMMON)
        . = ALIGN(8);
        _ebss = .;
    } > RAM AT > RAM


    _sibig = LOADADDR(.bm_bigdata);

    .bm_bigdata : ALIGN(8)
    {
        _sbigdata = .;
        *(.bm_bigdata*)
        . = ALIGN(8);
        _ebigdata = .;
    } > AXI AT > FLASH

    .bm_big (NOLOAD) : ALIGN(8)
    {
        _sbigbss = .;
        *(.bm_big*)
        . = ALIGN(8);
        _ebigbss = .;
    } > AXI

    /DISCARD/ : { *(.ARM.exidx*) *(.comment) }
}
