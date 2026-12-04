/* Linker script for QEMU mps2-an500: code in SSRAM1 at 0, data in SSRAM2/3 at 0x20000000. */
ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx) : ORIGIN = 0x00000000, LENGTH = 4M
    RAM (rwx)  : ORIGIN = 0x20000000, LENGTH = 4M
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
    } > RAM AT > FLASH

    .bm_big (NOLOAD) : ALIGN(8)
    {
        _sbigbss = .;
        *(.bm_big*)
        . = ALIGN(8);
        _ebigbss = .;
    } > RAM

    /DISCARD/ : { *(.ARM.exidx*) *(.comment) }
}
