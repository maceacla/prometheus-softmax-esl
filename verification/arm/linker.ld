ENTRY(_start)

MEMORY
{
    OCM (rwx) : ORIGIN = 0x00000000, LENGTH = 0x0001F000
}

SECTIONS
{
    .text : {
        KEEP(*(.text.startup))
        *(.text*)
        *(.rodata*)
    } > OCM

    .data : {
        *(.data*)
    } > OCM

    .bss : {
        __bss_start__ = .;
        *(.bss*)
        *(COMMON)
        __bss_end__ = .;
    } > OCM

    . = ALIGN(8);
    _stack_top = ORIGIN(OCM) + LENGTH(OCM);
}
