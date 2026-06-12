.section .text.startup
.global _start
.type _start, %function

_start:
    cpsid i
    ldr sp, =_stack_top
    bl main

hang:
    wfe
    b hang
