/* ============================================================
 * File: rv32i_tpu.ld
 *
 * Custom Linker Script for the Harvard RV32I TPU Controller CPU:
 *   - IMEM: 1024 words = 4096 bytes at 0x00000000..0x00000FFF
 *   - DMEM: 1024 words = 4096 bytes at 0x00000000..0x00000FFF
 *     * 0x00000000..0x0000030F : 784-byte UART pixel buffer
 *     * 0x00000310..0x00000FFF : .bss + downward-growing stack
 *
 * Note: Because instruction_memory is separate from data_memory
 * (pure Harvard architecture), data loads cannot read IMEM.
 * Compile with -fno-jump-tables and avoid initialized globals
 * so all constants live as immediates in .text.
 * ============================================================ */

OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    IMEM (rx)  : ORIGIN = 0x00000000, LENGTH = 4096
    DMEM (rw)  : ORIGIN = 0x00000310, LENGTH = 3312
}

SECTIONS
{
    .text 0x00000000 : ALIGN(4)
    {
        KEEP(*(.text.start))
        *(.text*)
        . = ALIGN(4);
    } > IMEM

    .rodata : ALIGN(4)
    {
        *(.rodata*)
        *(.srodata*)
    } > IMEM

    .data : ALIGN(4)
    {
        *(.data*)
        *(.sdata*)
    } > DMEM

    .bss (NOLOAD) : ALIGN(4)
    {
        *(.bss*)
        *(.sbss*)
        *(COMMON)
        . = ALIGN(4);
    } > DMEM

    /DISCARD/ :
    {
        *(.comment)
        *(.eh_frame*)
        *(.riscv.attributes)
    }
}

ASSERT(SIZEOF(.rodata) == 0, "ERROR: .rodata is non-empty! On Harvard RV32I, avoid const arrays/strings or pass -fno-jump-tables.")
ASSERT(SIZEOF(.data) == 0,   "ERROR: .data is non-empty! Avoid non-zero initialized global variables.")
