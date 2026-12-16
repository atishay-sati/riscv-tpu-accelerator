/* ============================================================
 * File: crt0.S
 *
 * Minimal RV32I startup routine for the custom Harvard CPU:
 *   1. Placed at PC = 0x00000000 (.text.start).
 *   2. Initializes stack pointer sp (x2) to 0x00001000
 *      (top of the 4 KiB CPU data_memory; bytes 0..783 hold
 *      the UART image buffer, leaving >3.2 KiB for stack).
 *   3. Calls main().
 *   4. Executes jal x0, halt (0x0000006F) when main() returns,
 *      which triggers program_done = 1 in rv32i_cpu.sv!
 * ============================================================ */

    .section .text.start, "ax", @progbits
    .globl _start
_start:
    lui  sp, 0x1              /* sp = 0x00001000 (4096, top of DMEM) */
    jal  ra, main             /* Call C main() */

    .globl _halt
_halt:
    jal  x0, _halt            /* 0x0000006F -> signals program_done! */
