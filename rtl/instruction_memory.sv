
`timescale 1ns / 1ps

//============================================================
// Module: instruction_memory
//
// Description:
// Stores the machine-code instructions executed by the CPU.
//
// Features:
//   - 32-bit instructions
//   - Word-addressed memory
//   - Synchronous read
//   - Optional initialization using a .mem file
//   - Suitable for FPGA block RAM inference
//
// Addressing:
//   PC = 0x00000000 -> instruction_memory[0]
//   PC = 0x00000004 -> instruction_memory[1]
//   PC = 0x00000008 -> instruction_memory[2]
//
//============================================================

module instruction_memory #(

    // Number of 32-bit instructions that can be stored.
    parameter integer DEPTH = 1024,

    // Initialization file containing machine-code instructions.
    parameter MEM_FILE = "programs/program.mem"

) (

    input  logic        clk,

    // Byte address supplied by the program counter.
    input  logic [31:0] address,

    // Enables an instruction memory read.
    input  logic        read_enable,

    // Returned 32-bit instruction.
    output logic [31:0] instruction

);

    //========================================================
    // Instruction storage
    //========================================================

    logic [31:0] memory [0:DEPTH-1];

    // Word address.
    // Instructions are 4 bytes, so the lowest 2 address
    // bits are not needed.
    logic [31:0] word_address;

    assign word_address = address >> 2;

    //========================================================
    // Initialize instruction memory
    //========================================================

    integer i;

    initial begin

        // Initialize all entries to NOP.
        // RISC-V NOP = ADDI x0, x0, 0
        for (i = 0; i < DEPTH; i = i + 1) begin
            memory[i] = 32'h00000013;
        end

        // Load the actual program if a file is supplied.
        if (MEM_FILE != "") begin
            $readmemh(MEM_FILE, memory);
        end

    end

    //========================================================
    // Synchronous instruction read
    //========================================================

    always_ff @(posedge clk) begin

        if (read_enable) begin

            if (word_address < DEPTH) begin
                instruction <= memory[word_address];
            end

            else begin
                instruction <= 32'h00000013;
            end

        end

    end

endmodule
