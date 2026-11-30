
`timescale 1ns / 1ps

//============================================================
// Module: program_counter
//
// Description:
// Stores the address of the instruction currently being
// executed by the RISC-V processor.
//
// The PC normally advances by 4 bytes because standard
// RV32I instructions are 32 bits (4 bytes) long.
//
// Branches and jumps can override the normal PC + 4 value.
//============================================================

module program_counter (

    input  logic        clk,
    input  logic        reset,

    // Enables the PC update.
    input  logic        enable,

    // Address of the next instruction.
    input  logic [31:0] next_pc,

    // Current instruction address.
    output logic [31:0] pc

);

    //========================================================
    // Program counter register
    //========================================================

    always_ff @(posedge clk) begin

        // Reset execution to the beginning of the program.
        if (reset) begin
            pc <= 32'h00000000;
        end

        // Update the PC when the CPU enables it.
        else if (enable) begin
            pc <= next_pc;
        end

    end

endmodule
