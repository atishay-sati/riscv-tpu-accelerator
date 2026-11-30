
`timescale 1ns / 1ps

//============================================================
// Module: alu
//
// Description:
// 32-bit arithmetic logic unit for the custom RISC-V CPU.
//
// Supported operations:
//
// Arithmetic:
//   ADD, SUB
//
// Logical:
//   AND, OR, XOR
//
// Shifts:
//   SLL, SRL, SRA
//
// Comparisons:
//   SLT, SLTU
//
// Outputs:
//   result             - Main ALU result
//   equal              - A == B
//   less_than          - Signed A < B
//   less_than_unsigned - Unsigned A < B
//
//============================================================

module alu (

    //========================================================
    // Inputs
    //========================================================

    input  logic [31:0] a,
    input  logic [31:0] b,

    // ALU operation selected by instruction_decoder.
    input  logic [3:0] alu_control,

    //========================================================
    // Outputs
    //========================================================

    output logic [31:0] result,

    // Comparison flags for branch instructions.
    output logic        equal,
    output logic        less_than,
    output logic        less_than_unsigned

);

    //========================================================
    // ALU operation definitions
    //
    // These encodings must match instruction_decoder.sv.
    //========================================================

    localparam logic [3:0] ALU_ADD  = 4'b0000;
    localparam logic [3:0] ALU_SUB  = 4'b0001;
    localparam logic [3:0] ALU_AND  = 4'b0010;
    localparam logic [3:0] ALU_OR   = 4'b0011;
    localparam logic [3:0] ALU_XOR  = 4'b0100;
    localparam logic [3:0] ALU_SLL  = 4'b0101;
    localparam logic [3:0] ALU_SRL  = 4'b0110;
    localparam logic [3:0] ALU_SRA  = 4'b0111;
    localparam logic [3:0] ALU_SLT  = 4'b1000;
    localparam logic [3:0] ALU_SLTU = 4'b1001;

    //========================================================
    // Comparison flags
    //========================================================

    always_comb begin

        // Equality comparison.
        equal = (a == b);

        // Signed comparison.
        less_than = ($signed(a) < $signed(b));

        // Unsigned comparison.
        less_than_unsigned = (a < b);

    end

    //========================================================
    // Main ALU operation
    //========================================================

    always_comb begin

        // Default result.
        result = 32'b0;

        case (alu_control)

            //================================================
            // ADD
            //================================================

            ALU_ADD: begin
                result = a + b;
            end

            //================================================
            // SUB
            //================================================

            ALU_SUB: begin
                result = a - b;
            end

            //================================================
            // AND
            //================================================

            ALU_AND: begin
                result = a & b;
            end

            //================================================
            // OR
            //================================================

            ALU_OR: begin
                result = a | b;
            end

            //================================================
            // XOR
            //================================================

            ALU_XOR: begin
                result = a ^ b;
            end

            //================================================
            // SLL
            //
            // Shift left logically.
            // Lower 5 bits of B select shift amount.
            //================================================

            ALU_SLL: begin
                result = a << b[4:0];
            end

            //================================================
            // SRL
            //
            // Shift right logically.
            // Vacated bits are filled with zeros.
            //================================================

            ALU_SRL: begin
                result = a >> b[4:0];
            end

            //================================================
            // SRA
            //
            // Shift right arithmetically.
            // Vacated bits copy the sign bit.
            //================================================

            ALU_SRA: begin
                result = $signed(a) >>> b[4:0];
            end

            //================================================
            // SLT
            //
            // Signed comparison.
            // Result is 1 when A < B.
            //================================================

            ALU_SLT: begin
                result = {31'b0, less_than};
            end

            //================================================
            // SLTU
            //
            // Unsigned comparison.
            // Result is 1 when A < B.
            //================================================

            ALU_SLTU: begin
                result = {31'b0, less_than_unsigned};
            end

            //================================================
            // Unsupported ALU control
            //================================================

            default: begin
                result = 32'b0;
            end

        endcase

    end

endmodule
