
`timescale 1ns / 1ps

//============================================================
// Module: immediate_generator
//
// Description:
// Extracts and sign-extends immediate values from 32-bit
// RISC-V instructions.
//
// Supported immediate formats:
//
//   I-type: Arithmetic immediates and loads
//   S-type: Store offsets
//   B-type: Conditional branch offsets
//   U-type: LUI and AUIPC
//   J-type: JAL offsets
//
// All immediate values are extended to 32 bits.
//
// The immediate output is combinational.
//============================================================

module immediate_generator (

    // Complete 32-bit instruction.
    input  logic [31:0] instruction,

    // Selects which immediate format to generate.
    input  logic [2:0]  immediate_type,

    // Generated 32-bit immediate value.
    output logic [31:0] immediate

);

    //========================================================
    // Immediate format encodings
    //
    // These encodings will be shared with the decoder.
    //========================================================

    localparam logic [2:0] IMM_I = 3'b000;
    localparam logic [2:0] IMM_S = 3'b001;
    localparam logic [2:0] IMM_B = 3'b010;
    localparam logic [2:0] IMM_U = 3'b011;
    localparam logic [2:0] IMM_J = 3'b100;

    //========================================================
    // Immediate generation logic
    //========================================================

    always_comb begin

        // Default immediate.
        immediate = 32'h00000000;

        case (immediate_type)

            //================================================
            // I-type immediate
            //
            // Instruction bits:
            //   [31:20] = 12-bit signed immediate
            //
            // Used by:
            //   ADDI, ANDI, ORI, XORI
            //   SLTI, SLTIU
            //   SLLI, SRLI, SRAI
            //   LB, LH, LW, LBU, LHU
            //================================================

            IMM_I: begin

                immediate = {
                    {20{instruction[31]}},
                    instruction[31:20]
                };

            end

            //================================================
            // S-type immediate
            //
            // Instruction bits:
            //   [31:25] = immediate[11:5]
            //   [11:7]  = immediate[4:0]
            //
            // Used by:
            //   SB, SH, SW
            //================================================

            IMM_S: begin

                immediate = {
                    {20{instruction[31]}},
                    instruction[31:25],
                    instruction[11:7]
                };

            end

            //================================================
            // B-type immediate
            //
            // Instruction bits:
            //   [31]    = immediate[12]
            //   [7]     = immediate[11]
            //   [30:25] = immediate[10:5]
            //   [11:8]  = immediate[4:1]
            //   [0]     = 0
            //
            // Used by:
            //   BEQ, BNE, BLT, BGE, BLTU, BGEU
            //
            // The lowest bit is always zero because branch
            // targets are at least two-byte aligned.
            //================================================

            IMM_B: begin

                immediate = {
                    {19{instruction[31]}},
                    instruction[31],
                    instruction[7],
                    instruction[30:25],
                    instruction[11:8],
                    1'b0
                };

            end

            //================================================
            // U-type immediate
            //
            // Instruction bits:
            //   [31:12] = immediate[31:12]
            //   [11:0]  = zero
            //
            // Used by:
            //   LUI, AUIPC
            //================================================

            IMM_U: begin

                immediate = {
                    instruction[31:12],
                    12'b000000000000
                };

            end

            //================================================
            // J-type immediate
            //
            // Instruction bits:
            //   [31]    = immediate[20]
            //   [19:12] = immediate[19:12]
            //   [20]    = immediate[11]
            //   [30:21] = immediate[10:1]
            //   [0]     = 0
            //
            // Used by:
            //   JAL
            //================================================

            IMM_J: begin

                immediate = {
                    {11{instruction[31]}},
                    instruction[31],
                    instruction[19:12],
                    instruction[20],
                    instruction[30:21],
                    1'b0
                };

            end

            //================================================
            // Unsupported immediate format
            //================================================

            default: begin
                immediate = 32'h00000000;
            end

        endcase

    end

endmodule
