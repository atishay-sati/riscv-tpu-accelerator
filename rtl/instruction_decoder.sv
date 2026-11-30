
`timescale 1ns / 1ps

//============================================================
// Module: instruction_decoder
//
// Description:
// Decodes a 32-bit RV32I instruction into the control signals
// needed by the CPU datapath.
//
// Supported instruction groups:
//
//   R-type:
//     ADD, SUB, AND, OR, XOR
//     SLL, SRL, SRA
//     SLT, SLTU
//
//   I-type:
//     ADDI, ANDI, ORI, XORI
//     SLLI, SRLI, SRAI
//     SLTI, SLTIU
//
//   Loads:
//     LB, LH, LW, LBU, LHU
//
//   Stores:
//     SB, SH, SW
//
//   Branches:
//     BEQ, BNE, BLT, BGE, BLTU, BGEU
//
//   Jumps:
//     JAL, JALR
//
//   Upper immediate:
//     LUI, AUIPC
//
// Unsupported instructions are marked invalid.
//============================================================

module instruction_decoder (

    //========================================================
    // Instruction input
    //========================================================

    input  logic [31:0] instruction,

    //========================================================
    // Register addresses
    //========================================================

    output logic [4:0] rs1,
    output logic [4:0] rs2,
    output logic [4:0] rd,

    //========================================================
    // Immediate generator control
    //
    // 000 = I-type
    // 001 = S-type
    // 010 = B-type
    // 011 = U-type
    // 100 = J-type
    //========================================================

    output logic [2:0] immediate_type,

    //========================================================
    // ALU control
    //
    // 0000 = ADD
    // 0001 = SUB
    // 0010 = AND
    // 0011 = OR
    // 0100 = XOR
    // 0101 = SLL
    // 0110 = SRL
    // 0111 = SRA
    // 1000 = SLT
    // 1001 = SLTU
    //========================================================

    output logic [3:0] alu_control,

    // Selects the second ALU operand:
    //   0 = register_data_b
    //   1 = immediate
    output logic operand_b_select,

    //========================================================
    // Branch control
    //
    // 000 = No branch
    // 001 = BEQ
    // 010 = BNE
    // 011 = BLT
    // 100 = BGE
    // 101 = BLTU
    // 110 = BGEU
    //========================================================

    output logic [2:0] branch_type,

    //========================================================
    // Jump control
    //
    // 00 = No jump
    // 01 = JAL
    // 10 = JALR
    //========================================================

    output logic [1:0] jump_type,

    //========================================================
    // Memory control
    //========================================================

    output logic memory_read,
    output logic memory_write,

    // Memory size:
    //   00 = Byte
    //   01 = Halfword
    //   10 = Word
    output logic [1:0] memory_size,

    // 1 = Unsigned load
    // 0 = Signed load
    output logic load_unsigned,

    //========================================================
    // Register writeback control
    //========================================================

    output logic register_write,

    // Result selection:
    //   000 = ALU result
    //   001 = Memory read data
    //   010 = PC + 4
    //   011 = Immediate
    output logic [2:0] result_select,

    //========================================================
    // Instruction validity
    //========================================================

    output logic instruction_valid

);

    //========================================================
    // Opcode definitions
    //========================================================

    localparam logic [6:0] OP_REG    = 7'b0110011;
    localparam logic [6:0] OP_IMM    = 7'b0010011;
    localparam logic [6:0] OP_LOAD   = 7'b0000011;
    localparam logic [6:0] OP_STORE  = 7'b0100011;
    localparam logic [6:0] OP_BRANCH = 7'b1100011;
    localparam logic [6:0] OP_JAL    = 7'b1101111;
    localparam logic [6:0] OP_JALR   = 7'b1100111;
    localparam logic [6:0] OP_LUI    = 7'b0110111;
    localparam logic [6:0] OP_AUIPC  = 7'b0010111;

    //========================================================
    // Immediate type definitions
    //========================================================

    localparam logic [2:0] IMM_I = 3'b000;
    localparam logic [2:0] IMM_S = 3'b001;
    localparam logic [2:0] IMM_B = 3'b010;
    localparam logic [2:0] IMM_U = 3'b011;
    localparam logic [2:0] IMM_J = 3'b100;

    //========================================================
    // ALU operation definitions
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
    // Branch type definitions
    //========================================================

    localparam logic [2:0] BR_NONE = 3'b000;
    localparam logic [2:0] BR_EQ   = 3'b001;
    localparam logic [2:0] BR_NE   = 3'b010;
    localparam logic [2:0] BR_LT   = 3'b011;
    localparam logic [2:0] BR_GE   = 3'b100;
    localparam logic [2:0] BR_LTU  = 3'b101;
    localparam logic [2:0] BR_GEU  = 3'b110;

    //========================================================
    // Jump type definitions
    //========================================================

    localparam logic [1:0] JUMP_NONE = 2'b00;
    localparam logic [1:0] JUMP_JAL = 2'b01;
    localparam logic [1:0] JUMP_JALR = 2'b10;

    //========================================================
    // Writeback result selection definitions
    //========================================================

    localparam logic [2:0] RESULT_ALU  = 3'b000;
    localparam logic [2:0] RESULT_MEM  = 3'b001;
    localparam logic [2:0] RESULT_PC4  = 3'b010;
    localparam logic [2:0] RESULT_IMM  = 3'b011;

    //========================================================
    // Instruction fields
    //========================================================

    logic [6:0] opcode;
    logic [2:0] funct3;
    logic [6:0] funct7;

    // Extract fields directly from the instruction.
    assign opcode = instruction[6:0];
    assign rd     = instruction[11:7];
    assign funct3 = instruction[14:12];
    assign rs1    = instruction[19:15];
    assign rs2    = instruction[24:20];
    assign funct7 = instruction[31:25];

    //========================================================
    // Main decode logic
    //========================================================

    always_comb begin

        //====================================================
        // Default control signals
        //
        // Defaults describe an invalid instruction that does
        // not write registers or modify memory.
        //====================================================

        immediate_type  = IMM_I;

        alu_control     = ALU_ADD;
        operand_b_select = 1'b0;

        branch_type     = BR_NONE;
        jump_type       = JUMP_NONE;

        memory_read     = 1'b0;
        memory_write    = 1'b0;
        memory_size     = 2'b10;
        load_unsigned   = 1'b0;

        register_write  = 1'b0;
        result_select   = RESULT_ALU;

        instruction_valid = 1'b0;

        //====================================================
        // Decode opcode
        //====================================================

        case (opcode)

            //================================================
            // R-TYPE INSTRUCTIONS
            //
            // ADD, SUB, AND, OR, XOR
            // SLL, SRL, SRA
            // SLT, SLTU
            //================================================

            OP_REG: begin

                case (funct3)

                    3'b000: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_ADD;
                            instruction_valid = 1'b1;
                        end
                        else if (funct7 == 7'b0100000) begin
                            alu_control = ALU_SUB;
                            instruction_valid = 1'b1;
                        end
                    end

                    3'b001: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_SLL;
                            instruction_valid = 1'b1;
                        end
                    end

                    3'b010: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_SLT;
                            instruction_valid = 1'b1;
                        end
                    end

                    3'b011: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_SLTU;
                            instruction_valid = 1'b1;
                        end
                    end

                    3'b100: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_XOR;
                            instruction_valid = 1'b1;
                        end
                    end

                    3'b101: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_SRL;
                            instruction_valid = 1'b1;
                        end
                        else if (funct7 == 7'b0100000) begin
                            alu_control = ALU_SRA;
                            instruction_valid = 1'b1;
                        end
                    end

                    3'b110: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_OR;
                            instruction_valid = 1'b1;
                        end
                    end

                    3'b111: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_AND;
                            instruction_valid = 1'b1;
                        end
                    end

                    default: begin
                        instruction_valid = 1'b0;
                    end

                endcase

                register_write = instruction_valid;
                result_select  = RESULT_ALU;

            end

            //================================================
            // I-TYPE ARITHMETIC AND LOGICAL INSTRUCTIONS
            //
            // ADDI, ANDI, ORI, XORI
            // SLLI, SRLI, SRAI
            // SLTI, SLTIU
            //================================================

            OP_IMM: begin

                immediate_type   = IMM_I;
                operand_b_select = 1'b1;

                case (funct3)

                    3'b000: begin
                        alu_control = ALU_ADD;
                        instruction_valid = 1'b1;
                    end

                    3'b010: begin
                        alu_control = ALU_SLT;
                        instruction_valid = 1'b1;
                    end

                    3'b011: begin
                        alu_control = ALU_SLTU;
                        instruction_valid = 1'b1;
                    end

                    3'b100: begin
                        alu_control = ALU_XOR;
                        instruction_valid = 1'b1;
                    end

                    3'b110: begin
                        alu_control = ALU_OR;
                        instruction_valid = 1'b1;
                    end

                    3'b111: begin
                        alu_control = ALU_AND;
                        instruction_valid = 1'b1;
                    end

                    // SLLI
                    3'b001: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_SLL;
                            instruction_valid = 1'b1;
                        end
                    end

                    // SRLI and SRAI
                    3'b101: begin
                        if (funct7 == 7'b0000000) begin
                            alu_control = ALU_SRL;
                            instruction_valid = 1'b1;
                        end
                        else if (funct7 == 7'b0100000) begin
                            alu_control = ALU_SRA;
                            instruction_valid = 1'b1;
                        end
                    end

                    default: begin
                        instruction_valid = 1'b0;
                    end

                endcase

                register_write = instruction_valid;
                result_select  = RESULT_ALU;

            end

            //================================================
            // LOAD INSTRUCTIONS
            //
            // LB, LH, LW, LBU, LHU
            //================================================

            OP_LOAD: begin

                immediate_type   = IMM_I;
                operand_b_select = 1'b1;

                alu_control = ALU_ADD;

                memory_read  = 1'b1;
                memory_write = 1'b0;

                result_select = RESULT_MEM;

                case (funct3)

                    // LB: signed byte
                    3'b000: begin
                        memory_size   = 2'b00;
                        load_unsigned = 1'b0;
                        instruction_valid = 1'b1;
                    end

                    // LH: signed halfword
                    3'b001: begin
                        memory_size   = 2'b01;
                        load_unsigned = 1'b0;
                        instruction_valid = 1'b1;
                    end

                    // LW: full word
                    3'b010: begin
                        memory_size   = 2'b10;
                        load_unsigned = 1'b0;
                        instruction_valid = 1'b1;
                    end

                    // LBU: unsigned byte
                    3'b100: begin
                        memory_size   = 2'b00;
                        load_unsigned = 1'b1;
                        instruction_valid = 1'b1;
                    end

                    // LHU: unsigned halfword
                    3'b101: begin
                        memory_size   = 2'b01;
                        load_unsigned = 1'b1;
                        instruction_valid = 1'b1;
                    end

                    default: begin
                        instruction_valid = 1'b0;
                    end

                endcase

                register_write = instruction_valid;

            end

            //================================================
            // STORE INSTRUCTIONS
            //
            // SB, SH, SW
            //================================================

            OP_STORE: begin

                immediate_type   = IMM_S;
                operand_b_select = 1'b1;

                alu_control = ALU_ADD;

                memory_read  = 1'b0;
                memory_write = 1'b1;

                register_write = 1'b0;

                result_select = RESULT_ALU;

                case (funct3)

                    // SB: store byte
                    3'b000: begin
                        memory_size = 2'b00;
                        instruction_valid = 1'b1;
                    end

                    // SH: store halfword
                    3'b001: begin
                        memory_size = 2'b01;
                        instruction_valid = 1'b1;
                    end

                    // SW: store word
                    3'b010: begin
                        memory_size = 2'b10;
                        instruction_valid = 1'b1;
                    end

                    default: begin
                        instruction_valid = 1'b0;
                    end

                endcase

            end

            //================================================
            // CONDITIONAL BRANCH INSTRUCTIONS
            //
            // BEQ, BNE, BLT, BGE, BLTU, BGEU
            //================================================

            OP_BRANCH: begin

                immediate_type   = IMM_B;
                operand_b_select = 1'b0;

                alu_control = ALU_SUB;

                register_write = 1'b0;
                memory_read    = 1'b0;
                memory_write   = 1'b0;

                case (funct3)

                    // BEQ
                    3'b000: begin
                        branch_type = BR_EQ;
                        instruction_valid = 1'b1;
                    end

                    // BNE
                    3'b001: begin
                        branch_type = BR_NE;
                        instruction_valid = 1'b1;
                    end

                    // BLT
                    3'b100: begin
                        branch_type = BR_LT;
                        instruction_valid = 1'b1;
                    end

                    // BGE
                    3'b101: begin
                        branch_type = BR_GE;
                        instruction_valid = 1'b1;
                    end

                    // BLTU
                    3'b110: begin
                        branch_type = BR_LTU;
                        instruction_valid = 1'b1;
                    end

                    // BGEU
                    3'b111: begin
                        branch_type = BR_GEU;
                        instruction_valid = 1'b1;
                    end

                    default: begin
                        branch_type = BR_NONE;
                        instruction_valid = 1'b0;
                    end

                endcase

            end

            //================================================
            // JAL
            //
            // rd = PC + 4
            // PC = PC + J-immediate
            //================================================

            OP_JAL: begin

                immediate_type = IMM_J;

                jump_type = JUMP_JAL;

                register_write = 1'b1;
                result_select  = RESULT_PC4;

                instruction_valid = 1'b1;

            end

            //================================================
            // JALR
            //
            // rd = PC + 4
            // PC = (rs1 + I-immediate) & ~1
            //================================================

            OP_JALR: begin

                immediate_type   = IMM_I;
                operand_b_select = 1'b1;

                alu_control = ALU_ADD;

                jump_type = JUMP_JALR;

                register_write = 1'b1;
                result_select  = RESULT_PC4;

                // JALR requires funct3 = 000.
                if (funct3 == 3'b000)
                    instruction_valid = 1'b1;

            end

            //================================================
            // LUI
            //
            // rd = U-immediate
            //================================================

            OP_LUI: begin

                immediate_type = IMM_U;

                register_write = 1'b1;
                result_select  = RESULT_IMM;

                instruction_valid = 1'b1;

            end

            //================================================
            // AUIPC
            //
            // rd = PC + U-immediate
            //
            // The datapath selects instruction_pc as ALU A.
            //================================================

            OP_AUIPC: begin

                immediate_type = IMM_U;

                alu_control = ALU_ADD;

                operand_b_select = 1'b1;

                register_write = 1'b1;
                result_select  = RESULT_ALU;

                instruction_valid = 1'b1;

            end

            //================================================
            // Unsupported opcode
            //================================================

            default: begin

                instruction_valid = 1'b0;

            end

        endcase

        //====================================================
        // Safety override for invalid instructions
        //
        // An invalid instruction must never write a register
        // or modify data memory.
        //====================================================

        if (!instruction_valid) begin

            register_write = 1'b0;
            memory_read    = 1'b0;
            memory_write   = 1'b0;

            branch_type = BR_NONE;
            jump_type   = JUMP_NONE;

        end

    end

endmodule
