
`timescale 1ns / 1ps

//============================================================
// Module: cpu_datapath
//
// Description:
// Main datapath for the custom TPU-oriented RISC-V CPU.
//
// Timing optimizations:
//   - Calculate load/store addresses during EXECUTE.
//   - Capture effective addresses at the end of EXECUTE.
//   - Capture ALU results at the end of EXECUTE.
//   - Use registered values during MEMORY and WRITEBACK.
//
//============================================================

module cpu_datapath (

    input  logic        clk,
    input  logic        reset,

    //========================================================
    // Instruction input
    //========================================================

    input  logic [31:0] instruction,
    input  logic [31:0] instruction_pc,

    //========================================================
    // Control unit inputs
    //========================================================

    input  logic [2:0]  current_state,

    input  logic        pc_commit,
    input  logic        register_write_enable,

    //========================================================
    // Data memory input
    //========================================================

    input  logic [31:0] memory_read_data,

    //========================================================
    // Program counter output
    //========================================================

    output logic [31:0] pc,

    //========================================================
    // Decoder outputs
    //========================================================

    output logic [4:0]  rs1,
    output logic [4:0]  rs2,
    output logic [4:0]  rd,

    output logic [2:0]  immediate_type,

    output logic [3:0]  alu_control,
    output logic        operand_b_select,

    output logic [2:0]  branch_type,
    output logic [1:0]  jump_type,

    output logic        memory_read,
    output logic        memory_write,
    output logic [1:0]  memory_size,
    output logic        load_unsigned,

    output logic        register_write,
    output logic [2:0]  result_select,

    output logic        instruction_valid,

    //========================================================
    // Data memory interface
    //========================================================

    output logic [31:0] memory_address,
    output logic [31:0] memory_write_data,

    //========================================================
    // Branch status
    //========================================================

    output logic        branch_taken

);

    //========================================================
    // State definitions
    //========================================================

    localparam logic [2:0] STATE_EXECUTE = 3'd3;

    //========================================================
    // Constant definitions
    //========================================================

    localparam logic [2:0] BR_NONE = 3'b000;
    localparam logic [2:0] BR_EQ   = 3'b001;
    localparam logic [2:0] BR_NE   = 3'b010;
    localparam logic [2:0] BR_LT   = 3'b011;
    localparam logic [2:0] BR_GE   = 3'b100;
    localparam logic [2:0] BR_LTU  = 3'b101;
    localparam logic [2:0] BR_GEU  = 3'b110;

    localparam logic [1:0] JUMP_NONE = 2'b00;
    localparam logic [1:0] JUMP_JAL  = 2'b01;
    localparam logic [1:0] JUMP_JALR = 2'b10;

    localparam logic [2:0] RESULT_ALU = 3'b000;
    localparam logic [2:0] RESULT_MEM = 3'b001;
    localparam logic [2:0] RESULT_PC4 = 3'b010;
    localparam logic [2:0] RESULT_IMM = 3'b011;

    //========================================================
    // Internal signals
    //========================================================

    logic [31:0] register_data_a;
    logic [31:0] register_data_b;

    logic [31:0] immediate;

    logic [31:0] alu_operand_a;
    logic [31:0] alu_operand_b;
    logic [31:0] alu_result;

    // Combinational effective address.
    logic [31:0] memory_effective_address;

    // Registered effective address used by data memory.
    logic [31:0] registered_memory_address;

    // Registered ALU result used during WRITEBACK.
    logic [31:0] registered_alu_result;

    logic alu_equal;
    logic alu_less_than;
    logic alu_less_than_unsigned;

    logic [31:0] pc_plus_four;
    logic [31:0] branch_target;
    logic [31:0] jump_target;

    logic [31:0] next_pc;
    logic [31:0] writeback_data;

    logic is_auipc;

    //========================================================
    // 1. Instruction decoder
    //========================================================

    instruction_decoder decoder (

        .instruction        (instruction),

        .rs1                (rs1),
        .rs2                (rs2),
        .rd                 (rd),

        .immediate_type     (immediate_type),

        .alu_control        (alu_control),
        .operand_b_select   (operand_b_select),

        .branch_type        (branch_type),
        .jump_type          (jump_type),

        .memory_read        (memory_read),
        .memory_write       (memory_write),
        .memory_size        (memory_size),
        .load_unsigned      (load_unsigned),

        .register_write     (register_write),
        .result_select      (result_select),

        .instruction_valid  (instruction_valid)

    );

    //========================================================
    // 2. Register file
    //========================================================

    register_file registers (

        .clk          (clk),
        .reset        (reset),

        .read_addr_1  (rs1),
        .read_data_1  (register_data_a),

        .read_addr_2  (rs2),
        .read_data_2  (register_data_b),

        .reg_write    (
            register_write_enable &&
            register_write &&
            instruction_valid
        ),

        .write_addr   (rd),
        .write_data   (writeback_data)

    );

    //========================================================
    // 3. Immediate generator
    //========================================================

    immediate_generator imm_gen (

        .instruction    (instruction),
        .immediate_type (immediate_type),
        .immediate      (immediate)

    );

    //========================================================
    // 4. ALU operand selection
    //========================================================

    assign is_auipc = (instruction[6:0] == 7'b0010111);

    always_comb begin

        if (is_auipc) begin
            alu_operand_a = instruction_pc;
        end
        else begin
            alu_operand_a = register_data_a;
        end

        if (operand_b_select) begin
            alu_operand_b = immediate;
        end
        else begin
            alu_operand_b = register_data_b;
        end

    end

    //========================================================
    // 5. ALU
    //========================================================

    alu arithmetic_unit (

        .a                  (alu_operand_a),
        .b                  (alu_operand_b),

        .alu_control        (alu_control),

        .result             (alu_result),

        .equal              (alu_equal),
        .less_than          (alu_less_than),
        .less_than_unsigned (alu_less_than_unsigned)

    );

    //========================================================
    // 6. Effective address calculation and registration
    //========================================================

    // Calculate the effective address from rs1 + immediate.
    assign memory_effective_address = register_data_a + immediate;

    // Capture the effective address at the end of EXECUTE.
    always_ff @(posedge clk) begin

        if (reset) begin

            registered_memory_address <= 32'd0;

        end

        else if (
            (current_state == STATE_EXECUTE) &&
            (memory_read || memory_write) &&
            instruction_valid
        ) begin

            registered_memory_address <= memory_effective_address;

        end

    end

    // The memory receives the registered address.
    assign memory_address = registered_memory_address;

    // Store data remains connected directly to register rs2.
    assign memory_write_data = register_data_b;

    //========================================================
    // 7. ALU result registration
    //========================================================

    // Capture the ALU result at the end of EXECUTE only for
    // instructions that write the ALU result to a register.
    //
    // Branches and jumps continue using the combinational
    // ALU result for their EXECUTE-stage decisions.
    always_ff @(posedge clk) begin

        if (reset) begin

            registered_alu_result <= 32'd0;

        end

        else if (
            (current_state == STATE_EXECUTE) &&
            instruction_valid &&
            register_write &&
            (result_select == RESULT_ALU)
        ) begin

            registered_alu_result <= alu_result;

        end

    end

    //========================================================
    // 8. Branch condition evaluation
    //========================================================

    always_comb begin

        branch_taken = 1'b0;

        case (branch_type)

            BR_NONE: begin
                branch_taken = 1'b0;
            end

            BR_EQ: begin
                branch_taken = alu_equal;
            end

            BR_NE: begin
                branch_taken = !alu_equal;
            end

            BR_LT: begin
                branch_taken = alu_less_than;
            end

            BR_GE: begin
                branch_taken = !alu_less_than;
            end

            BR_LTU: begin
                branch_taken = alu_less_than_unsigned;
            end

            BR_GEU: begin
                branch_taken = !alu_less_than_unsigned;
            end

            default: begin
                branch_taken = 1'b0;
            end

        endcase

    end

    //========================================================
    // 9. Program counter calculations
    //========================================================

    assign pc_plus_four = instruction_pc + 32'd4;

    assign branch_target = instruction_pc + immediate;

    //========================================================
    // 10. Jump target calculation
    //========================================================

    always_comb begin

        case (jump_type)

            JUMP_JAL: begin
                jump_target = instruction_pc + immediate;
            end

            JUMP_JALR: begin
                jump_target = {alu_result[31:1], 1'b0};
            end

            default: begin
                jump_target = pc_plus_four;
            end

        endcase

    end

    //========================================================
    // 11. Next PC selection
    //========================================================

    always_comb begin

        next_pc = pc_plus_four;

        if (jump_type != JUMP_NONE) begin

            next_pc = jump_target;

        end

        else if (
            (branch_type != BR_NONE) &&
            branch_taken
        ) begin

            next_pc = branch_target;

        end

    end

    //========================================================
    // 12. Program counter register
    //========================================================

    program_counter pc_register (

        .clk      (clk),
        .reset    (reset),
        .enable   (pc_commit),
        .next_pc  (next_pc),
        .pc       (pc)

    );

    //========================================================
    // 13. Register writeback selection
    //========================================================

    always_comb begin

        writeback_data = 32'b0;

        case (result_select)

            RESULT_ALU: begin
                writeback_data = registered_alu_result;
            end

            RESULT_MEM: begin
                writeback_data = memory_read_data;
            end

            RESULT_PC4: begin
                writeback_data = pc_plus_four;
            end

            RESULT_IMM: begin
                writeback_data = immediate;
            end

            default: begin
                writeback_data = 32'b0;
            end

        endcase

    end

endmodule
