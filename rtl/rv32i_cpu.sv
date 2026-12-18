
`timescale 1ns / 1ps

//============================================================
// Module: rv32i_cpu
//
// Description:
// Top-level module for the custom TPU-oriented RISC-V CPU.
//
// The CPU contains:
//   1. Instruction memory
//   2. Instruction register
//   3. Instruction PC register
//   4. CPU control unit
//   5. CPU datapath
//   6. Ordinary data memory
//   7. TPU memory-mapped interface
//   8. TPU accelerator
//
// External memory interface:
// UART writes image pixels directly into CPU data memory
// before the CPU begins executing its inference program.
//
// TPU memory map:
//
//   0x10000000 - 0x1000030F : Input pixels
//   0x10000400              : CONTROL
//   0x10000404              : STATUS
//   0x10000408              : PREDICTION
//   0x1000040C              : INFERENCE CYCLES
//
// CPU completion:
// program_done becomes high when the CPU completes its
// final JAL x0, 0 instruction (32'h0000006F).
//============================================================

module rv32i_cpu #(

    //========================================================
    // CPU MEMORY CONFIGURATION
    //========================================================

    parameter integer INSTRUCTION_DEPTH = 1024,
    parameter integer DATA_DEPTH = 1024,

    parameter INSTRUCTION_FILE = "programs/program.mem",
    parameter DATA_FILE = "",

    //========================================================
    // TPU CONFIGURATION
    //========================================================

    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32,
    parameter ADDR_WIDTH = 32,

    //========================================================
    // TPU MODEL MEMORY FILES
    //========================================================

    parameter HIDDEN_WEIGHTS_FILE =
        "mem_files/dense_layer_test/hidden_weights.mem",

    parameter HIDDEN_BIASES_FILE =
        "mem_files/dense_layer_test/hidden_biases.mem",

    parameter HIDDEN_MULTIPLIERS_FILE =
        "mem_files/dense_layer_test/hidden_multipliers.mem",

    parameter HIDDEN_SHIFTS_FILE =
        "mem_files/dense_layer_test/hidden_shifts.mem",

    parameter INPUT_PIXELS_FILE =
        "mem_files/dense_layer_test/input_pixels.mem",

    parameter OUTPUT_WEIGHTS_FILE =
        "mem_files/output_layer_test/output_weights.mem",

    parameter OUTPUT_BIASES_FILE =
        "mem_files/output_layer_test/output_biases.mem",

    parameter OUTPUT_MULTIPLIERS_FILE =
        "mem_files/output_layer_test/output_multipliers.mem",

    parameter OUTPUT_SHIFTS_FILE =
        "mem_files/output_layer_test/output_shifts.mem"

)(

    //========================================================
    // CLOCK AND RESET
    //========================================================

    input logic clk,
    input logic reset,

    //========================================================
    // EXTERNAL UART-TO-DATA-MEMORY INTERFACE
    //========================================================

    input logic        external_write_enable,
    input logic [31:0] external_write_address,
    input logic [7:0]  external_write_data,

    // Optional UART packet metadata, Ping-Pong slot base & persistent TPU reset override
    input logic [2:0]  uart_packet_mode          = 3'd0,
    input logic [7:0]  uart_packet_param         = 8'd0,
    input logic [15:0] uart_slot_base            = 16'h0000,
    input logic        tpu_reset_override_enable = 1'b0,
    input logic        tpu_reset_override        = 1'b0,

    //========================================================
    // DEBUG OUTPUTS
    //========================================================

    output logic [31:0] pc,
    output logic [31:0] current_instruction,
    output logic [2:0]  current_state,
    output logic        instruction_done,
    output logic        illegal_instruction,

    //========================================================
    // TPU STATUS OUTPUTS
    //========================================================

    output logic [4:0]  predicted_class,
    output logic        tpu_busy,
    output logic [31:0] tpu_inference_cycles,

    //========================================================
    // CPU PROGRAM COMPLETION
    //========================================================

    output logic program_done

);

    //========================================================
    // 1. CONTROL UNIT STATE ENCODINGS
    //========================================================

    localparam logic [2:0] STATE_FETCH       = 3'd0;
    localparam logic [2:0] STATE_FETCH_WAIT  = 3'd1;
    localparam logic [2:0] STATE_DECODE      = 3'd2;
    localparam logic [2:0] STATE_EXECUTE     = 3'd3;
    localparam logic [2:0] STATE_MEMORY      = 3'd4;
    localparam logic [2:0] STATE_MEMORY_WAIT = 3'd5;
    localparam logic [2:0] STATE_WRITEBACK   = 3'd6;


    //========================================================
    // 2. INSTRUCTION REGISTERS
    //========================================================

    logic [31:0] instruction_register;
    logic [31:0] instruction_pc_register;

    logic [31:0] instruction_memory_data;

    localparam logic [31:0] NOP_INSTRUCTION = 32'h00000013;

    assign current_instruction = instruction_register;


    //========================================================
    // 3. CONTROL UNIT SIGNALS
    //========================================================

    logic instruction_read;

    logic data_memory_read;
    logic data_memory_write;

    logic alu_enable;
    logic register_write_enable;
    logic pc_commit;


    //========================================================
    // 4. DATAPATH DECODER SIGNALS
    //========================================================

    logic [4:0] rs1;
    logic [4:0] rs2;
    logic [4:0] rd;

    logic [2:0] immediate_type;

    logic [3:0] alu_control;
    logic operand_b_select;

    logic [2:0] branch_type;
    logic [1:0] jump_type;

    logic memory_read;
    logic memory_write;
    logic [1:0] memory_size;
    logic load_unsigned;

    logic register_write;
    logic [2:0] result_select;

    logic instruction_valid;


    //========================================================
    // 5. DATAPATH MEMORY SIGNALS
    //========================================================

    // The datapath provides the live effective address and
    // store data directly to the memory interfaces.

    logic [31:0] datapath_memory_address;

    logic [31:0] memory_address;
    logic [31:0] memory_write_data;

    logic [31:0] memory_read_data;

    logic [31:0] ram_read_data;
    logic [31:0] tpu_read_data;

    logic tpu_mmio_select;

    logic branch_taken;


    //========================================================
    // 6. MEMORY INTERFACE CONNECTIONS
    //========================================================

    // Use the combinational ALU effective address.
    assign memory_address = datapath_memory_address;

    // memory_write_data is driven directly by the datapath.
    // No additional store-data register is required.


    //========================================================
    // 7. TPU INTERNAL SIGNALS
    //========================================================

    logic tpu_start;

    logic tpu_input_write_enable;
    logic [9:0] tpu_input_write_address;
    logic [7:0] tpu_input_write_data;

    logic tpu_busy_internal;
    logic tpu_done_internal;

    logic [4:0] tpu_predicted_class_internal;

    logic [31:0] tpu_inference_cycles_internal;

    // Training MMIO <-> TPU interconnect wires
    logic               tpu_train_start;
    logic               tpu_init_random_start;
    logic [4:0]         tpu_train_target_class;
    logic               tpu_train_use_cpu_delta;
    logic               tpu_train_round_mode;
    logic               tpu_train_l2_enable;
    logic [4:0]         tpu_train_out_lr_shift;
    logic [4:0]         tpu_train_hid_lr_shift;
    logic [4:0]         tpu_train_err_shift;

    logic               tpu_cpu_delta_write_enable;
    logic [4:0]         tpu_cpu_delta_write_address;
    logic signed [7:0]  tpu_cpu_delta_write_data;

    logic [4:0]         tpu_score_read_address;
    logic signed [7:0]  tpu_score_read_data;

    logic               tpu_train_busy_internal;
    logic               tpu_train_done_internal;
    logic [31:0]        tpu_train_cycles_internal;

    logic               effective_tpu_reset;
    assign effective_tpu_reset =
        tpu_reset_override_enable ? tpu_reset_override : reset;


    //========================================================
    // 8. INSTRUCTION CLASSIFICATION
    //========================================================

    logic branch_instruction;
    logic jump_instruction;

    assign branch_instruction = (branch_type != 3'b000);
    assign jump_instruction   = (jump_type != 2'b00);


    //========================================================
    // 9. CONNECT TPU INTERNAL SIGNALS TO OUTPUTS
    //========================================================

    assign predicted_class = tpu_predicted_class_internal;

    assign tpu_busy = tpu_busy_internal;

    assign tpu_inference_cycles = tpu_inference_cycles_internal;


    //========================================================
    // 10. INSTRUCTION MEMORY
    //========================================================

    instruction_memory #(

        .DEPTH    (INSTRUCTION_DEPTH),
        .MEM_FILE (INSTRUCTION_FILE)

    ) instruction_mem (

        .clk         (clk),
        .address     (pc),
        .read_enable (instruction_read),
        .instruction (instruction_memory_data)

    );


    //========================================================
    // 11. INSTRUCTION REGISTER AND INSTRUCTION PC REGISTER
    //========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            instruction_register    <= NOP_INSTRUCTION;
            instruction_pc_register <= 32'b0;

        end

        else begin

            if (instruction_read) begin

                instruction_pc_register <= pc;

            end

            if (current_state == STATE_FETCH_WAIT) begin

                instruction_register <= instruction_memory_data;

            end

        end

    end


    //========================================================
    // 12. CPU PROGRAM COMPLETION DETECTION
    //========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            program_done <= 1'b0;

        end

        else begin

            if (instruction_done &&
                (instruction_register == 32'h0000006F)) begin

                program_done <= 1'b1;

            end

        end

    end


    //========================================================
    // 13. CPU DATAPATH
    //========================================================

    cpu_datapath datapath (

        .clk                    (clk),
        .reset                  (reset),

        .instruction            (instruction_register),
        .instruction_pc         (instruction_pc_register),

        .pc_commit              (pc_commit),
        .register_write_enable  (register_write_enable),

        .memory_read_data       (memory_read_data),

        .pc                     (pc),

        .rs1                    (rs1),
        .rs2                    (rs2),
        .rd                     (rd),

        .immediate_type         (immediate_type),

        .alu_control            (alu_control),
        .operand_b_select       (operand_b_select),

        .branch_type            (branch_type),
        .jump_type              (jump_type),

        .memory_read            (memory_read),
        .memory_write           (memory_write),
        .memory_size            (memory_size),
        .load_unsigned          (load_unsigned),

        .register_write         (register_write),
        .result_select          (result_select),

        .instruction_valid      (instruction_valid),

        // Live ALU effective address.
        .memory_address         (datapath_memory_address),

        // Store data directly from register-file rs2.
        .memory_write_data      (memory_write_data),

        .branch_taken            (branch_taken),
        
        .current_state           (current_state)

    );


    //========================================================
    // 14. CONTROL UNIT
    //========================================================

    control_unit controller (

        .clk                    (clk),
        .reset                  (reset),

        .instruction_valid      (instruction_valid),

        .memory_read            (memory_read),
        .memory_write           (memory_write),

        .register_write         (register_write),

        .branch_instruction     (branch_instruction),
        .jump_instruction       (jump_instruction),

        .branch_taken           (branch_taken),

        .current_state          (current_state),

        .instruction_read       (instruction_read),

        .data_memory_read       (data_memory_read),
        .data_memory_write      (data_memory_write),

        .alu_enable             (alu_enable),
        .register_write_enable  (register_write_enable),

        .pc_commit              (pc_commit),

        .instruction_done       (instruction_done),
        .illegal_instruction    (illegal_instruction)

    );


    //========================================================
    // 15. TPU MEMORY-MAPPED INTERFACE
    //========================================================

    tpu_mmio tpu_interface (

        .clk                       (clk),
        .reset                     (reset),

        .address                   (memory_address),

        .write_data                (memory_write_data),

        .read_enable               (data_memory_read),
        .write_enable              (data_memory_write),

        .access_size               (memory_size),

        .read_data                 (tpu_read_data),
        .mmio_select               (tpu_mmio_select),

        .tpu_start                 (tpu_start),

        .tpu_input_write_enable    (tpu_input_write_enable),
        .tpu_input_write_address   (tpu_input_write_address),
        .tpu_input_write_data      (tpu_input_write_data),

        .tpu_busy                  (tpu_busy_internal),
        .tpu_done                  (tpu_done_internal),
        .tpu_predicted_class       (tpu_predicted_class_internal),
        .tpu_inference_cycles      (tpu_inference_cycles_internal),

        .tpu_train_start           (tpu_train_start),
        .tpu_init_random_start     (tpu_init_random_start),
        .tpu_train_target_class    (tpu_train_target_class),
        .tpu_train_use_cpu_delta   (tpu_train_use_cpu_delta),
        .tpu_train_round_mode      (tpu_train_round_mode),
        .tpu_train_l2_enable       (tpu_train_l2_enable),
        .tpu_train_out_lr_shift    (tpu_train_out_lr_shift),
        .tpu_train_hid_lr_shift    (tpu_train_hid_lr_shift),
        .tpu_train_err_shift       (tpu_train_err_shift),

        .tpu_cpu_delta_write_enable (tpu_cpu_delta_write_enable),
        .tpu_cpu_delta_write_address(tpu_cpu_delta_write_address),
        .tpu_cpu_delta_write_data   (tpu_cpu_delta_write_data),

        .tpu_score_read_address    (tpu_score_read_address),
        .tpu_score_read_data       (tpu_score_read_data),

        .tpu_train_busy            (tpu_train_busy_internal),
        .tpu_train_done            (tpu_train_done_internal),
        .tpu_train_cycles          (tpu_train_cycles_internal),

        .uart_packet_mode          (uart_packet_mode),
        .uart_packet_param         (uart_packet_param),
        .uart_slot_base            (uart_slot_base)

    );


    //========================================================
    // 16. TPU ACCELERATOR
    //========================================================

    
    tpu_top #(

        .DATA_WIDTH             (DATA_WIDTH),
        .ACC_WIDTH              (ACC_WIDTH),
        .ADDR_WIDTH             (ADDR_WIDTH),

        .HIDDEN_WEIGHTS_FILE    (HIDDEN_WEIGHTS_FILE),
        .HIDDEN_BIASES_FILE     (HIDDEN_BIASES_FILE),
        .HIDDEN_MULTIPLIERS_FILE(HIDDEN_MULTIPLIERS_FILE),
        .HIDDEN_SHIFTS_FILE     (HIDDEN_SHIFTS_FILE),

        .INPUT_PIXELS_FILE      (INPUT_PIXELS_FILE),
        .LOAD_INPUT_FROM_FILE   (1'b0),

        .OUTPUT_WEIGHTS_FILE    (OUTPUT_WEIGHTS_FILE),
        .OUTPUT_BIASES_FILE     (OUTPUT_BIASES_FILE),
        .OUTPUT_MULTIPLIERS_FILE(OUTPUT_MULTIPLIERS_FILE),
        .OUTPUT_SHIFTS_FILE     (OUTPUT_SHIFTS_FILE)

    ) tpu_accelerator (

        .clk                   (clk),
        .reset                 (effective_tpu_reset),

        .start                 (tpu_start),

        .input_write_enable    (tpu_input_write_enable),
        .input_write_address   (tpu_input_write_address),
        .input_write_data      (tpu_input_write_data),

        // Training write ports (disabled for now).
        .hidden_weight_write_enable  (1'b0),
        .hidden_weight_write_bank    (3'd0),
        .hidden_weight_write_address(14'd0),
        .hidden_weight_write_data    (8'sd0),

        .output_weight_write_enable  (1'b0),
        .output_weight_write_bank    (3'd0),
        .output_weight_write_address(9'd0),
        .output_weight_write_data    (8'sd0),

        .hidden_bias_write_enable    (1'b0),
        .hidden_bias_write_address  (7'd0),
        .hidden_bias_write_data     (32'sd0),

        .output_bias_write_enable    (1'b0),
        .output_bias_write_address  (5'd0),
        .output_bias_write_data     (32'sd0),

        // Hardware backpropagation & CPU training interface
        .train_start               (tpu_train_start),
        .init_random_start         (tpu_init_random_start),
        .train_target_class        (tpu_train_target_class),
        .train_use_cpu_delta       (tpu_train_use_cpu_delta),
        .train_round_mode          (tpu_train_round_mode),
        .train_l2_enable           (tpu_train_l2_enable),
        .train_out_lr_shift        (tpu_train_out_lr_shift),
        .train_hid_lr_shift        (tpu_train_hid_lr_shift),
        .train_err_shift           (tpu_train_err_shift),

        .cpu_delta_write_enable    (tpu_cpu_delta_write_enable),
        .cpu_delta_write_address   (tpu_cpu_delta_write_address),
        .cpu_delta_write_data      (tpu_cpu_delta_write_data),

        .cpu_score_read_address    (tpu_score_read_address),
        .cpu_score_read_data       (tpu_score_read_data),

        .train_busy                (tpu_train_busy_internal),
        .train_done                (tpu_train_done_internal),
        .train_cycles              (tpu_train_cycles_internal),

        .predicted_class       (tpu_predicted_class_internal),

        .busy                  (tpu_busy_internal),
        .done                  (tpu_done_internal),

        .inference_cycles      (tpu_inference_cycles_internal)

    );



    //========================================================
    // 17. ORDINARY DATA MEMORY
    //========================================================

    data_memory #(

        .DEPTH    (DATA_DEPTH),
        .MEM_FILE (DATA_FILE)

    ) data_mem (

        .clk           (clk),

        .address       (memory_address),

        .write_data    (memory_write_data),

        .read_enable   (
            data_memory_read && !tpu_mmio_select
        ),

        .write_enable  (
            data_memory_write && !tpu_mmio_select
        ),

        .access_size   (memory_size),
        .load_unsigned (load_unsigned),

        .external_write_enable  (external_write_enable),
        .external_write_address (external_write_address),
        .external_write_data    (external_write_data),

        .read_data     (ram_read_data)

    );


    //========================================================
    // 18. CPU READ-DATA MULTIPLEXER
    //========================================================

    always_comb begin

        if (tpu_mmio_select) begin

            memory_read_data = tpu_read_data;

        end

        else begin

            memory_read_data = ram_read_data;

        end

    end


endmodule
