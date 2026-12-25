`timescale 1ns / 1ps

//============================================================
// Module: tpu_mmio
//
// Description:
//   Memory-mapped interface between the RV32I CPU and TPU,
//   supporting both neural-network inference and on-chip
//   backpropagation / fine-tuning.
//
// Complete Memory Map:
//
//   0x10000000 - 0x1000030F : 784 pixel bytes (SB)
//   0x10000400              : CONTROL (SW)
//                               Bit 0 (0x01) = start inference
//                               Bit 1 (0x02) = start training step
//                               Bit 2 (0x04) = init random weights (scratch)
//   0x10000404              : STATUS (LW)
//                               Bit 0 = tpu_busy (any op)
//                               Bit 1 = inference done_seen (sticky)
//                               Bit 2 = train_busy
//                               Bit 3 = train_done_seen (sticky)
//   0x10000408              : PREDICTION (LW)
//                               Bits [4:0] = predicted_class
//   0x1000040C              : INFERENCE CYCLES (LW)
//   0x10000410              : TARGET CLASS (SW / LW)
//                               Bits [4:0] = target_class (0..31)
//   0x10000414              : TRAIN CONFIG (SW / LW)
//                               Bits [4:0]   = out_lr_shift
//                               Bits [12:8]  = hid_lr_shift
//                               Bits [20:16] = err_shift
//                               Bit  24      = round_mode (0=det, 1=LFSR)
//                               Bit  25      = use_cpu_delta (0=HW, 1=CPU)
//                               Bit  26      = l2_enable (1=stochastic L2 decay)
//   0x10000418              : TRAIN CYCLES (LW)
//   0x1000041C              : UART PACKET INFO (LW)
//                               Bits [4:0]   = packet target_class
//                               Bits [7:5]   = packet lr_preset
//                               Bits [10:8]  = packet_mode
//                                                0 = Predict
//                                                1 = Train + Re-Infer
//                                                2 = Blank-Slate Random Init
//                                                3 = Fast Bulk Train (Single-Forward)
//                               Bits [31:16] = Ping-Pong RAM slot base address
//   0x10000420 - 0x1000049C : CLASS SCORES / CPU DELTA_O[0:31]
//                               Address = 0x10000420 + 4 * class_idx
//                               LW -> sign-extended 32-bit output_scores[k]
//                               SW -> writes write_data[7:0] into delta_o[k]
//============================================================

module tpu_mmio (

    input  logic        clk,
    input  logic        reset,

    // CPU memory bus interface.
    input  logic [31:0] address,
    input  logic [31:0] write_data,

    input  logic        read_enable,
    input  logic        write_enable,

    // 00 = byte, 01 = halfword, 10 = word
    input  logic [1:0]  access_size,

    output logic [31:0] read_data,

    // Asserted whenever address falls in 0x10000000..0x1000049F.
    output logic        mmio_select,

    // TPU inference control & pixel write interface.
    output logic        tpu_start,

    output logic        tpu_input_write_enable,
    output logic [9:0]  tpu_input_write_address,
    output logic [7:0]  tpu_input_write_data,

    // TPU inference status & result inputs.
    input  logic        tpu_busy,
    input  logic        tpu_done,
    input  logic [4:0]  tpu_predicted_class,
    input  logic [31:0] tpu_inference_cycles,

    // TPU training control & configuration outputs
    // (Default-safe inputs so older standalone testbenches still compile).
    output logic              tpu_train_start,
    output logic              tpu_init_random_start,
    output logic [4:0]        tpu_train_target_class,
    output logic              tpu_train_use_cpu_delta,
    output logic              tpu_train_round_mode,
    output logic              tpu_train_l2_enable,
    output logic [4:0]        tpu_train_out_lr_shift,
    output logic [4:0]        tpu_train_hid_lr_shift,
    output logic [4:0]        tpu_train_err_shift,

    // CPU access to TPU output_scores[0:31] & delta_o[0:31]
    output logic              tpu_cpu_delta_write_enable,
    output logic [4:0]        tpu_cpu_delta_write_address,
    output logic signed [7:0] tpu_cpu_delta_write_data,

    output logic [4:0]        tpu_score_read_address,
    input  logic signed [7:0] tpu_score_read_data  = 8'sd0,

    // TPU training status inputs
    input  logic              tpu_train_busy       = 1'b0,
    input  logic              tpu_train_done       = 1'b0,
    input  logic [31:0]       tpu_train_cycles     = 32'd0,

    // UART packet metadata & Ping-Pong slot base inputs
    input  logic [2:0]        uart_packet_mode     = 3'd0,
    input  logic [7:0]        uart_packet_param    = 8'd0,
    input  logic [15:0]       uart_slot_base       = 16'h0000

);

    //========================================================
    // MEMORY-MAPPED ADDRESSES
    //========================================================

    localparam logic [31:0] INPUT_BASE        = 32'h10000000;
    localparam logic [31:0] INPUT_LAST        = 32'h1000030F;

    localparam logic [31:0] CONTROL_REG       = 32'h10000400;
    localparam logic [31:0] STATUS_REG        = 32'h10000404;
    localparam logic [31:0] PREDICTION_REG    = 32'h10000408;
    localparam logic [31:0] CYCLES_REG        = 32'h1000040C;

    localparam logic [31:0] TARGET_CLASS_REG  = 32'h10000410;
    localparam logic [31:0] TRAIN_CONFIG_REG  = 32'h10000414;
    localparam logic [31:0] TRAIN_CYCLES_REG  = 32'h10000418;
    localparam logic [31:0] PACKET_INFO_REG   = 32'h1000041C;

    localparam logic [31:0] SCORE_DELTA_BASE  = 32'h10000420;
    localparam logic [31:0] SCORE_DELTA_LAST  = 32'h1000049C;

    localparam logic [31:0] MMIO_LAST         = 32'h1000049F;


    //========================================================
    // INTERNAL CONFIGURATION & STICKY COMPLETION REGISTERS
    //========================================================

    logic       done_seen;
    logic       train_done_seen;

    logic [4:0] target_class_reg;
    logic [4:0] out_lr_shift_reg;
    logic [4:0] hid_lr_shift_reg;
    logic [4:0] err_shift_reg;
    logic       round_mode_reg;
    logic       use_cpu_delta_reg;
    logic       l2_enable_reg;

    assign tpu_train_target_class  = target_class_reg;
    assign tpu_train_out_lr_shift  = out_lr_shift_reg;
    assign tpu_train_hid_lr_shift  = hid_lr_shift_reg;
    assign tpu_train_err_shift     = err_shift_reg;
    assign tpu_train_round_mode    = round_mode_reg;
    assign tpu_train_use_cpu_delta = use_cpu_delta_reg;
    assign tpu_train_l2_enable     = l2_enable_reg;


    //========================================================
    // SCORE / DELTA WINDOW INDEXING
    //========================================================

    logic        in_score_delta_window;
    logic [7:0]  score_delta_byte_offset;
    logic [4:0]  score_delta_index;

    assign in_score_delta_window =
        (address >= SCORE_DELTA_BASE) &&
        (address <= SCORE_DELTA_LAST) &&
        (address[1:0] == 2'b00);

    assign score_delta_byte_offset = address[7:0] - 8'h20;
    assign score_delta_index       = score_delta_byte_offset[6:2];

    assign tpu_score_read_address  = score_delta_index;


    //========================================================
    // MMIO ADDRESS DETECTION
    //========================================================

    always_comb begin
        mmio_select = 1'b0;

        if ((address >= INPUT_BASE) &&
            (address <= MMIO_LAST)) begin
            mmio_select = 1'b1;
        end
    end


    //========================================================
    // TPU START COMMANDS (CONTROL_REG = 0x10000400)
    //   All CPU->TPU MMIO write & start signals are registered
    //   (1-cycle posted write) to terminate instruction_register
    //   and registered_memory_address cleanly at FFs.
    //========================================================

    logic control_write_valid;
    assign control_write_valid =
        write_enable &&
        (address == CONTROL_REG) &&
        (access_size == 2'b10) &&
        !tpu_busy &&
        !tpu_done &&
        !tpu_train_done &&
        !tpu_start &&
        !tpu_train_start &&
        !tpu_init_random_start;

    logic pixel_write_valid;
    assign pixel_write_valid =
        write_enable &&
        (access_size == 2'b00) &&
        (address >= INPUT_BASE) &&
        (address <= INPUT_LAST) &&
        !tpu_busy &&
        !tpu_done &&
        !tpu_train_done;

    logic delta_write_valid;
    assign delta_write_valid =
        write_enable &&
        (access_size == 2'b10) &&
        in_score_delta_window &&
        !tpu_busy &&
        !tpu_done &&
        !tpu_train_done;


    //========================================================
    // CONFIGURATION REGISTERS, POSTED WRITES & STICKY FLAGS
    //========================================================

    always_ff @(posedge clk) begin
        if (reset) begin
            done_seen                   <= 1'b0;
            train_done_seen             <= 1'b0;
            tpu_start                   <= 1'b0;
            tpu_train_start             <= 1'b0;
            tpu_init_random_start       <= 1'b0;

            tpu_input_write_enable      <= 1'b0;
            tpu_input_write_address     <= 10'd0;
            tpu_input_write_data        <= 8'd0;

            tpu_cpu_delta_write_enable  <= 1'b0;
            tpu_cpu_delta_write_address <= 5'd0;
            tpu_cpu_delta_write_data    <= 8'sd0;

            target_class_reg  <= 5'd0;
            out_lr_shift_reg  <= 5'd12;
            hid_lr_shift_reg  <= 5'd13;
            err_shift_reg     <= 5'd7;
            round_mode_reg    <= 1'b1; // Default LFSR stochastic enabled
            use_cpu_delta_reg <= 1'b0; // Default hardware Softmax+CE
            l2_enable_reg     <= 1'b0; // Enabled via TRAIN_CONFIG[26]
        end else begin

            // Default one-cycle registered command/write pulses
            tpu_start                  <= 1'b0;
            tpu_train_start            <= 1'b0;
            tpu_init_random_start      <= 1'b0;
            tpu_input_write_enable     <= 1'b0;
            tpu_cpu_delta_write_enable <= 1'b0;

            // Posted pixel write into TPU input_memory
            if (pixel_write_valid) begin
                tpu_input_write_enable  <= 1'b1;
                tpu_input_write_address <= address[9:0] - INPUT_BASE[9:0];
                tpu_input_write_data    <= write_data[7:0];
            end

            // Posted delta_o write into training_controller
            if (delta_write_valid) begin
                tpu_cpu_delta_write_enable  <= 1'b1;
                tpu_cpu_delta_write_address <= score_delta_index;
                tpu_cpu_delta_write_data    <= $signed(write_data[7:0]);
            end

            if (control_write_valid) begin
                if (write_data[0]) begin
                    tpu_start <= 1'b1;
                    done_seen <= 1'b0;
                end else if (write_data[1]) begin
                    tpu_train_start <= 1'b1;
                    train_done_seen <= 1'b0;
                end else if (write_data[2]) begin
                    tpu_init_random_start <= 1'b1;
                    train_done_seen       <= 1'b0;
                end
            end else begin
                if (tpu_done)
                    done_seen <= 1'b1;
                if (tpu_train_done)
                    train_done_seen <= 1'b1;
            end

            // Aligned word writes to configuration registers
            if (write_enable &&
                (access_size == 2'b10) &&
                !tpu_busy) begin

                if (address == TARGET_CLASS_REG) begin
                    target_class_reg <= write_data[4:0];
                end else if (address == TRAIN_CONFIG_REG) begin
                    out_lr_shift_reg  <= write_data[4:0];
                    hid_lr_shift_reg  <= write_data[12:8];
                    err_shift_reg     <= write_data[20:16];
                    round_mode_reg    <= write_data[24];
                    use_cpu_delta_reg <= write_data[25];
                    l2_enable_reg     <= write_data[26];
                end
            end

        end
    end


    //========================================================
    // CPU READ DATA MUX (REGISTERED 1-CYCLE TO MATCH BRAM)
    //========================================================

    logic [31:0] read_data_comb;

    always_comb begin
        read_data_comb = 32'd0;

        if (mmio_select &&
            (access_size == 2'b10) &&
            (address[1:0] == 2'b00)) begin

            if (in_score_delta_window) begin
                // Sign-extend 8-bit score to 32-bit signed integer for C
                read_data_comb = {
                    {24{tpu_score_read_data[7]}},
                    tpu_score_read_data
                };
            end else begin
                case (address)

                    CONTROL_REG: begin
                        read_data_comb = 32'd0;
                    end

                    STATUS_REG: begin
                        read_data_comb = {
                            28'd0,
                            train_done_seen,
                            tpu_train_busy,
                            done_seen,
                            tpu_busy
                        };
                    end

                    PREDICTION_REG: begin
                        read_data_comb = {
                            27'd0,
                            tpu_predicted_class
                        };
                    end

                    CYCLES_REG: begin
                        read_data_comb = tpu_inference_cycles;
                    end

                    TARGET_CLASS_REG: begin
                        read_data_comb = {
                            27'd0,
                            target_class_reg
                        };
                    end

                    TRAIN_CONFIG_REG: begin
                        read_data_comb = {
                            5'd0,
                            l2_enable_reg,
                            use_cpu_delta_reg,
                            round_mode_reg,
                            3'd0,
                            err_shift_reg,
                            3'd0,
                            hid_lr_shift_reg,
                            3'd0,
                            out_lr_shift_reg
                        };
                    end

                    TRAIN_CYCLES_REG: begin
                        read_data_comb = tpu_train_cycles;
                    end

                    PACKET_INFO_REG: begin
                        read_data_comb = {
                            uart_slot_base,
                            5'd0,
                            uart_packet_mode,
                            uart_packet_param
                        };
                    end

                    default: begin
                        read_data_comb = 32'd0;
                    end

                endcase
            end
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            read_data <= 32'd0;
        end else if (read_enable) begin
            read_data <= read_data_comb;
        end
    end

endmodule
