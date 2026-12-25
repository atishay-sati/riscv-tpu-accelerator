`timescale 1ns / 1ps

// ============================================================
// Module: tpu_training_controller
//
// Purpose:
//   144 MHz pipelined hardware backpropagation and in-place
//   weight/bias update engine for the 784 -> 128 -> 32 TPU.
//
// Resource & Timing Highlights (Artix-7 Basys 3):
//   - 0 extra BRAM tiles (160 B distributed LUTRAM error buffers).
//   - 0 extra DSP48E1 slices (reuses shared 8x8 systolic array,
//     shift-and-add addressing, and bit-shift learning rates).
//   - Timing-Pipelined Datapaths:
//       * Shared 4-stage 17-bit weight-update pipeline (MUX ->
//         ABS/MASK -> SHIFT/CMP -> ADD/CLAMP/WRITE) shared by
//         both output and hidden layers (<= 5 logic levels/stage).
//       * 3-stage pipelined hidden-error rounder/shifter/clamper
//         overlapped with existing activation read wait states
//         (0 extra latency cycles, 1 LUT level into LUTRAM).
//       * Pipelined INT32 bias updater (ADDR -> WAIT[add] ->
//         LATCH[shift+BRAM] -> SUB -> WRITE) isolating precomputed
//         rounding add, 32-bit shift, BRAM t_co, 33-bit subtraction,
//         and 32-bit clamping across separate cycles.
//   - LR-Coupled Stochastic L2 Decay (prevents low-LR weight erosion).
//   - Hardware Sparsity / Zero-Tile Skipping on zero deltas/acts.
// ============================================================

module tpu_training_controller #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32,
    parameter ADDR_WIDTH = 32
)(
    input  logic clk,
    input  logic reset,

    // --------------------------------------------------------
    // Training & Scratch-Initialization Commands
    // --------------------------------------------------------
    input  logic        start,
    input  logic        init_random_start = 1'b0, // 1 = Wipe & randomize all weights/biases
    input  logic [4:0]  target_class,
    input  logic        use_cpu_delta,   // 0 = Hardware Softmax+CE, 1 = CPU delta_o
    input  logic        round_mode,      // 0 = Deterministic nearest, 1 = LFSR stochastic
    input  logic        l2_enable = 1'b0,// 1 = LR-coupled stochastic L2 weight decay
    input  logic [4:0]  out_lr_shift,    // Output layer learning-rate right shift
    input  logic [4:0]  hid_lr_shift,    // Hidden layer learning-rate right shift
    input  logic [4:0]  err_shift,       // Right shift on W_o^T * delta_o -> INT8 delta_h

    // Optional CPU write port into output_error_buffer[0:31]
    input  logic               cpu_delta_write_enable,
    input  logic [4:0]         cpu_delta_write_address,
    input  logic signed [7:0]  cpu_delta_write_data,

    // Debug/inspection read port for errors
    input  logic [6:0]         debug_error_read_address,
    output logic signed [7:0]  debug_output_error_data,
    output logic signed [7:0]  debug_hidden_error_data,

    // Status & profiling
    output logic        busy,
    output logic        done,
    output logic [31:0] train_cycles,

    // --------------------------------------------------------
    // Read Interfaces into Existing tpu_top Memories
    // --------------------------------------------------------
    output logic [4:0]        score_read_address,
    input  logic signed [7:0] score_read_data,

    output logic                  hidden_act_read_enable,
    output logic [ADDR_WIDTH-1:0] hidden_act_read_address,
    input  logic [7:0]            hidden_act_read_data,

    output logic                  input_act_read_enable,
    output logic [ADDR_WIDTH-1:0] input_act_read_address,
    input  logic [7:0]            input_act_read_data,

    output logic [7:0]            output_weight_read_enable,
    output logic [ADDR_WIDTH-1:0] output_weight_read_address,
    input  logic signed [7:0]     output_weight_read_data [0:7],

    output logic [7:0]            hidden_weight_read_enable,
    output logic [ADDR_WIDTH-1:0] hidden_weight_read_address,
    input  logic signed [7:0]     hidden_weight_read_data [0:7],

    output logic                  output_bias_read_enable,
    output logic [ADDR_WIDTH-1:0] output_bias_read_address,
    input  logic signed [31:0]    output_bias_read_data,

    output logic                  hidden_bias_read_enable,
    output logic [ADDR_WIDTH-1:0] hidden_bias_read_address,
    input  logic signed [31:0]    hidden_bias_read_data,

    // --------------------------------------------------------
    // Shared Systolic Tile Controller Interface
    // --------------------------------------------------------
    output logic                        tile_start,
    output logic                        tile_b_signed,
    output logic                        tile_outer_product_mode,
    output logic signed [7:0]           tile_weight [0:7][0:7],
    output logic [7:0]                  tile_activation [0:7],
    input  logic signed [ACC_WIDTH+2:0] tile_partial_sums [0:7],
    input  logic signed [ACC_WIDTH-1:0] tile_outer_products [0:7][0:7],
    input  logic                        tile_done,

    // --------------------------------------------------------
    // In-Place Runtime Weight & Bias Write Interfaces
    // --------------------------------------------------------
    output logic               hidden_weight_write_enable,
    output logic [2:0]         hidden_weight_write_bank,
    output logic [13:0]        hidden_weight_write_address,
    output logic signed [7:0]  hidden_weight_write_data,

    output logic               output_weight_write_enable,
    output logic [2:0]         output_weight_write_bank,
    output logic [8:0]         output_weight_write_address,
    output logic signed [7:0]  output_weight_write_data,

    output logic               hidden_bias_write_enable,
    output logic [6:0]         hidden_bias_write_address,
    output logic signed [31:0] hidden_bias_write_data,

    output logic               output_bias_write_enable,
    output logic [4:0]         output_bias_write_address,
    output logic signed [31:0] output_bias_write_data
);

    // ========================================================
    // 1. DISTRIBUTED ERROR BUFFERS (0 BRAM TILES)
    // ========================================================
    (* ram_style = "distributed" *)
    logic signed [7:0] output_error_buffer [0:31];

    (* ram_style = "distributed" *)
    logic signed [7:0] hidden_error_buffer [0:127];

    assign debug_output_error_data = output_error_buffer[debug_error_read_address[4:0]];
    assign debug_hidden_error_data = hidden_error_buffer[debug_error_read_address];

    // ========================================================
    // 2. 24-BIT MAXIMAL-LENGTH LFSR (PERIOD = 16,777,215)
    //    Polynomial: x^24 + x^23 + x^22 + x^17 + 1
    //    Covers all 104,448 weights >160x without repetition!
    // ========================================================
    logic [23:0] lfsr_reg;
    logic        lfsr_feedback;

    assign lfsr_feedback =
        lfsr_reg[23] ^ lfsr_reg[22] ^ lfsr_reg[21] ^ lfsr_reg[16];

    // Zero-mean decorrelated random weight in [-15 .. +15]:
    //   XORs spread-out LFSR taps so consecutive cycles have zero
    //   shift-register correlation across neuron banks 0..7, and
    //   maps -16 (5'h10) -> 0 so E[W] == 0.000 exactly.
    logic [4:0]        rand_tap5_comb;
    logic signed [7:0] rand_init_weight_comb;

    assign rand_tap5_comb = {
        lfsr_reg[23] ^ lfsr_reg[7],
        lfsr_reg[19] ^ lfsr_reg[3],
        lfsr_reg[15] ^ lfsr_reg[11],
        lfsr_reg[9]  ^ lfsr_reg[1],
        lfsr_reg[5]  ^ lfsr_reg[0]
    };

    assign rand_init_weight_comb =
        (rand_tap5_comb == 5'h10) ? 8'sd0 :
        $signed({{3{rand_tap5_comb[4]}}, rand_tap5_comb});

    // ========================================================
    // 3. INTEGER EXP LUT FOR HARDWARE SOFTMAX + CROSS-ENTROPY
    // ========================================================
    function automatic logic [8:0] softmax_exp_lut(input logic [8:0] diff);
        case (diff)
            9'd0:    softmax_exp_lut = 9'd256;
            9'd1:    softmax_exp_lut = 9'd217;
            9'd2:    softmax_exp_lut = 9'd183;
            9'd3:    softmax_exp_lut = 9'd155;
            9'd4:    softmax_exp_lut = 9'd131;
            9'd5:    softmax_exp_lut = 9'd111;
            9'd6:    softmax_exp_lut = 9'd94;
            9'd7:    softmax_exp_lut = 9'd80;
            9'd8:    softmax_exp_lut = 9'd67;
            9'd9:    softmax_exp_lut = 9'd57;
            9'd10:   softmax_exp_lut = 9'd48;
            9'd11:   softmax_exp_lut = 9'd41;
            9'd12:   softmax_exp_lut = 9'd35;
            9'd13:   softmax_exp_lut = 9'd29;
            9'd14:   softmax_exp_lut = 9'd25;
            9'd15:   softmax_exp_lut = 9'd21;
            9'd16:   softmax_exp_lut = 9'd18;
            9'd17:   softmax_exp_lut = 9'd15;
            9'd18:   softmax_exp_lut = 9'd13;
            9'd19:   softmax_exp_lut = 9'd11;
            9'd20:   softmax_exp_lut = 9'd9;
            9'd21:   softmax_exp_lut = 9'd8;
            9'd22:   softmax_exp_lut = 9'd7;
            9'd23:   softmax_exp_lut = 9'd6;
            9'd24:   softmax_exp_lut = 9'd5;
            9'd25:   softmax_exp_lut = 9'd4;
            9'd26:   softmax_exp_lut = 9'd3;
            9'd27:   softmax_exp_lut = 9'd3;
            9'd28:   softmax_exp_lut = 9'd2;
            9'd29:   softmax_exp_lut = 9'd2;
            9'd30:   softmax_exp_lut = 9'd2;
            9'd31:   softmax_exp_lut = 9'd1;
            default: softmax_exp_lut = 9'd0;
        endcase
    endfunction

    // ========================================================
    // 4. FSM STATES
    // ========================================================
    typedef enum logic [5:0] {
        ST_IDLE               = 6'd0,

        // Step A: Hardware Softmax + Cross-Entropy output error
        ST_A_MAX_ADDR         = 6'd1,
        ST_A_MAX_WAIT         = 6'd2,
        ST_A_MAX_CHECK        = 6'd3,
        ST_A_EXP_ADDR         = 6'd4,
        ST_A_EXP_WAIT         = 6'd5,
        ST_A_EXP_ACCUM        = 6'd6,
        ST_A_NORM_ADDR        = 6'd7,
        ST_A_NORM_WAIT        = 6'd8,
        ST_A_NORM_PREP        = 6'd9,
        ST_A_NORM_DIV         = 6'd10,
        ST_A_NORM_STORE       = 6'd11,

        // Step B: Hidden error delta_h = ReLU'(u_h) * (W_o^T * delta_o)
        ST_B_GROUP_INIT       = 6'd12,
        ST_B_LOAD_DELTA_O     = 6'd13,
        ST_B_LOAD_WT_ADDR     = 6'd14,
        ST_B_LOAD_WT_WAIT     = 6'd15,
        ST_B_LOAD_WT_SAVE     = 6'd16,
        ST_B_START_TILE       = 6'd17,
        ST_B_WAIT_TILE        = 6'd18,
        ST_B_ACCUM_TILE       = 6'd19,
        ST_B_RELU_ADDR        = 6'd20,
        ST_B_RELU_WAIT        = 6'd21,
        ST_B_RELU_STORE       = 6'd22,

        // Step C1: Output bias updates [0:31]
        ST_C_BIAS_ADDR        = 6'd23,
        ST_C_BIAS_WAIT        = 6'd24,
        ST_C_BIAS_WRITE       = 6'd25,

        // Step C2: Output weight updates (4 class groups x 16 hidden groups)
        ST_C_TILE_DELTA       = 6'd26,
        ST_C_LOAD_ACT_ADDR    = 6'd27,
        ST_C_LOAD_ACT_WAIT    = 6'd28,
        ST_C_LOAD_ACT_SAVE    = 6'd29,
        ST_C_START_TILE       = 6'd30,
        ST_C_WAIT_TILE        = 6'd31,
        ST_C_RMW_READ_ADDR    = 6'd32,
        ST_C_RMW_READ_WAIT    = 6'd33,
        ST_C_RMW_READ_LATCH   = 6'd34,
        ST_C_NEXT_TILE        = 6'd35,

        // Step D1: Hidden bias updates [0:127]
        ST_D_BIAS_ADDR        = 6'd36,
        ST_D_BIAS_WAIT        = 6'd37,
        ST_D_BIAS_WRITE       = 6'd38,

        // Step D2: Hidden weight updates (16 hidden groups x 98 input groups)
        ST_D_TILE_DELTA       = 6'd39,
        ST_D_LOAD_ACT_ADDR    = 6'd40,
        ST_D_LOAD_ACT_WAIT    = 6'd41,
        ST_D_LOAD_ACT_SAVE    = 6'd42,
        ST_D_START_TILE       = 6'd43,
        ST_D_WAIT_TILE        = 6'd44,
        ST_D_RMW_READ_ADDR    = 6'd45,
        ST_D_RMW_READ_WAIT    = 6'd46,
        ST_D_RMW_READ_LATCH   = 6'd47,
        ST_D_NEXT_TILE        = 6'd48,

        // Shared 4-stage weight-update pipeline (used by C2 & D2)
        ST_RMW_P0_MUX         = 6'd49,
        ST_RMW_P1_ABS         = 6'd50,
        ST_RMW_P2_SHIFT       = 6'd51,
        ST_RMW_P3_WRITE       = 6'd52,

        // Hardware Scratch-Training Random Initializer (CONTROL = 0x04)
        ST_INIT_OUT_BIAS      = 6'd53,
        ST_INIT_HID_BIAS      = 6'd54,
        ST_INIT_OUT_W         = 6'd55,
        ST_INIT_HID_W         = 6'd56,

        ST_FINISHED           = 6'd57,
        ST_C_BIAS_SUB         = 6'd58,
        ST_D_BIAS_SUB         = 6'd59,
        ST_C_BIAS_LATCH       = 6'd60,
        ST_D_BIAS_LATCH       = 6'd61,
        ST_C_TILE_CHECK       = 6'd62,
        ST_D_TILE_CHECK       = 6'd63
    } state_t;

    (* max_fanout = 32 *) state_t state;

    // ========================================================
    // 5. INTERNAL REGISTERS & PIPELINE LATCHES
    // ========================================================
    // Latched configuration
    logic [4:0]         target_class_reg;
    logic               round_mode_reg;
    logic               l2_enable_reg;
    logic [4:0]         out_lr_shift_reg;
    logic [4:0]         hid_lr_shift_reg;
    logic [4:0]         err_shift_reg;
    logic signed [31:0] err_half_reg;

    // Active layer shift & precomputed masks (eliminates dynamic mask barrel shifter)
    logic               rmw_is_output;
    logic [4:0]         active_lr_shift_reg;
    logic [23:0]        active_lr_mask_reg;
    logic [23:0]        active_lr_half_reg;
    logic signed [31:0] active_bias_half_reg;
    logic signed [31:0] active_bias_half_m1_reg;

    // Step A Softmax intermediates
    // Note: sum_exp_reg max is 32 * 256 = 8192, so (sum_exp_reg << 7)
    // reaches 1,048,576 (21 bits). Use 22-bit [21:0] divider arithmetic
    // so (sum_exp_reg << div_bit_cnt) never truncates when >= 8 classes tie!
    logic [5:0]        idx_cnt;
    logic signed [8:0] max_score_reg;
    logic [14:0]       sum_exp_reg;
    logic [21:0]       div_rem_reg;
    logic [7:0]        div_quot_reg;
    logic [3:0]        div_bit_cnt;

    // Counters
    (* max_fanout = 32 *) logic [4:0] hg_cnt;
    logic [2:0] og_cnt;
    logic [6:0] fg_cnt;
    logic [3:0] sub_cnt;
    logic [3:0] col_cnt;
    logic [3:0] row_cnt;
    logic [7:0] bias_cnt;

    // Sparsity flags
    logic delta_nonzero_flag;
    logic act_nonzero_flag;

    // Tile accumulators & bank readback buffer
    logic signed [31:0] err_acc [0:7];
    logic signed [7:0]  old_w_latch [0:7];
    logic [13:0]        current_hid_addr;
    logic [8:0]         current_out_addr;

    // Pipelined Step B hidden-error registers (breaks 32-bit shift -> LUTRAM path)
    logic signed [31:0] relu_rounded_reg;
    logic signed [7:0]  relu_clamped_reg;

    // Pipelined Step C1/D1 bias-update registers
    //   WAIT  -> bias_sum_q    <= bias_scaled_comb + bias_round_offset_comb
    //   LATCH -> bias_step_reg <= bias_sum_q >>> active_lr_shift_reg; bias_read_q <= BRAM
    //   SUB   -> bias_diff33_q <= bias_read_q - bias_step_reg
    //   WRITE -> clamp & write back
    logic signed [31:0] bias_sum_q;
    logic signed [31:0] bias_step_reg;
    logic signed [31:0] bias_read_q;
    logic signed [32:0] bias_diff33_q;
    logic signed [7:0]  bias_delta_latch;

    // Shared 4-stage weight-update pipeline registers
    logic signed [16:0] pipe_grad_reg;      // P0: 17-bit outer product [-32640..+32385]
    logic signed [7:0]  pipe_old_w_reg;     // P0: 8-bit old weight
    logic               pipe_is_neg_reg;    // P1: sign of gradient
    logic [15:0]        pipe_mag_reg;       // P1: 16-bit |gradient|
    logic [23:0]        pipe_rand24_reg;    // P1: masked 24-bit LFSR threshold
    logic               pipe_l2_decay_reg;  // P1: 1-LSB LR-coupled stochastic L2 decay hit
    logic [8:0]         pipe_step_base_reg; // P2: clamped integer shift result
    logic               pipe_round_up_reg;  // P2: fractional rounding carry

    // Shift-and-add address helper: hg_cnt * 784 = hg*(512 + 256 + 16)
    (* use_dsp = "no" *)
    logic [13:0] hg_times_784;
    assign hg_times_784 =
        ({9'd0, hg_cnt} << 9) +
        ({9'd0, hg_cnt} << 8) +
        ({9'd0, hg_cnt} << 4);

    // ========================================================
    // 6. SHORT COMBINATIONAL STAGE HELPERS (<= 5 LOGIC LEVELS)
    // ========================================================
    logic signed [8:0] score_ext;
    logic [8:0]        score_diff;
    logic [8:0]        current_exp;
    logic [7:0]        p_clamped_comb;
    logic              tile_delta_nonzero_comb;

    assign score_ext      = {score_read_data[7], score_read_data};
    assign score_diff     = $unsigned(max_score_reg - score_ext);
    assign current_exp    = softmax_exp_lut(score_diff);
    assign p_clamped_comb = (div_quot_reg > 8'd127) ? 8'd127 : div_quot_reg;

    assign tile_delta_nonzero_comb =
        (tile_weight[0][0] != 8'sd0) || (tile_weight[1][0] != 8'sd0) ||
        (tile_weight[2][0] != 8'sd0) || (tile_weight[3][0] != 8'sd0) ||
        (tile_weight[4][0] != 8'sd0) || (tile_weight[5][0] != 8'sd0) ||
        (tile_weight[6][0] != 8'sd0) || (tile_weight[7][0] != 8'sd0);

    // Stage B pipelined error combinational wires (symmetric round-half-away-from-zero)
    logic signed [31:0] sel_err_acc_comb;
    logic signed [31:0] err_round_offset_comb;
    logic signed [31:0] relu_shifted_comb;

    assign sel_err_acc_comb      = err_acc[sub_cnt[2:0]];
    assign err_round_offset_comb = sel_err_acc_comb[31] ? (err_half_reg - 32'sd1) : err_half_reg;
    assign relu_shifted_comb     = relu_rounded_reg >>> err_shift_reg;

    // Stage C1/D1 zero-drift bias step & saturating subtract combinational wires
    //   - lr_shift <= 14: exact integer shift (0 fractional bits)
    //   - lr_shift >  14 & round_mode == 1: exact unbiased stochastic rounding
    //       E[((delta<<14) + U(0..2^s-1)) >>> s] == delta / 2^(s-14) for +/- delta
    //   - lr_shift >  14 & round_mode == 0: symmetric round-half-away-from-zero
    logic signed [31:0] bias_scaled_comb;
    logic signed [31:0] bias_round_offset_comb;
    logic signed [31:0] bias_sum_next_comb;
    logic signed [31:0] bias_old_mux_comb;
    logic signed [31:0] bias_clamped_comb;

    assign bias_scaled_comb =
        $signed({{24{bias_delta_latch[7]}}, bias_delta_latch}) <<< 14;

    assign bias_round_offset_comb =
        (active_lr_shift_reg <= 5'd14) ? 32'sd0 :
        (round_mode_reg ? $signed({8'd0, (lfsr_reg & active_lr_mask_reg)})
                        : (bias_delta_latch[7] ? active_bias_half_m1_reg
                                               : active_bias_half_reg));

    assign bias_sum_next_comb = bias_scaled_comb + bias_round_offset_comb;

    assign bias_old_mux_comb = rmw_is_output ? output_bias_read_data : hidden_bias_read_data;

    always_comb begin
        if (bias_diff33_q > 33'sd2147483647)
            bias_clamped_comb = 32'sd2147483647;
        else if (bias_diff33_q < -33'sd2147483648)
            bias_clamped_comb = -32'sd2147483648;
        else
            bias_clamped_comb = bias_diff33_q[31:0];
    end

    // Shared Weight Pipeline Stage P2 combinational wires (16-bit shift + 24-bit compare)
    logic [15:0] w_int_part_comb;
    logic [23:0] w_rem24_comb;
    logic [23:0] w_thresh24_comb;
    logic        w_round_up_comb;

    assign w_int_part_comb = (active_lr_shift_reg >= 5'd16) ? 16'd0 :
                             (pipe_mag_reg >> active_lr_shift_reg[3:0]);
    assign w_rem24_comb    = {8'd0, pipe_mag_reg} & active_lr_mask_reg;
    assign w_thresh24_comb = round_mode_reg ? pipe_rand24_reg : active_lr_half_reg;
    assign w_round_up_comb = (active_lr_shift_reg == 5'd0) ? 1'b0 :
                             (round_mode_reg ? (w_rem24_comb > w_thresh24_comb)
                                             : (w_rem24_comb >= w_thresh24_comb));

    // Shared Weight Pipeline Stage P3 combinational wires (10-bit add/sub + L2 + INT8 clamp)
    logic [9:0]         w_step10_comb;
    logic signed [10:0] w_step_sat_comb;
    logic signed [10:0] w_signed_step_comb;
    logic signed [10:0] w_l2_nudge_comb;
    logic signed [10:0] w_updated_comb;
    logic signed [7:0]  w_clamped_comb;
    logic [7:0]         old_w_abs_comb;
    logic               l2_base_hit_comb;
    logic               l2_lr_gate_comb;

    assign old_w_abs_comb     = pipe_old_w_reg[7] ? (-pipe_old_w_reg) : pipe_old_w_reg;
    // LR-Coupled L2 Gate (reuses single 19-bit comparator, 0 extra timing levels):
    //   - lr_shift <= 13 (LR 1, 2, 0, 3): full rate  P = |w| / 2^19
    //   - lr_shift == 14 (LR 4)         : half rate  P = |w| / 2^20 (gated by !lfsr_reg[4])
    //   - lr_shift >= 15 (LR 5, 6, 7)   : OFF so low-LR polishing plateaus cleanly
    assign l2_base_hit_comb   = ({11'd0, old_w_abs_comb} > lfsr_reg[23:5]);
    assign l2_lr_gate_comb    = (active_lr_shift_reg <= 5'd13) ||
                                ((active_lr_shift_reg == 5'd14) && !lfsr_reg[4]);
    assign w_step10_comb      = {1'b0, pipe_step_base_reg} + {9'd0, pipe_round_up_reg};
    assign w_step_sat_comb    = (w_step10_comb > 10'd255) ? 11'sd255 : $signed({1'b0, w_step10_comb});
    assign w_signed_step_comb = pipe_is_neg_reg ? (-w_step_sat_comb) : w_step_sat_comb;
    // If stochastic L2 triggered, nudge old_w 1 LSB toward 0 (subtract +1 if w>0, -1 if w<0)
    assign w_l2_nudge_comb    = !pipe_l2_decay_reg ? 11'sd0 :
                                (pipe_old_w_reg > 8'sd0 ? 11'sd1 :
                                (pipe_old_w_reg < 8'sd0 ? -11'sd1 : 11'sd0));
    assign w_updated_comb     = $signed({{3{pipe_old_w_reg[7]}}, pipe_old_w_reg}) -
                                w_signed_step_comb - w_l2_nudge_comb;

    always_comb begin
        if (w_updated_comb > 11'sd127)
            w_clamped_comb = 8'sd127;
        else if (w_updated_comb < -11'sd128)
            w_clamped_comb = -8'sd128;
        else
            w_clamped_comb = w_updated_comb[7:0];
    end

    integer i, j;

    // ========================================================
    // 7. CYCLE COUNTER
    // ========================================================
    always_ff @(posedge clk) begin
        if (reset) begin
            train_cycles <= 32'd0;
        end else if (state == ST_IDLE && (start || init_random_start)) begin
            train_cycles <= 32'd0;
        end else if (state != ST_IDLE && state != ST_FINISHED) begin
            train_cycles <= train_cycles + 32'd1;
        end
    end

    (* max_fanout = 16 *)
    logic busy_reg;
    assign done = (state == ST_FINISHED);
    assign busy = busy_reg;

    // ========================================================
    // 8. MAIN PIPELINED BACKPROPAGATION SEQUENCER
    // ========================================================
    always_ff @(posedge clk) begin
        if (reset) begin
            state    <= ST_IDLE;
            busy_reg <= 1'b0;
            lfsr_reg <= 24'hA5C3E1;

            target_class_reg        <= 5'd0;
            round_mode_reg          <= 1'b0;
            l2_enable_reg           <= 1'b0;
            out_lr_shift_reg        <= 5'd12;
            hid_lr_shift_reg        <= 5'd12;
            err_shift_reg           <= 5'd7;
            err_half_reg            <= 32'sd64;

            rmw_is_output           <= 1'b1;
            active_lr_shift_reg     <= 5'd12;
            active_lr_mask_reg      <= 24'h000FFF;
            active_lr_half_reg      <= 24'h000800;
            active_bias_half_reg    <= 32'sd0;
            active_bias_half_m1_reg <= 32'sd0;

            idx_cnt       <= 6'd0;
            max_score_reg <= -9'sd128;
            sum_exp_reg   <= 15'd0;
            div_rem_reg   <= 22'd0;
            div_quot_reg  <= 8'd0;
            div_bit_cnt   <= 4'd0;

            hg_cnt   <= 5'd0;
            og_cnt   <= 3'd0;
            fg_cnt   <= 7'd0;
            sub_cnt  <= 4'd0;
            col_cnt  <= 4'd0;
            row_cnt  <= 4'd0;
            bias_cnt <= 8'd0;

            delta_nonzero_flag <= 1'b0;
            act_nonzero_flag   <= 1'b0;
            current_hid_addr   <= 14'd0;
            current_out_addr   <= 9'd0;

            relu_rounded_reg   <= 32'sd0;
            relu_clamped_reg   <= 8'sd0;
            bias_sum_q         <= 32'sd0;
            bias_step_reg      <= 32'sd0;
            bias_read_q        <= 32'sd0;
            bias_diff33_q      <= 33'sd0;
            bias_delta_latch   <= 8'sd0;

            pipe_grad_reg      <= 17'sd0;
            pipe_old_w_reg     <= 8'sd0;
            pipe_is_neg_reg    <= 1'b0;
            pipe_mag_reg       <= 16'd0;
            pipe_rand24_reg    <= 24'd0;
            pipe_l2_decay_reg  <= 1'b0;
            pipe_step_base_reg <= 9'd0;
            pipe_round_up_reg  <= 1'b0;

            score_read_address         <= 5'd0;
            hidden_act_read_enable     <= 1'b0;
            hidden_act_read_address    <= 32'd0;
            input_act_read_enable      <= 1'b0;
            input_act_read_address     <= 32'd0;
            output_weight_read_enable  <= 8'h00;
            output_weight_read_address <= 32'd0;
            hidden_weight_read_enable  <= 8'h00;
            hidden_weight_read_address <= 32'd0;
            output_bias_read_enable    <= 1'b0;
            output_bias_read_address   <= 32'd0;
            hidden_bias_read_enable    <= 1'b0;
            hidden_bias_read_address   <= 32'd0;

            tile_start              <= 1'b0;
            tile_b_signed           <= 1'b0;
            tile_outer_product_mode <= 1'b0;

            hidden_weight_write_enable  <= 1'b0;
            hidden_weight_write_bank    <= 3'd0;
            hidden_weight_write_address <= 14'd0;
            hidden_weight_write_data    <= 8'sd0;

            output_weight_write_enable  <= 1'b0;
            output_weight_write_bank    <= 3'd0;
            output_weight_write_address <= 9'd0;
            output_weight_write_data    <= 8'sd0;

            hidden_bias_write_enable    <= 1'b0;
            hidden_bias_write_address   <= 7'd0;
            hidden_bias_write_data      <= 32'sd0;

            output_bias_write_enable    <= 1'b0;
            output_bias_write_address   <= 5'd0;
            output_bias_write_data      <= 32'sd0;

            for (i = 0; i < 8; i = i + 1) begin
                err_acc[i]         <= 32'sd0;
                old_w_latch[i]     <= 8'sd0;
                tile_activation[i] <= 8'd0;
                for (j = 0; j < 8; j = j + 1)
                    tile_weight[i][j] <= 8'sd0;
            end
        end else begin
            // Default single-cycle pulses
            tile_start                 <= 1'b0;
            hidden_act_read_enable     <= 1'b0;
            input_act_read_enable      <= 1'b0;
            output_weight_read_enable  <= 8'h00;
            hidden_weight_read_enable  <= 8'h00;
            output_bias_read_enable    <= 1'b0;
            hidden_bias_read_enable    <= 1'b0;
            hidden_weight_write_enable <= 1'b0;
            output_weight_write_enable <= 1'b0;
            hidden_bias_write_enable   <= 1'b0;
            output_bias_write_enable   <= 1'b0;

            // Advance 24-bit LFSR during random init, stochastic rounding, or L2 decay
            if ((state != ST_IDLE) &&
                (round_mode_reg ||
                 l2_enable_reg  ||
                 state == ST_INIT_OUT_W ||
                 state == ST_INIT_HID_W)) begin
                lfsr_reg <= {lfsr_reg[22:0], lfsr_feedback};
            end

            // Allow CPU to preload delta_o[0:31] while controller is IDLE
            if ((state == ST_IDLE) && cpu_delta_write_enable) begin
                output_error_buffer[cpu_delta_write_address] <= cpu_delta_write_data;
            end

            case (state)
                // ============================================
                // IDLE: Latch config & precompute err_half_reg
                // ============================================
                ST_IDLE: begin
                    busy_reg <= 1'b0;
                    if (init_random_start) begin
                        // Wipe & randomize entire network for training from scratch!
                        busy_reg <= 1'b1;
                        bias_cnt <= 8'd0;
                        state    <= ST_INIT_OUT_BIAS;
                    end else if (start) begin
                        busy_reg         <= 1'b1;
                        target_class_reg <= target_class;
                        round_mode_reg   <= round_mode;
                        l2_enable_reg    <= l2_enable;
                        out_lr_shift_reg <= out_lr_shift;
                        hid_lr_shift_reg <= hid_lr_shift;
                        err_shift_reg    <= err_shift;
                        err_half_reg     <= (err_shift == 5'd0) ? 32'sd0 :
                                            (32'sd1 <<< (err_shift - 5'd1));

                        if (use_cpu_delta) begin
                            hg_cnt <= 5'd0;
                            state  <= ST_B_GROUP_INIT;
                        end else begin
                            idx_cnt       <= 6'd0;
                            max_score_reg <= -9'sd129;
                            state         <= ST_A_MAX_ADDR;
                        end
                    end
                end

                // ============================================
                // STEP A1: Find maximum logit across 32 classes
                // ============================================
                ST_A_MAX_ADDR: begin
                    score_read_address <= idx_cnt[4:0];
                    state              <= ST_A_MAX_WAIT;
                end

                ST_A_MAX_WAIT: begin
                    state <= ST_A_MAX_CHECK;
                end

                ST_A_MAX_CHECK: begin
                    if (score_ext > max_score_reg)
                        max_score_reg <= score_ext;

                    if (idx_cnt == 6'd31) begin
                        idx_cnt     <= 6'd0;
                        sum_exp_reg <= 15'd0;
                        state       <= ST_A_EXP_ADDR;
                    end else begin
                        idx_cnt <= idx_cnt + 6'd1;
                        state   <= ST_A_MAX_ADDR;
                    end
                end

                // ============================================
                // STEP A2: Sum shifted exponentials
                // ============================================
                ST_A_EXP_ADDR: begin
                    score_read_address <= idx_cnt[4:0];
                    state              <= ST_A_EXP_WAIT;
                end

                ST_A_EXP_WAIT: begin
                    state <= ST_A_EXP_ACCUM;
                end

                ST_A_EXP_ACCUM: begin
                    sum_exp_reg <= sum_exp_reg + {6'd0, current_exp};
                    if (idx_cnt == 6'd31) begin
                        idx_cnt <= 6'd0;
                        state   <= ST_A_NORM_ADDR;
                    end else begin
                        idx_cnt <= idx_cnt + 6'd1;
                        state   <= ST_A_EXP_ADDR;
                    end
                end

                // ============================================
                // STEP A3: Normalize probabilities & subtract y
                // ============================================
                ST_A_NORM_ADDR: begin
                    score_read_address <= idx_cnt[4:0];
                    state              <= ST_A_NORM_WAIT;
                end

                ST_A_NORM_WAIT: begin
                    state <= ST_A_NORM_PREP;
                end

                ST_A_NORM_PREP: begin
                    div_rem_reg  <= ({13'd0, current_exp} << 7) + {8'd0, sum_exp_reg[14:1]};
                    div_quot_reg <= 8'd0;
                    div_bit_cnt  <= 4'd7;
                    state        <= ST_A_NORM_DIV;
                end

                ST_A_NORM_DIV: begin
                    if (div_rem_reg >= ({7'd0, sum_exp_reg} << div_bit_cnt)) begin
                        div_rem_reg               <= div_rem_reg - ({7'd0, sum_exp_reg} << div_bit_cnt);
                        div_quot_reg[div_bit_cnt] <= 1'b1;
                    end

                    if (div_bit_cnt == 4'd0)
                        state <= ST_A_NORM_STORE;
                    else
                        div_bit_cnt <= div_bit_cnt - 4'd1;
                end

                ST_A_NORM_STORE: begin
                    if (idx_cnt[4:0] == target_class_reg)
                        output_error_buffer[idx_cnt[4:0]] <=
                            $signed({1'b0, p_clamped_comb}) - 8'sd127;
                    else
                        output_error_buffer[idx_cnt[4:0]] <=
                            $signed({1'b0, p_clamped_comb});

                    if (idx_cnt == 6'd31) begin
                        hg_cnt <= 5'd0;
                        state  <= ST_B_GROUP_INIT;
                    end else begin
                        idx_cnt <= idx_cnt + 6'd1;
                        state   <= ST_A_NORM_ADDR;
                    end
                end

                // ============================================
                // STEP B: Hidden Error Propagation (W_o^T * delta_o)
                // ============================================
                ST_B_GROUP_INIT: begin
                    for (i = 0; i < 8; i = i + 1)
                        err_acc[i] <= 32'sd0;
                    og_cnt                  <= 3'd0;
                    tile_b_signed           <= 1'b1;
                    tile_outer_product_mode <= 1'b0;
                    state                   <= ST_B_LOAD_DELTA_O;
                end

                ST_B_LOAD_DELTA_O: begin
                    for (i = 0; i < 8; i = i + 1)
                        tile_activation[i] <= output_error_buffer[{og_cnt[1:0], i[2:0]}];
                    sub_cnt <= 4'd0;
                    state   <= ST_B_LOAD_WT_ADDR;
                end

                ST_B_LOAD_WT_ADDR: begin
                    output_weight_read_enable  <= 8'hFF;
                    output_weight_read_address <=
                        ({29'd0, og_cnt} << 7) + ({27'd0, hg_cnt} << 3) + {28'd0, sub_cnt};
                    state <= ST_B_LOAD_WT_WAIT;
                end

                ST_B_LOAD_WT_WAIT: begin
                    state <= ST_B_LOAD_WT_SAVE;
                end

                ST_B_LOAD_WT_SAVE: begin
                    for (i = 0; i < 8; i = i + 1)
                        tile_weight[sub_cnt[2:0]][i] <= output_weight_read_data[i];

                    if (sub_cnt == 4'd7)
                        state <= ST_B_START_TILE;
                    else begin
                        sub_cnt <= sub_cnt + 4'd1;
                        state   <= ST_B_LOAD_WT_ADDR;
                    end
                end

                ST_B_START_TILE: begin
                    tile_start <= 1'b1;
                    state      <= ST_B_WAIT_TILE;
                end

                ST_B_WAIT_TILE: begin
                    if (tile_done)
                        state <= ST_B_ACCUM_TILE;
                end

                ST_B_ACCUM_TILE: begin
                    for (i = 0; i < 8; i = i + 1)
                        err_acc[i] <= err_acc[i] + $signed(tile_partial_sums[i][31:0]);

                    if (og_cnt == 3'd3) begin
                        sub_cnt <= 4'd0;
                        state   <= ST_B_RELU_ADDR;
                    end else begin
                        og_cnt <= og_cnt + 3'd1;
                        state  <= ST_B_LOAD_DELTA_O;
                    end
                end

                // Overlapped 3-stage ReLU error pipeline (0 extra cycles!):
                //   RELU_ADDR  -> mux err_acc & add symmetric rounding half-LSB
                //   RELU_WAIT  -> arithmetic shift & clamp to INT8 FF
                //   RELU_STORE -> 1-LUT ReLU gate into hidden_error_buffer
                ST_B_RELU_ADDR: begin
                    hidden_act_read_enable  <= 1'b1;
                    hidden_act_read_address <= ({27'd0, hg_cnt} << 3) + {28'd0, sub_cnt};
                    relu_rounded_reg <= (err_shift_reg == 5'd0) ? sel_err_acc_comb
                                                                : (sel_err_acc_comb + err_round_offset_comb);
                    state <= ST_B_RELU_WAIT;
                end

                ST_B_RELU_WAIT: begin
                    if (relu_shifted_comb > 32'sd127)
                        relu_clamped_reg <= 8'sd127;
                    else if (relu_shifted_comb < -32'sd127)
                        relu_clamped_reg <= -8'sd127;
                    else
                        relu_clamped_reg <= relu_shifted_comb[7:0];
                    state <= ST_B_RELU_STORE;
                end

                ST_B_RELU_STORE: begin
                    hidden_error_buffer[{hg_cnt[3:0], sub_cnt[2:0]}] <=
                        ((hidden_act_read_data == 8'd0) ||
                         ((hidden_act_read_data == 8'd255) && relu_clamped_reg[7])) ? 8'sd0 : relu_clamped_reg;

                    if (sub_cnt == 4'd7) begin
                        if (hg_cnt == 5'd15) begin
                            // Preload output-layer shift masks once before Step C!
                            rmw_is_output           <= 1'b1;
                            active_lr_shift_reg     <= out_lr_shift_reg;
                            active_lr_mask_reg      <= (out_lr_shift_reg == 5'd0) ? 24'd0 :
                                                       ((24'd1 << out_lr_shift_reg) - 24'd1);
                            active_lr_half_reg      <= (out_lr_shift_reg == 5'd0) ? 24'd0 :
                                                       (24'd1 << (out_lr_shift_reg - 5'd1));
                            active_bias_half_reg    <= (out_lr_shift_reg > 5'd14) ?
                                                       (32'sd1 <<< (out_lr_shift_reg - 5'd1)) : 32'sd0;
                            active_bias_half_m1_reg <= (out_lr_shift_reg > 5'd14) ?
                                                       ((32'sd1 <<< (out_lr_shift_reg - 5'd1)) - 32'sd1) : 32'sd0;
                            bias_cnt                <= 8'd0;
                            state                   <= ST_C_BIAS_ADDR;
                        end else begin
                            hg_cnt <= hg_cnt + 5'd1;
                            state  <= ST_B_GROUP_INIT;
                        end
                    end else begin
                        sub_cnt <= sub_cnt + 4'd1;
                        state   <= ST_B_RELU_ADDR;
                    end
                end

                // ============================================
                // STEP C1: Pipelined Output Bias Updates [0:31]
                //   ADDR  -> drive BRAM addr & latch delta
                //   WAIT  -> BRAM reads bias[bias_cnt]; add rounding offset
                //   LATCH -> capture BRAM output & barrel-shift bias_sum_q
                //   SUB   -> 33-bit subtraction
                //   WRITE -> clamp & write back to bias[bias_cnt]
                // ============================================
                ST_C_BIAS_ADDR: begin
                    output_bias_read_enable  <= 1'b1;
                    output_bias_read_address <= {24'd0, bias_cnt};
                    bias_delta_latch         <= output_error_buffer[bias_cnt[4:0]];
                    state                    <= ST_C_BIAS_WAIT;
                end

                ST_C_BIAS_WAIT: begin
                    bias_sum_q <= bias_sum_next_comb;
                    state      <= ST_C_BIAS_LATCH;
                end

                ST_C_BIAS_LATCH: begin
                    bias_read_q   <= bias_old_mux_comb;
                    bias_step_reg <= bias_sum_q >>> active_lr_shift_reg;
                    state         <= ST_C_BIAS_SUB;
                end

                ST_C_BIAS_SUB: begin
                    bias_diff33_q <= $signed({bias_read_q[31], bias_read_q}) -
                                     $signed({bias_step_reg[31], bias_step_reg});
                    state         <= ST_C_BIAS_WRITE;
                end

                ST_C_BIAS_WRITE: begin
                    output_bias_write_enable  <= 1'b1;
                    output_bias_write_address <= bias_cnt[4:0];
                    output_bias_write_data    <= bias_clamped_comb;

                    if (bias_cnt == 8'd31) begin
                        og_cnt                  <= 3'd0;
                        hg_cnt                  <= 5'd0;
                        tile_b_signed           <= 1'b0;
                        tile_outer_product_mode <= 1'b1;
                        state                   <= ST_C_TILE_DELTA;
                    end else begin
                        bias_cnt <= bias_cnt + 8'd1;
                        state    <= ST_C_BIAS_ADDR;
                    end
                end

                // ============================================
                // STEP C2: Output Weight Outer-Product Tiles
                // ============================================
                ST_C_TILE_DELTA: begin
                    for (i = 0; i < 8; i = i + 1) begin
                        tile_weight[i][0] <= output_error_buffer[{og_cnt[1:0], i[2:0]}];
                        for (j = 1; j < 8; j = j + 1)
                            tile_weight[i][j] <= 8'sd0;
                    end
                    state <= ST_C_TILE_CHECK;
                end

                ST_C_TILE_CHECK: begin
                    delta_nonzero_flag <= tile_delta_nonzero_comb;
                    if (!tile_delta_nonzero_comb) begin
                        hg_cnt <= 5'd15;
                        state  <= ST_C_NEXT_TILE;
                    end else begin
                        act_nonzero_flag <= 1'b0;
                        sub_cnt          <= 4'd0;
                        state            <= ST_C_LOAD_ACT_ADDR;
                    end
                end

                ST_C_LOAD_ACT_ADDR: begin
                    hidden_act_read_enable  <= 1'b1;
                    hidden_act_read_address <= ({27'd0, hg_cnt} << 3) + {28'd0, sub_cnt};
                    state                   <= ST_C_LOAD_ACT_WAIT;
                end

                ST_C_LOAD_ACT_WAIT: begin
                    state <= ST_C_LOAD_ACT_SAVE;
                end

                ST_C_LOAD_ACT_SAVE: begin
                    tile_activation[sub_cnt[2:0]] <= hidden_act_read_data;
                    if (hidden_act_read_data != 8'd0)
                        act_nonzero_flag <= 1'b1;

                    if (sub_cnt == 4'd7) begin
                        if (!(act_nonzero_flag || (hidden_act_read_data != 8'd0)))
                            state <= ST_C_NEXT_TILE;
                        else
                            state <= ST_C_START_TILE;
                    end else begin
                        sub_cnt <= sub_cnt + 4'd1;
                        state   <= ST_C_LOAD_ACT_ADDR;
                    end
                end

                ST_C_START_TILE: begin
                    tile_start <= 1'b1;
                    state      <= ST_C_WAIT_TILE;
                end

                ST_C_WAIT_TILE: begin
                    if (tile_done) begin
                        col_cnt <= 4'd0;
                        state   <= ST_C_RMW_READ_ADDR;
                    end
                end

                ST_C_RMW_READ_ADDR: begin
                    current_out_addr           <= ({6'd0, og_cnt} << 7) + ({4'd0, hg_cnt} << 3) + {5'd0, col_cnt};
                    output_weight_read_enable  <= 8'hFF;
                    output_weight_read_address <= ({29'd0, og_cnt} << 7) + ({27'd0, hg_cnt} << 3) + {28'd0, col_cnt};
                    state                      <= ST_C_RMW_READ_WAIT;
                end

                ST_C_RMW_READ_WAIT: begin
                    state <= ST_C_RMW_READ_LATCH;
                end

                ST_C_RMW_READ_LATCH: begin
                    for (i = 0; i < 8; i = i + 1)
                        old_w_latch[i] <= output_weight_read_data[i];
                    row_cnt <= 4'd0;
                    state   <= ST_RMW_P0_MUX;
                end

                ST_C_NEXT_TILE: begin
                    if (hg_cnt == 5'd15) begin
                        hg_cnt <= 5'd0;
                        if (og_cnt == 3'd3) begin
                            // Preload hidden-layer shift masks once before Step D!
                            rmw_is_output           <= 1'b0;
                            active_lr_shift_reg     <= hid_lr_shift_reg;
                            active_lr_mask_reg      <= (hid_lr_shift_reg == 5'd0) ? 24'd0 :
                                                       ((24'd1 << hid_lr_shift_reg) - 24'd1);
                            active_lr_half_reg      <= (hid_lr_shift_reg == 5'd0) ? 24'd0 :
                                                       (24'd1 << (hid_lr_shift_reg - 5'd1));
                            active_bias_half_reg    <= (hid_lr_shift_reg > 5'd14) ?
                                                       (32'sd1 <<< (hid_lr_shift_reg - 5'd1)) : 32'sd0;
                            active_bias_half_m1_reg <= (hid_lr_shift_reg > 5'd14) ?
                                                       ((32'sd1 <<< (hid_lr_shift_reg - 5'd1)) - 32'sd1) : 32'sd0;
                            bias_cnt                <= 8'd0;
                            state                   <= ST_D_BIAS_ADDR;
                        end else begin
                            og_cnt <= og_cnt + 3'd1;
                            state  <= ST_C_TILE_DELTA;
                        end
                    end else begin
                        hg_cnt           <= hg_cnt + 5'd1;
                        act_nonzero_flag <= 1'b0;
                        sub_cnt          <= 4'd0;
                        state            <= ST_C_LOAD_ACT_ADDR;
                    end
                end

                // ============================================
                // STEP D1: Pipelined Hidden Bias Updates [0:127]
                //   ADDR  -> drive BRAM addr & latch delta
                //   WAIT  -> BRAM reads bias[bias_cnt]; add rounding offset
                //   LATCH -> capture BRAM output & barrel-shift bias_sum_q
                //   SUB   -> 33-bit subtraction
                //   WRITE -> clamp & write back to bias[bias_cnt]
                // ============================================
                ST_D_BIAS_ADDR: begin
                    hidden_bias_read_enable  <= 1'b1;
                    hidden_bias_read_address <= {24'd0, bias_cnt};
                    bias_delta_latch         <= hidden_error_buffer[bias_cnt[6:0]];
                    state                    <= ST_D_BIAS_WAIT;
                end

                ST_D_BIAS_WAIT: begin
                    bias_sum_q <= bias_sum_next_comb;
                    state      <= ST_D_BIAS_LATCH;
                end

                ST_D_BIAS_LATCH: begin
                    bias_read_q   <= bias_old_mux_comb;
                    bias_step_reg <= bias_sum_q >>> active_lr_shift_reg;
                    state         <= ST_D_BIAS_SUB;
                end

                ST_D_BIAS_SUB: begin
                    bias_diff33_q <= $signed({bias_read_q[31], bias_read_q}) -
                                     $signed({bias_step_reg[31], bias_step_reg});
                    state         <= ST_D_BIAS_WRITE;
                end

                ST_D_BIAS_WRITE: begin
                    hidden_bias_write_enable  <= 1'b1;
                    hidden_bias_write_address <= bias_cnt[6:0];
                    hidden_bias_write_data    <= bias_clamped_comb;

                    if (bias_cnt == 8'd127) begin
                        hg_cnt                  <= 5'd0;
                        fg_cnt                  <= 7'd0;
                        tile_b_signed           <= 1'b0;
                        tile_outer_product_mode <= 1'b1;
                        state                   <= ST_D_TILE_DELTA;
                    end else begin
                        bias_cnt <= bias_cnt + 8'd1;
                        state    <= ST_D_BIAS_ADDR;
                    end
                end

                // ============================================
                // STEP D2: Hidden Weight Outer-Product Tiles
                // ============================================
                ST_D_TILE_DELTA: begin
                    for (i = 0; i < 8; i = i + 1) begin
                        tile_weight[i][0] <= hidden_error_buffer[{hg_cnt[3:0], i[2:0]}];
                        for (j = 1; j < 8; j = j + 1)
                            tile_weight[i][j] <= 8'sd0;
                    end
                    state <= ST_D_TILE_CHECK;
                end

                ST_D_TILE_CHECK: begin
                    delta_nonzero_flag <= tile_delta_nonzero_comb;
                    if (!tile_delta_nonzero_comb) begin
                        fg_cnt <= 7'd97;
                        state  <= ST_D_NEXT_TILE;
                    end else begin
                        act_nonzero_flag <= 1'b0;
                        sub_cnt          <= 4'd0;
                        state            <= ST_D_LOAD_ACT_ADDR;
                    end
                end

                ST_D_LOAD_ACT_ADDR: begin
                    input_act_read_enable  <= 1'b1;
                    input_act_read_address <= ({25'd0, fg_cnt} << 3) + {28'd0, sub_cnt};
                    state                  <= ST_D_LOAD_ACT_WAIT;
                end

                ST_D_LOAD_ACT_WAIT: begin
                    state <= ST_D_LOAD_ACT_SAVE;
                end

                ST_D_LOAD_ACT_SAVE: begin
                    tile_activation[sub_cnt[2:0]] <= input_act_read_data;
                    if (input_act_read_data != 8'd0)
                        act_nonzero_flag <= 1'b1;

                    if (sub_cnt == 4'd7) begin
                        if (!(act_nonzero_flag || (input_act_read_data != 8'd0)))
                            state <= ST_D_NEXT_TILE;
                        else
                            state <= ST_D_START_TILE;
                    end else begin
                        sub_cnt <= sub_cnt + 4'd1;
                        state   <= ST_D_LOAD_ACT_ADDR;
                    end
                end

                ST_D_START_TILE: begin
                    tile_start <= 1'b1;
                    state      <= ST_D_WAIT_TILE;
                end

                ST_D_WAIT_TILE: begin
                    if (tile_done) begin
                        col_cnt <= 4'd0;
                        state   <= ST_D_RMW_READ_ADDR;
                    end
                end

                ST_D_RMW_READ_ADDR: begin
                    current_hid_addr           <= hg_times_784 + ({7'd0, fg_cnt} << 3) + {10'd0, col_cnt};
                    hidden_weight_read_enable  <= 8'hFF;
                    hidden_weight_read_address <= {18'd0, hg_times_784} + ({25'd0, fg_cnt} << 3) + {28'd0, col_cnt};
                    state                      <= ST_D_RMW_READ_WAIT;
                end

                ST_D_RMW_READ_WAIT: begin
                    state <= ST_D_RMW_READ_LATCH;
                end

                ST_D_RMW_READ_LATCH: begin
                    for (i = 0; i < 8; i = i + 1)
                        old_w_latch[i] <= hidden_weight_read_data[i];
                    row_cnt <= 4'd0;
                    state   <= ST_RMW_P0_MUX;
                end

                ST_D_NEXT_TILE: begin
                    if (fg_cnt == 7'd97) begin
                        fg_cnt <= 7'd0;
                        if (hg_cnt == 5'd15) begin
                            busy_reg <= 1'b0;
                            state    <= ST_FINISHED;
                        end else begin
                            hg_cnt <= hg_cnt + 5'd1;
                            state  <= ST_D_TILE_DELTA;
                        end
                    end else begin
                        fg_cnt           <= fg_cnt + 7'd1;
                        act_nonzero_flag <= 1'b0;
                        sub_cnt          <= 4'd0;
                        state            <= ST_D_LOAD_ACT_ADDR;
                    end
                end

                // ============================================
                // SHARED 4-STAGE WEIGHT UPDATE PIPELINE
                // ============================================
                ST_RMW_P0_MUX: begin
                    pipe_grad_reg  <= $signed(tile_outer_products[row_cnt[2:0]][col_cnt[2:0]][16:0]);
                    pipe_old_w_reg <= old_w_latch[row_cnt[2:0]];
                    state          <= ST_RMW_P1_ABS;
                end

                ST_RMW_P1_ABS: begin
                    pipe_is_neg_reg   <= pipe_grad_reg[16];
                    pipe_mag_reg      <= pipe_grad_reg[16] ? (-pipe_grad_reg[15:0]) : pipe_grad_reg[15:0];
                    pipe_rand24_reg   <= lfsr_reg & active_lr_mask_reg;
                    // LR-coupled stochastic L2 decay:
                    //   lr_shift <= 13 -> |w|/2^19, lr_shift == 14 -> |w|/2^20, lr_shift >= 15 -> OFF
                    pipe_l2_decay_reg <= l2_enable_reg && l2_lr_gate_comb && l2_base_hit_comb;
                    state             <= ST_RMW_P2_SHIFT;
                end

                ST_RMW_P2_SHIFT: begin
                    pipe_step_base_reg <= (w_int_part_comb > 16'd255) ? 9'd255 :
                                          {1'b0, w_int_part_comb[7:0]};
                    pipe_round_up_reg  <= w_round_up_comb;
                    state              <= ST_RMW_P3_WRITE;
                end

                ST_RMW_P3_WRITE: begin
                    if (rmw_is_output) begin
                        output_weight_write_enable  <= 1'b1;
                        output_weight_write_bank    <= row_cnt[2:0];
                        output_weight_write_address <= current_out_addr;
                        output_weight_write_data    <= w_clamped_comb;
                    end else begin
                        hidden_weight_write_enable  <= 1'b1;
                        hidden_weight_write_bank    <= row_cnt[2:0];
                        hidden_weight_write_address <= current_hid_addr;
                        hidden_weight_write_data    <= w_clamped_comb;
                    end

                    if (row_cnt == 4'd7) begin
                        if (col_cnt == 4'd7)
                            state <= rmw_is_output ? ST_C_NEXT_TILE : ST_D_NEXT_TILE;
                        else begin
                            col_cnt <= col_cnt + 4'd1;
                            state   <= rmw_is_output ? ST_C_RMW_READ_ADDR : ST_D_RMW_READ_ADDR;
                        end
                    end else begin
                        row_cnt <= row_cnt + 4'd1;
                        state   <= ST_RMW_P0_MUX;
                    end
                end

                // ============================================
                // HARDWARE RANDOM WEIGHT & ZERO BIAS INIT
                //   Sweeps all 32 out biases, 128 hid biases,
                //   4,096 out weights, and 100,352 hid weights.
                // ============================================
                ST_INIT_OUT_BIAS: begin
                    output_bias_write_enable  <= 1'b1;
                    output_bias_write_address <= bias_cnt[4:0];
                    output_bias_write_data    <= 32'sd0;
                    if (bias_cnt == 8'd31) begin
                        bias_cnt <= 8'd0;
                        state    <= ST_INIT_HID_BIAS;
                    end else begin
                        bias_cnt <= bias_cnt + 8'd1;
                    end
                end

                ST_INIT_HID_BIAS: begin
                    hidden_bias_write_enable  <= 1'b1;
                    hidden_bias_write_address <= bias_cnt[6:0];
                    hidden_bias_write_data    <= 32'sd0;
                    if (bias_cnt == 8'd127) begin
                        current_out_addr <= 9'd0;
                        row_cnt          <= 4'd0;
                        state            <= ST_INIT_OUT_W;
                    end else begin
                        bias_cnt <= bias_cnt + 8'd1;
                    end
                end

                ST_INIT_OUT_W: begin
                    output_weight_write_enable  <= 1'b1;
                    output_weight_write_bank    <= row_cnt[2:0];
                    output_weight_write_address <= current_out_addr;
                    output_weight_write_data    <= rand_init_weight_comb;
                    if (row_cnt == 4'd7) begin
                        row_cnt <= 4'd0;
                        if (current_out_addr == 9'd511) begin
                            current_hid_addr <= 14'd0;
                            state            <= ST_INIT_HID_W;
                        end else begin
                            current_out_addr <= current_out_addr + 9'd1;
                        end
                    end else begin
                        row_cnt <= row_cnt + 4'd1;
                    end
                end

                ST_INIT_HID_W: begin
                    hidden_weight_write_enable  <= 1'b1;
                    hidden_weight_write_bank    <= row_cnt[2:0];
                    hidden_weight_write_address <= current_hid_addr;
                    hidden_weight_write_data    <= rand_init_weight_comb;
                    if (row_cnt == 4'd7) begin
                        row_cnt <= 4'd0;
                        if (current_hid_addr == 14'd12543) begin
                            busy_reg <= 1'b0;
                            state    <= ST_FINISHED;
                        end else begin
                            current_hid_addr <= current_hid_addr + 14'd1;
                        end
                    end else begin
                        row_cnt <= row_cnt + 4'd1;
                    end
                end

                ST_FINISHED: begin
                    busy_reg <= 1'b0;
                    state    <= ST_IDLE;
                end

                default: begin
                    busy_reg <= 1'b0;
                    state    <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
