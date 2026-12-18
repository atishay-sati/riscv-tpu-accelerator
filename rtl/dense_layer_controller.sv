
`timescale 1ns / 1ps

module dense_layer_controller #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32,
    parameter ADDR_WIDTH = 32
)(
    input logic clk,
    input logic reset,
    input logic start,

    // ========================================================
    // LAYER CONFIGURATION
    // ========================================================

    input logic [ADDR_WIDTH-1:0] input_features,
    input logic [ADDR_WIDTH-1:0] output_neurons,

    // ========================================================
    // EIGHT-BANK WEIGHT MEMORY INTERFACE
    // ========================================================

    // Each bit enables one weight bank.
    // All eight banks are read simultaneously.

    output logic [7:0] weight_bank_read_enable,

    // Shared address for all eight banks.
    output logic [ADDR_WIDTH-1:0] weight_bank_address,

    // One signed INT8 weight returned from each bank.
    input logic signed [DATA_WIDTH-1:0]
        weight_bank_data [0:7],

    // ========================================================
    // ACTIVATION MEMORY INTERFACE
    // ========================================================

    output logic activation_read_enable,
    output logic [ADDR_WIDTH-1:0] activation_address,
    input logic [DATA_WIDTH-1:0] activation_data,

    // ========================================================
    // BIAS MEMORY INTERFACE
    // ========================================================

    output logic bias_read_enable,
    output logic [ADDR_WIDTH-1:0] bias_address,
    input logic signed [ACC_WIDTH-1:0] bias_data,

    // ========================================================
    // QUANTIZATION PARAMETER MEMORY INTERFACE
    // ========================================================

    output logic multiplier_read_enable,
    output logic [ADDR_WIDTH-1:0] multiplier_address,
    input logic signed [31:0] multiplier_data,

    output logic shift_read_enable,
    output logic [ADDR_WIDTH-1:0] shift_address,
    input logic signed [7:0] shift_data,

    // ========================================================
    // OUTPUT QUANTIZATION SETTINGS
    // ========================================================

    input logic signed [7:0] output_zero_point,
    input logic relu_enable,

    // ========================================================
    // RESULT HANDSHAKE
    // ========================================================

    output logic result_valid,
    input logic result_ready,

    // ========================================================
    // RESULT OUTPUT INTERFACE
    // ========================================================

    output logic result_write_enable,
    output logic [ADDR_WIDTH-1:0] result_address,
    output logic signed [7:0] result_data,

    output logic busy,
    output logic done,

    // ========================================================
    // SHARED SYSTOLIC ARRAY INTERFACE
    // ========================================================

    output logic tile_start,

    output logic signed [DATA_WIDTH-1:0]
        shared_weight_tile [0:7][0:7],

    output logic [DATA_WIDTH-1:0]
        shared_activation_tile [0:7],

    input logic signed [ACC_WIDTH+2:0]
        shared_partial_sums [0:7],

    input logic shared_tile_done
);

    // ========================================================
    // FSM STATES
    // ========================================================

    localparam IDLE              = 5'd0;
    localparam LOAD_ACT_ADDR     = 5'd1;
    localparam LOAD_ACT_WAIT     = 5'd2;
    localparam LOAD_ACT_SAVE     = 5'd3;
    localparam LOAD_W_ADDR       = 5'd4;
    localparam LOAD_W_WAIT       = 5'd5;
    localparam LOAD_W_SAVE       = 5'd6;
    localparam LOAD_PARAM_ADDR   = 5'd7;
    localparam LOAD_PARAM_WAIT   = 5'd8;
    localparam LOAD_PARAM_SAVE   = 5'd9;
    localparam START_TILE        = 5'd10;
    localparam WAIT_TILE         = 5'd11;
    localparam ACCUMULATE        = 5'd12;
    localparam REQUANTIZE        = 5'd13;
    localparam WRITE_RESULTS     = 5'd14;
    localparam FINISHED          = 5'd15;
    localparam WAIT_REQUANTIZE   = 5'd16;
    localparam START_REQUANTIZER = 5'd17;
    localparam ADD_BIAS_HIGH     = 5'd18;

    logic [4:0] state;

    // ========================================================
    // CONFIGURATION REGISTERS
    // ========================================================

    logic [ADDR_WIDTH-1:0] features_reg;
    logic [ADDR_WIDTH-1:0] neurons_reg;

    logic [ADDR_WIDTH-1:0] feature_base;
    logic [ADDR_WIDTH-1:0] neuron_base;

    logic [ADDR_WIDTH-1:0] feature_tiles;
    logic [ADDR_WIDTH-1:0] neuron_groups;

    logic [ADDR_WIDTH-1:0] feature_tile_count;
    logic [ADDR_WIDTH-1:0] neuron_group_count;

    // ========================================================
    // COUNTERS & ZERO-TILE SPARSITY MASK
    // ========================================================

    logic [6:0] load_count;
    logic [3:0] output_count;
    logic [2:0] requantize_count;

    // Tracks whether any of the 8 activations in the current tile is non-zero,
    // and caches all-zero tile flags from neuron group 0 (up to 128 tiles =
    // 1,024 features) so groups 1..N skip zero tiles in 1 clock cycle!
    logic         act_tile_nonzero;
    logic [127:0] tile_zero_mask_reg;
    logic [7:0]   clamped_act_comb;

    assign clamped_act_comb =
        ((feature_base + load_count) < features_reg) ? activation_data : 8'd0;

    // ========================================================
    // LOCAL TILE STORAGE
    // ========================================================

    logic signed [DATA_WIDTH-1:0] weight_tile [0:7][0:7];

    logic [DATA_WIDTH-1:0] activation_tile [0:7];

    logic signed [ACC_WIDTH-1:0] bias_tile [0:7];

    logic signed [31:0] multiplier_tile [0:7];

    logic signed [7:0] shift_tile [0:7];

    logic signed [ACC_WIDTH-1:0] accumulators [0:7];

    // ========================================================
    // SHARED REQUANTIZATION DATAPATH
    // ========================================================

    logic signed [31:0] selected_multiplier;
    logic signed [7:0] selected_shift;

    logic signed [7:0] selected_requantized_result;

    // ========================================================
    // SPLIT BIAS ADDITION PIPELINE
    // ========================================================

    logic [16:0] bias_low_sum_reg;

    logic [15:0] accumulator_high_reg;
    logic [15:0] bias_high_reg;

    logic [16:0] selected_bias_high_sum;

    logic signed [31:0] biased_accumulator_reg;

    logic signed [31:0] multiplier_reg;
    logic signed [7:0] shift_reg;

    logic requantizer_start;
    logic requantizer_done;

    // ========================================================
    // RESULT STORAGE
    // ========================================================

    logic signed [7:0] result_buffer [0:7];

    // ========================================================
    // LOOP VARIABLES
    // ========================================================

    integer i;
    integer j;
    integer tile_row;
    integer tile_col;

    // ========================================================
    // TILE DATA OUTPUT
    // ========================================================

    always_comb begin

        for (tile_row = 0; tile_row < 8; tile_row = tile_row + 1) begin

            shared_activation_tile[tile_row] =
                activation_tile[tile_row];

            for (tile_col = 0; tile_col < 8; tile_col = tile_col + 1) begin

                shared_weight_tile[tile_row][tile_col] =
                    weight_tile[tile_row][tile_col];

            end

        end

    end

    // ========================================================
    // SELECT CURRENT REQUANTIZATION PARAMETERS
    // ========================================================

    always_comb begin

        selected_multiplier =
            multiplier_tile[requantize_count];

        selected_shift =
            shift_tile[requantize_count];

    end

    // ========================================================
    // UPPER HALF OF BIAS ADDITION
    // ========================================================

    always_comb begin

        selected_bias_high_sum =
            {1'b0, accumulator_high_reg} +
            {1'b0, bias_high_reg} +
            bias_low_sum_reg[16];

    end

    // ========================================================
    // SHARED SEQUENTIAL REQUANTIZER
    // ========================================================

    requantize_int8 shared_requantizer (

        .clk(clk),
        .reset(reset),
        .start(requantizer_start),

        .accumulator(biased_accumulator_reg),
        .multiplier(multiplier_reg),
        .shift(shift_reg),

        .output_zero_point(output_zero_point),
        .relu(relu_enable),

        .result(selected_requantized_result),
        .done(requantizer_done)

    );

    // ========================================================
    // RESULT HANDSHAKE OUTPUTS
    // ========================================================

    assign result_valid =
        (state == WRITE_RESULTS) &&
        ((neuron_base + output_count) < neurons_reg);

    assign result_write_enable =
        result_valid && result_ready;

    assign result_address =
        neuron_base + output_count;

    assign result_data =
        result_buffer[output_count];

    // ========================================================
    // MAIN CONTROLLER
    // ========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            // ------------------------------------------------
            // RESET CONTROLLER
            // ------------------------------------------------

            state <= IDLE;

            busy <= 0;
            done <= 0;

            weight_bank_read_enable <= 8'b00000000;
            weight_bank_address <= 0;

            activation_read_enable <= 0;
            bias_read_enable <= 0;
            multiplier_read_enable <= 0;
            shift_read_enable <= 0;

            activation_address <= 0;
            bias_address <= 0;
            multiplier_address <= 0;
            shift_address <= 0;

            tile_start <= 0;

            requantizer_start <= 0;

            biased_accumulator_reg <= 0;
            multiplier_reg <= 0;
            shift_reg <= 0;

            bias_low_sum_reg <= 0;
            accumulator_high_reg <= 0;
            bias_high_reg <= 0;

            features_reg <= 0;
            neurons_reg <= 0;

            feature_base <= 0;
            neuron_base <= 0;

            feature_tiles <= 0;
            neuron_groups <= 0;

            feature_tile_count <= 0;
            neuron_group_count <= 0;

            load_count <= 0;
            output_count <= 0;
            requantize_count <= 0;
            act_tile_nonzero <= 1'b0;
            tile_zero_mask_reg <= 128'd0;

            for (i = 0; i < 8; i = i + 1) begin

                bias_tile[i] <= 0;
                multiplier_tile[i] <= 0;
                shift_tile[i] <= 0;

                accumulators[i] <= 0;
                result_buffer[i] <= 0;

                activation_tile[i] <= 0;

                for (j = 0; j < 8; j = j + 1) begin

                    weight_tile[i][j] <= 0;

                end

            end

        end

        else begin

            // ------------------------------------------------
            // DEFAULT ONE-CYCLE CONTROL SIGNALS
            // ------------------------------------------------

            done <= 0;

            tile_start <= 0;

            weight_bank_read_enable <= 8'b00000000;

            activation_read_enable <= 0;
            bias_read_enable <= 0;
            multiplier_read_enable <= 0;
            shift_read_enable <= 0;

            requantizer_start <= 0;

            // =================================================
            // FSM
            // =================================================

            case (state)

                // =============================================
                // IDLE
                // =============================================

                IDLE: begin

                    busy <= 0;

                    if (start &&
                        input_features != 0 &&
                        output_neurons != 0) begin

                        features_reg <= input_features;
                        neurons_reg <= output_neurons;

                        feature_tiles <= (input_features + 7) / 8;
                        neuron_groups <= (output_neurons + 7) / 8;

                        feature_base <= 0;
                        neuron_base <= 0;

                        feature_tile_count <= 0;
                        neuron_group_count <= 0;

                        load_count <= 0;
                        output_count <= 0;
                        requantize_count <= 0;
                        act_tile_nonzero <= 1'b0;
                        tile_zero_mask_reg <= 128'd0;

                        busy <= 1;

                        state <= LOAD_PARAM_ADDR;

                    end

                end

                // =============================================
                // LOAD PER-NEURON PARAMETERS
                // =============================================

                LOAD_PARAM_ADDR: begin

                    bias_read_enable <= 1;
                    multiplier_read_enable <= 1;
                    shift_read_enable <= 1;

                    bias_address <= neuron_base + load_count;
                    multiplier_address <= neuron_base + load_count;
                    shift_address <= neuron_base + load_count;

                    state <= LOAD_PARAM_WAIT;

                end

                LOAD_PARAM_WAIT: begin

                    state <= LOAD_PARAM_SAVE;

                end

                LOAD_PARAM_SAVE: begin

                    if ((neuron_base + load_count) < neurons_reg) begin

                        bias_tile[load_count] <= bias_data;
                        multiplier_tile[load_count] <= multiplier_data;
                        shift_tile[load_count] <= shift_data;

                    end

                    else begin

                        bias_tile[load_count] <= 0;
                        multiplier_tile[load_count] <= 0;
                        shift_tile[load_count] <= 0;

                    end

                    if (load_count == 7) begin

                        load_count <= 0;

                        for (i = 0; i < 8; i = i + 1)
                            accumulators[i] <= 0;

                        feature_base <= 0;
                        feature_tile_count <= 0;

                        state <= LOAD_ACT_ADDR;

                    end

                    else begin

                        load_count <= load_count + 1;
                        state <= LOAD_PARAM_ADDR;

                    end

                end

                // =============================================
                // LOAD ACTIVATION ADDRESS (WITH 1-CYCLE ZERO SKIP)
                // =============================================

                LOAD_ACT_ADDR: begin

                    if ((load_count == 7'd0) &&
                        (neuron_group_count != 0) &&
                        (feature_tile_count < 32'd128) &&
                        tile_zero_mask_reg[feature_tile_count[6:0]]) begin

                        // Group 0 already proved all 8 activations in this tile
                        // are zero -> skip all 71 tile cycles in 1 clock!
                        if (feature_tile_count + 1 < feature_tiles) begin
                            feature_tile_count <= feature_tile_count + 1;
                            feature_base       <= feature_base + 8;
                            load_count         <= 0;
                            act_tile_nonzero   <= 1'b0;
                            state              <= LOAD_ACT_ADDR;
                        end else begin
                            requantize_count <= 0;
                            state            <= REQUANTIZE;
                        end

                    end else begin

                        if (load_count == 7'd0)
                            act_tile_nonzero <= 1'b0;

                        activation_read_enable <= 1;

                        activation_address <= feature_base + load_count;

                        state <= LOAD_ACT_WAIT;

                    end

                end

                LOAD_ACT_WAIT: begin

                    state <= LOAD_ACT_SAVE;

                end

                // =============================================
                // SAVE ACTIVATION & SKIP ZERO TILES
                // =============================================

                LOAD_ACT_SAVE: begin

                    activation_tile[load_count] <= clamped_act_comb;

                    if (clamped_act_comb != 8'd0)
                        act_tile_nonzero <= 1'b1;

                    if (load_count == 7) begin

                        load_count <= 0;

                        if (!(act_tile_nonzero || (clamped_act_comb != 8'd0))) begin

                            // Record zero-tile flag during group 0 for groups 1..N
                            if ((neuron_group_count == 0) &&
                                (feature_tile_count < 32'd128)) begin
                                tile_zero_mask_reg[feature_tile_count[6:0]] <= 1'b1;
                            end

                            // W * 0 == 0 -> skip weight read & systolic array!
                            if (feature_tile_count + 1 < feature_tiles) begin
                                feature_tile_count <= feature_tile_count + 1;
                                feature_base       <= feature_base + 8;
                                act_tile_nonzero   <= 1'b0;
                                state              <= LOAD_ACT_ADDR;
                            end else begin
                                requantize_count <= 0;
                                state            <= REQUANTIZE;
                            end

                        end else begin

                            state <= LOAD_W_ADDR;

                        end

                    end

                    else begin

                        load_count <= load_count + 1;
                        state <= LOAD_ACT_ADDR;

                    end

                end

                // =============================================
                // LOAD WEIGHT ADDRESS FROM ALL EIGHT BANKS
                // =============================================

                LOAD_W_ADDR: begin

                    weight_bank_read_enable <= 8'b11111111;

                    weight_bank_address <=
                        (neuron_base / 8) * features_reg
                        + feature_base
                        + load_count;

                    state <= LOAD_W_WAIT;

                end

                LOAD_W_WAIT: begin

                    state <= LOAD_W_SAVE;

                end

                // =============================================
                // SAVE EIGHT WEIGHTS INTO ONE TILE COLUMN
                // =============================================

                LOAD_W_SAVE: begin

                    for (i = 0; i < 8; i = i + 1) begin

                        if (((neuron_base + i) < neurons_reg) &&
                            ((feature_base + load_count) < features_reg)) begin

                            weight_tile[i][load_count] <=
                                weight_bank_data[i];

                        end

                        else begin

                            weight_tile[i][load_count] <= 0;

                        end

                    end

                    if (load_count == 7) begin

                        load_count <= 0;

                        state <= START_TILE;

                    end

                    else begin

                        load_count <= load_count + 1;

                        state <= LOAD_W_ADDR;

                    end

                end

                // =============================================
                // START SHARED SYSTOLIC TILE
                // =============================================

                START_TILE: begin

                    tile_start <= 1;

                    state <= WAIT_TILE;

                end

                // =============================================
                // WAIT FOR TILE COMPLETION
                // =============================================

                WAIT_TILE: begin

                    if (shared_tile_done)
                        state <= ACCUMULATE;

                end

                // =============================================
                // ACCUMULATE TILE PARTIAL SUMS
                // =============================================

                ACCUMULATE: begin

                    for (i = 0; i < 8; i = i + 1) begin

                        accumulators[i] <=
                            accumulators[i] + shared_partial_sums[i];

                    end

                    if (feature_tile_count + 1 < feature_tiles) begin

                        feature_tile_count <= feature_tile_count + 1;

                        feature_base <= feature_base + 8;

                        load_count <= 0;

                        state <= LOAD_ACT_ADDR;

                    end

                    else begin

                        requantize_count <= 0;

                        state <= REQUANTIZE;

                    end

                end

                // =============================================
                // FIRST STAGE OF BIAS ADDITION
                // =============================================

                REQUANTIZE: begin

                    bias_low_sum_reg <=
                        {1'b0, accumulators[requantize_count][15:0]} +
                        {1'b0, bias_tile[requantize_count][15:0]};

                    accumulator_high_reg <=
                        accumulators[requantize_count][31:16];

                    bias_high_reg <=
                        bias_tile[requantize_count][31:16];

                    multiplier_reg <= selected_multiplier;

                    shift_reg <= selected_shift;

                    state <= ADD_BIAS_HIGH;

                end

                // =============================================
                // SECOND STAGE OF BIAS ADDITION
                // =============================================

                ADD_BIAS_HIGH: begin

                    biased_accumulator_reg <= {
                        selected_bias_high_sum[15:0],
                        bias_low_sum_reg[15:0]
                    };

                    state <= START_REQUANTIZER;

                end

                // =============================================
                // START SHARED REQUANTIZER
                // =============================================

                START_REQUANTIZER: begin

                    requantizer_start <= 1;

                    state <= WAIT_REQUANTIZE;

                end

                // =============================================
                // WAIT FOR REQUANTIZER
                // =============================================

                WAIT_REQUANTIZE: begin

                    if (requantizer_done) begin

                        result_buffer[requantize_count] <=
                            selected_requantized_result;

                        if (requantize_count == 7) begin

                            requantize_count <= 0;
                            output_count <= 0;

                            state <= WRITE_RESULTS;

                        end

                        else begin

                            requantize_count <= requantize_count + 1;

                            state <= REQUANTIZE;

                        end

                    end

                end

                // =============================================
                // WRITE COMPLETED NEURON RESULTS
                // =============================================

                WRITE_RESULTS: begin

                    if (result_valid && result_ready) begin

                        if (output_count == 7) begin

                            if (neuron_group_count + 1 < neuron_groups) begin

                                neuron_group_count <= neuron_group_count + 1;
                                neuron_base <= neuron_base + 8;

                                feature_base <= 0;
                                feature_tile_count <= 0;
                                load_count <= 0;

                                // Reset output position for the next group.
                                output_count <= 0;

                                state <= LOAD_PARAM_ADDR;

                            end

                            else begin

                                state <= FINISHED;

                            end

                        end

                        else begin

                            output_count <= output_count + 1;

                        end

                    end

                    else if (!result_valid) begin

                        // The current group contains fewer than eight
                        // valid neurons. All valid results have been
                        // written, so move to the next group or finish.

                        if (neuron_group_count + 1 < neuron_groups) begin

                            neuron_group_count <= neuron_group_count + 1;
                            neuron_base <= neuron_base + 8;

                            feature_base <= 0;
                            feature_tile_count <= 0;
                            load_count <= 0;

                            // Reset output position for the next group.
                            output_count <= 0;

                            state <= LOAD_PARAM_ADDR;

                        end

                        else begin

                            state <= FINISHED;

                        end

                    end

                end

                // =============================================
                // FINISHED
                // =============================================

                FINISHED: begin

                    busy <= 0;

                    done <= 1;

                    state <= IDLE;

                end

                // =============================================
                // DEFAULT
                // =============================================

                default: begin

                    state <= IDLE;

                    busy <= 0;

                end

            endcase

        end

    end

endmodule
