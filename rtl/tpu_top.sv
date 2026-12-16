
`timescale 1ns / 1ps

module tpu_top #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32,
    parameter ADDR_WIDTH = 32,

    // --------------------------------------------------------
    // ORIGINAL MEMORY FILE LOCATIONS
    // --------------------------------------------------------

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

    // Set to 1 for file-based simulation.
    // Set to 0 when UART supplies the image.
    parameter bit LOAD_INPUT_FROM_FILE = 1'b1,

    parameter OUTPUT_WEIGHTS_FILE =
        "mem_files/output_layer_test/output_weights.mem",

    parameter OUTPUT_BIASES_FILE =
        "mem_files/output_layer_test/output_biases.mem",

    parameter OUTPUT_MULTIPLIERS_FILE =
        "mem_files/output_layer_test/output_multipliers.mem",

    parameter OUTPUT_SHIFTS_FILE =
        "mem_files/output_layer_test/output_shifts.mem"

)(
    input  logic clk,
    input  logic reset,
    input  logic start,

    // External input image write interface.
    input  logic        input_write_enable,
    input  logic [9:0]  input_write_address,
    input  logic [7:0]  input_write_data,

    // ========================================================
    // RUNTIME TRAINING MEMORY WRITE INTERFACES
    // ========================================================

    // Hidden weight write interface.
    // One weight is written per clock cycle.
    // Bank selects one of the eight hidden weight banks.

    input logic hidden_weight_write_enable,
    input logic [2:0] hidden_weight_write_bank,
    input logic [13:0] hidden_weight_write_address,
    input logic signed [7:0] hidden_weight_write_data,

    // Output weight write interface.

    input logic output_weight_write_enable,
    input logic [2:0] output_weight_write_bank,
    input logic [8:0] output_weight_write_address,
    input logic signed [7:0] output_weight_write_data,

    // Hidden bias write interface.

    input logic hidden_bias_write_enable,
    input logic [6:0] hidden_bias_write_address,
    input logic signed [31:0] hidden_bias_write_data,

    // Output bias write interface.

    input logic output_bias_write_enable,
    input logic [4:0] output_bias_write_address,
    input logic signed [31:0] output_bias_write_data,

    // Final predicted class.
    output logic [4:0] predicted_class,

    // TPU status.
    output logic busy,
    output logic done,

    // Number of clock cycles used by the last inference.
    output logic [31:0] inference_cycles
);


    // ========================================================
    // NETWORK CONFIGURATION
    // ========================================================

    localparam INPUT_FEATURES  = 784;
    localparam HIDDEN_NEURONS  = 128;
    localparam OUTPUT_CLASSES = 32;


    // ========================================================
    // TOP-LEVEL FSM
    // ========================================================

    localparam IDLE         = 3'd0;
    localparam START_HIDDEN = 3'd1;
    localparam WAIT_HIDDEN  = 3'd2;
    localparam START_OUTPUT = 3'd3;
    localparam WAIT_OUTPUT  = 3'd4;
    localparam FIND_MAX     = 3'd5;
    localparam FINISHED     = 3'd6;

    logic [2:0] state;

    logic hidden_start;
    logic output_start;

    logic hidden_done;
    logic output_done;


    // ========================================================
    // HARDWARE INFERENCE CYCLE COUNTER
    // ========================================================

    logic [31:0] inference_cycle_counter;

    assign inference_cycles = inference_cycle_counter;


    // ========================================================
    // SHARED SYSTOLIC ARRAY INTERFACE
    // ========================================================

    logic hidden_tile_start;
    logic output_tile_start;

    logic shared_tile_start;
    logic shared_tile_done;
    logic shared_tile_busy;

    logic signed [DATA_WIDTH-1:0]
        hidden_weight_tile [0:7][0:7];

    logic [DATA_WIDTH-1:0]
        hidden_activation_tile [0:7];

    logic signed [DATA_WIDTH-1:0]
        output_weight_tile [0:7][0:7];

    logic [DATA_WIDTH-1:0]
        output_activation_tile [0:7];

    logic signed [DATA_WIDTH-1:0]
        shared_weight_tile [0:7][0:7];

    logic [DATA_WIDTH-1:0]
        shared_activation_tile [0:7];

    logic signed [ACC_WIDTH+2:0]
        shared_partial_sums [0:7];


    // ========================================================
    // INPUT MEMORY
    // ========================================================

    logic [7:0] input_memory [0:783];


    // ========================================================
    // ORIGINAL WEIGHT SOURCE MEMORIES
    // ========================================================

    logic signed [7:0] hidden_weight_source [0:100351];

    logic signed [7:0] output_weight_source [0:4095];


    // ========================================================
    // HIDDEN LAYER: EIGHT WEIGHT BANKS
    // ========================================================

    logic signed [7:0] hidden_weight_bank0 [0:12543];
    logic signed [7:0] hidden_weight_bank1 [0:12543];
    logic signed [7:0] hidden_weight_bank2 [0:12543];
    logic signed [7:0] hidden_weight_bank3 [0:12543];
    logic signed [7:0] hidden_weight_bank4 [0:12543];
    logic signed [7:0] hidden_weight_bank5 [0:12543];
    logic signed [7:0] hidden_weight_bank6 [0:12543];
    logic signed [7:0] hidden_weight_bank7 [0:12543];


    // ========================================================
    // HIDDEN LAYER PARAMETER MEMORIES
    // ========================================================

    logic signed [31:0] hidden_bias_memory [0:127];

    logic signed [31:0] hidden_multiplier_memory [0:127];

    logic signed [7:0] hidden_shift_memory [0:127];


    // ========================================================
    // OUTPUT LAYER: EIGHT WEIGHT BANKS
    // ========================================================

    logic signed [7:0] output_weight_bank0 [0:511];
    logic signed [7:0] output_weight_bank1 [0:511];
    logic signed [7:0] output_weight_bank2 [0:511];
    logic signed [7:0] output_weight_bank3 [0:511];
    logic signed [7:0] output_weight_bank4 [0:511];
    logic signed [7:0] output_weight_bank5 [0:511];
    logic signed [7:0] output_weight_bank6 [0:511];
    logic signed [7:0] output_weight_bank7 [0:511];


    // ========================================================
    // OUTPUT LAYER PARAMETER MEMORIES
    // ========================================================

    logic signed [31:0] output_bias_memory [0:31];

    logic signed [31:0] output_multiplier_memory [0:31];

    logic signed [7:0] output_shift_memory [0:31];


    // ========================================================
    // INTERMEDIATE ACTIVATION BUFFER
    // ========================================================

    logic [7:0] hidden_activation_buffer [0:127];


    // ========================================================
    // FINAL OUTPUT SCORE MEMORY
    // ========================================================

    logic signed [7:0] output_scores [0:31];


    // ========================================================
    // HIDDEN LAYER MEMORY INTERFACE
    // ========================================================

    logic [7:0] hidden_weight_bank_read_enable;

    logic [ADDR_WIDTH-1:0] hidden_weight_bank_address;

    logic signed [DATA_WIDTH-1:0]
        hidden_weight_bank_data [0:7];

    logic hidden_activation_read_enable;
    logic [ADDR_WIDTH-1:0] hidden_activation_address;
    logic [7:0] hidden_activation_data;

    logic hidden_bias_read_enable;
    logic [ADDR_WIDTH-1:0] hidden_bias_address;
    logic signed [31:0] hidden_bias_data;

    logic hidden_multiplier_read_enable;
    logic [ADDR_WIDTH-1:0] hidden_multiplier_address;
    logic signed [31:0] hidden_multiplier_data;

    logic hidden_shift_read_enable;
    logic [ADDR_WIDTH-1:0] hidden_shift_address;
    logic signed [7:0] hidden_shift_data;

    logic hidden_result_valid;
    logic hidden_result_ready;

    logic hidden_result_write_enable;
    logic [ADDR_WIDTH-1:0] hidden_result_address;
    logic signed [7:0] hidden_result_data;

    logic hidden_busy;


    // ========================================================
    // OUTPUT LAYER MEMORY INTERFACE
    // ========================================================

    logic [7:0] output_weight_bank_read_enable;

    logic [ADDR_WIDTH-1:0] output_weight_bank_address;

    logic signed [DATA_WIDTH-1:0]
        output_weight_bank_data [0:7];

    logic output_activation_read_enable;
    logic [ADDR_WIDTH-1:0] output_activation_address;
    logic [7:0] output_activation_data;

    logic output_bias_read_enable;
    logic [ADDR_WIDTH-1:0] output_bias_address;
    logic signed [31:0] output_bias_data;

    logic output_multiplier_read_enable;
    logic [ADDR_WIDTH-1:0] output_multiplier_address;
    logic signed [31:0] output_multiplier_data;

    logic output_shift_read_enable;
    logic [ADDR_WIDTH-1:0] output_shift_address;
    logic signed [7:0] output_shift_data;

    logic output_result_valid;
    logic output_result_ready;

    logic output_result_write_enable;
    logic [ADDR_WIDTH-1:0] output_result_address;
    logic signed [7:0] output_result_data;

    logic output_busy;


    // ========================================================
    // ARGMAX SIGNALS
    // ========================================================

    logic [4:0] argmax_counter;

    logic signed [8:0] argmax_best_score;

    logic [4:0] argmax_best_index;

    logic signed [8:0] argmax_current_score;

    assign argmax_current_score = {
        output_scores[argmax_counter][7],
        output_scores[argmax_counter]
    };


    // ========================================================
    // WEIGHT BANK INITIALIZATION
    // ========================================================

    integer neuron;
    integer feature;
    integer bank_address;

    initial begin

        $display("========================================");
        $display("LOADING TPU MODEL MEMORIES");
        $display("========================================");

        // LOAD ORIGINAL HIDDEN WEIGHTS

        $readmemh(
            HIDDEN_WEIGHTS_FILE,
            hidden_weight_source
        );

        // DISTRIBUTE HIDDEN WEIGHTS INTO EIGHT BANKS

        for (neuron = 0; neuron < 128; neuron = neuron + 1) begin

            for (feature = 0; feature < 784; feature = feature + 1) begin

                bank_address = (neuron / 8) * 784 + feature;

                case (neuron % 8)

                    0: hidden_weight_bank0[bank_address] =
                        hidden_weight_source[neuron * 784 + feature];

                    1: hidden_weight_bank1[bank_address] =
                        hidden_weight_source[neuron * 784 + feature];

                    2: hidden_weight_bank2[bank_address] =
                        hidden_weight_source[neuron * 784 + feature];

                    3: hidden_weight_bank3[bank_address] =
                        hidden_weight_source[neuron * 784 + feature];

                    4: hidden_weight_bank4[bank_address] =
                        hidden_weight_source[neuron * 784 + feature];

                    5: hidden_weight_bank5[bank_address] =
                        hidden_weight_source[neuron * 784 + feature];

                    6: hidden_weight_bank6[bank_address] =
                        hidden_weight_source[neuron * 784 + feature];

                    7: hidden_weight_bank7[bank_address] =
                        hidden_weight_source[neuron * 784 + feature];

                endcase

            end

        end

        // LOAD HIDDEN LAYER PARAMETERS

        $readmemh(HIDDEN_BIASES_FILE, hidden_bias_memory);

        $readmemh(HIDDEN_MULTIPLIERS_FILE, hidden_multiplier_memory);

        $readmemh(HIDDEN_SHIFTS_FILE, hidden_shift_memory);

        // LOAD INPUT IMAGE IF REQUESTED

        if (LOAD_INPUT_FROM_FILE) begin

            $readmemh(INPUT_PIXELS_FILE, input_memory);

            $display("Input image loaded from: %s", INPUT_PIXELS_FILE);

        end

        else begin

            $display("Input image will be supplied externally.");

        end

        // LOAD ORIGINAL OUTPUT WEIGHTS

        $readmemh(
            OUTPUT_WEIGHTS_FILE,
            output_weight_source
        );

        // DISTRIBUTE OUTPUT WEIGHTS INTO EIGHT BANKS

        for (neuron = 0; neuron < 32; neuron = neuron + 1) begin

            for (feature = 0; feature < 128; feature = feature + 1) begin

                bank_address = (neuron / 8) * 128 + feature;

                case (neuron % 8)

                    0: output_weight_bank0[bank_address] =
                        output_weight_source[neuron * 128 + feature];

                    1: output_weight_bank1[bank_address] =
                        output_weight_source[neuron * 128 + feature];

                    2: output_weight_bank2[bank_address] =
                        output_weight_source[neuron * 128 + feature];

                    3: output_weight_bank3[bank_address] =
                        output_weight_source[neuron * 128 + feature];

                    4: output_weight_bank4[bank_address] =
                        output_weight_source[neuron * 128 + feature];

                    5: output_weight_bank5[bank_address] =
                        output_weight_source[neuron * 128 + feature];

                    6: output_weight_bank6[bank_address] =
                        output_weight_source[neuron * 128 + feature];

                    7: output_weight_bank7[bank_address] =
                        output_weight_source[neuron * 128 + feature];

                endcase

            end

        end

        // LOAD OUTPUT LAYER PARAMETERS

        $readmemh(OUTPUT_BIASES_FILE, output_bias_memory);

        $readmemh(OUTPUT_MULTIPLIERS_FILE, output_multiplier_memory);

        $readmemh(OUTPUT_SHIFTS_FILE, output_shift_memory);

        $display("Hidden weight banking initialization complete.");
        $display("Output weight banking initialization complete.");
        $display("All TPU model memories loaded.");
        $display("");

    end


    // ========================================================
    // CONTROLLER START SIGNALS
    // ========================================================

    assign hidden_start = (state == START_HIDDEN);

    assign output_start = (state == START_OUTPUT);

    assign hidden_result_ready = 1'b1;

    assign output_result_ready = 1'b1;


    // ========================================================
    // SHARED TILE ENGINE CONTROL
    // ========================================================

    assign shared_tile_start =
        hidden_tile_start | output_tile_start;


    always_comb begin

        // Default to hidden-layer tile data.
        shared_weight_tile = hidden_weight_tile;

        shared_activation_tile = hidden_activation_tile;

        // Select output-layer data during output inference.
        if (state == START_OUTPUT || state == WAIT_OUTPUT) begin

            shared_weight_tile = output_weight_tile;

            shared_activation_tile = output_activation_tile;

        end

    end


    // ========================================================
    // ONE SHARED DENSE TILE CONTROLLER
    // ========================================================

    dense_tile_controller #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH)
    ) shared_tile_controller (

        .clk(clk),
        .reset(reset),
        .start(shared_tile_start),

        .weight_tile(shared_weight_tile),
        .activation_tile(shared_activation_tile),

        .partial_sums(shared_partial_sums),

        .done(shared_tile_done),
        .busy(shared_tile_busy)

    );


    // ========================================================
    // HIDDEN LAYER CONTROLLER
    // ========================================================

    dense_layer_controller #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .ADDR_WIDTH(ADDR_WIDTH)
    ) hidden_layer (

        .clk(clk),
        .reset(reset),
        .start(hidden_start),

        .input_features(32'd784),
        .output_neurons(32'd128),

        .weight_bank_read_enable(hidden_weight_bank_read_enable),
        .weight_bank_address(hidden_weight_bank_address),
        .weight_bank_data(hidden_weight_bank_data),

        .activation_read_enable(hidden_activation_read_enable),
        .activation_address(hidden_activation_address),
        .activation_data(hidden_activation_data),

        .bias_read_enable(hidden_bias_read_enable),
        .bias_address(hidden_bias_address),
        .bias_data(hidden_bias_data),

        .multiplier_read_enable(hidden_multiplier_read_enable),
        .multiplier_address(hidden_multiplier_address),
        .multiplier_data(hidden_multiplier_data),

        .shift_read_enable(hidden_shift_read_enable),
        .shift_address(hidden_shift_address),
        .shift_data(hidden_shift_data),

        .output_zero_point(-8'sd128),
        .relu_enable(1'b1),

        .result_valid(hidden_result_valid),
        .result_ready(hidden_result_ready),

        .result_write_enable(hidden_result_write_enable),
        .result_address(hidden_result_address),
        .result_data(hidden_result_data),

        .busy(hidden_busy),
        .done(hidden_done),

        .tile_start(hidden_tile_start),

        .shared_weight_tile(hidden_weight_tile),
        .shared_activation_tile(hidden_activation_tile),

        .shared_partial_sums(shared_partial_sums),
        .shared_tile_done(shared_tile_done)

    );


    // ========================================================
    // OUTPUT LAYER CONTROLLER
    // ========================================================

    dense_layer_controller #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .ADDR_WIDTH(ADDR_WIDTH)
    ) output_layer (

        .clk(clk),
        .reset(reset),
        .start(output_start),

        .input_features(32'd128),
        .output_neurons(32'd32),

        .weight_bank_read_enable(output_weight_bank_read_enable),
        .weight_bank_address(output_weight_bank_address),
        .weight_bank_data(output_weight_bank_data),

        .activation_read_enable(output_activation_read_enable),
        .activation_address(output_activation_address),
        .activation_data(output_activation_data),

        .bias_read_enable(output_bias_read_enable),
        .bias_address(output_bias_address),
        .bias_data(output_bias_data),

        .multiplier_read_enable(output_multiplier_read_enable),
        .multiplier_address(output_multiplier_address),
        .multiplier_data(output_multiplier_data),

        .shift_read_enable(output_shift_read_enable),
        .shift_address(output_shift_address),
        .shift_data(output_shift_data),

        .output_zero_point(8'sd39),
        .relu_enable(1'b0),

        .result_valid(output_result_valid),
        .result_ready(output_result_ready),

        .result_write_enable(output_result_write_enable),
        .result_address(output_result_address),
        .result_data(output_result_data),

        .busy(output_busy),
        .done(output_done),

        .tile_start(output_tile_start),

        .shared_weight_tile(output_weight_tile),
        .shared_activation_tile(output_activation_tile),

        .shared_partial_sums(shared_partial_sums),
        .shared_tile_done(shared_tile_done)

    );


    // ========================================================
    // SYNCHRONOUS MEMORY READS AND RESULT WRITES
    // ========================================================

    always_ff @(posedge clk) begin

        // ----------------------------------------------------
        // EXTERNAL INPUT IMAGE WRITES
        // ----------------------------------------------------

        if (input_write_enable &&
            (input_write_address < INPUT_FEATURES) &&
            (state == IDLE)) begin

            input_memory[input_write_address] <= input_write_data;

        end


        // ----------------------------------------------------
        // HIDDEN WEIGHT RUNTIME WRITE PORT
        // ----------------------------------------------------
        //
        // One hidden weight can be updated per clock.
        // Writes are accepted only while the TPU is IDLE.
        //
        // This protects inference from simultaneous weight
        // modification.

        if (hidden_weight_write_enable &&
            (state == IDLE) &&
            (hidden_weight_write_address < 14'd12544)) begin

            case (hidden_weight_write_bank)

                3'd0:
                    hidden_weight_bank0[hidden_weight_write_address]
                        <= hidden_weight_write_data;

                3'd1:
                    hidden_weight_bank1[hidden_weight_write_address]
                        <= hidden_weight_write_data;

                3'd2:
                    hidden_weight_bank2[hidden_weight_write_address]
                        <= hidden_weight_write_data;

                3'd3:
                    hidden_weight_bank3[hidden_weight_write_address]
                        <= hidden_weight_write_data;

                3'd4:
                    hidden_weight_bank4[hidden_weight_write_address]
                        <= hidden_weight_write_data;

                3'd5:
                    hidden_weight_bank5[hidden_weight_write_address]
                        <= hidden_weight_write_data;

                3'd6:
                    hidden_weight_bank6[hidden_weight_write_address]
                        <= hidden_weight_write_data;

                3'd7:
                    hidden_weight_bank7[hidden_weight_write_address]
                        <= hidden_weight_write_data;

                default: begin
                end

            endcase

        end


        // ----------------------------------------------------
        // OUTPUT WEIGHT RUNTIME WRITE PORT
        // ----------------------------------------------------

        if (output_weight_write_enable &&
            (state == IDLE) &&
            (output_weight_write_address < 10'd512)) begin

            case (output_weight_write_bank)

                3'd0:
                    output_weight_bank0[output_weight_write_address]
                        <= output_weight_write_data;

                3'd1:
                    output_weight_bank1[output_weight_write_address]
                        <= output_weight_write_data;

                3'd2:
                    output_weight_bank2[output_weight_write_address]
                        <= output_weight_write_data;

                3'd3:
                    output_weight_bank3[output_weight_write_address]
                        <= output_weight_write_data;

                3'd4:
                    output_weight_bank4[output_weight_write_address]
                        <= output_weight_write_data;

                3'd5:
                    output_weight_bank5[output_weight_write_address]
                        <= output_weight_write_data;

                3'd6:
                    output_weight_bank6[output_weight_write_address]
                        <= output_weight_write_data;

                3'd7:
                    output_weight_bank7[output_weight_write_address]
                        <= output_weight_write_data;

                default: begin
                end

            endcase

        end


        // ----------------------------------------------------
        // HIDDEN BIAS RUNTIME WRITE PORT
        // ----------------------------------------------------

        if (hidden_bias_write_enable &&
            (state == IDLE) &&
            (hidden_bias_write_address < 8'd128)) begin

            hidden_bias_memory[hidden_bias_write_address]
                <= hidden_bias_write_data;

        end


        // ----------------------------------------------------
        // OUTPUT BIAS RUNTIME WRITE PORT
        // ----------------------------------------------------

        if (output_bias_write_enable &&
            (state == IDLE) &&
            (output_bias_write_address < 6'd32)) begin

            output_bias_memory[output_bias_write_address]
                <= output_bias_write_data;

        end


        // ----------------------------------------------------
        // HIDDEN LAYER: EIGHT PARALLEL WEIGHT READS
        // ----------------------------------------------------

        if (hidden_weight_bank_read_enable[0])
            hidden_weight_bank_data[0] <=
                hidden_weight_bank0[hidden_weight_bank_address];

        if (hidden_weight_bank_read_enable[1])
            hidden_weight_bank_data[1] <=
                hidden_weight_bank1[hidden_weight_bank_address];

        if (hidden_weight_bank_read_enable[2])
            hidden_weight_bank_data[2] <=
                hidden_weight_bank2[hidden_weight_bank_address];

        if (hidden_weight_bank_read_enable[3])
            hidden_weight_bank_data[3] <=
                hidden_weight_bank3[hidden_weight_bank_address];

        if (hidden_weight_bank_read_enable[4])
            hidden_weight_bank_data[4] <=
                hidden_weight_bank4[hidden_weight_bank_address];

        if (hidden_weight_bank_read_enable[5])
            hidden_weight_bank_data[5] <=
                hidden_weight_bank5[hidden_weight_bank_address];

        if (hidden_weight_bank_read_enable[6])
            hidden_weight_bank_data[6] <=
                hidden_weight_bank6[hidden_weight_bank_address];

        if (hidden_weight_bank_read_enable[7])
            hidden_weight_bank_data[7] <=
                hidden_weight_bank7[hidden_weight_bank_address];


        // ----------------------------------------------------
        // HIDDEN LAYER ACTIVATION READ
        // ----------------------------------------------------

        if (hidden_activation_read_enable)
            hidden_activation_data <=
                input_memory[hidden_activation_address];


        // ----------------------------------------------------
        // HIDDEN LAYER PARAMETER READS
        // ----------------------------------------------------

        if (hidden_bias_read_enable)
            hidden_bias_data <=
                hidden_bias_memory[hidden_bias_address];

        if (hidden_multiplier_read_enable)
            hidden_multiplier_data <=
                hidden_multiplier_memory[hidden_multiplier_address];

        if (hidden_shift_read_enable)
            hidden_shift_data <=
                hidden_shift_memory[hidden_shift_address];


        // ----------------------------------------------------
        // HIDDEN LAYER RESULT WRITES
        // ----------------------------------------------------

        if (hidden_result_write_enable &&
            hidden_result_address < HIDDEN_NEURONS) begin

            hidden_activation_buffer[hidden_result_address] <=
                $unsigned(hidden_result_data) + 8'd128;

        end


        // ----------------------------------------------------
        // OUTPUT LAYER: EIGHT PARALLEL WEIGHT READS
        // ----------------------------------------------------

        if (output_weight_bank_read_enable[0])
            output_weight_bank_data[0] <=
                output_weight_bank0[output_weight_bank_address];

        if (output_weight_bank_read_enable[1])
            output_weight_bank_data[1] <=
                output_weight_bank1[output_weight_bank_address];

        if (output_weight_bank_read_enable[2])
            output_weight_bank_data[2] <=
                output_weight_bank2[output_weight_bank_address];

        if (output_weight_bank_read_enable[3])
            output_weight_bank_data[3] <=
                output_weight_bank3[output_weight_bank_address];

        if (output_weight_bank_read_enable[4])
            output_weight_bank_data[4] <=
                output_weight_bank4[output_weight_bank_address];

        if (output_weight_bank_read_enable[5])
            output_weight_bank_data[5] <=
                output_weight_bank5[output_weight_bank_address];

        if (output_weight_bank_read_enable[6])
            output_weight_bank_data[6] <=
                output_weight_bank6[output_weight_bank_address];

        if (output_weight_bank_read_enable[7])
            output_weight_bank_data[7] <=
                output_weight_bank7[output_weight_bank_address];


        // ----------------------------------------------------
        // OUTPUT LAYER ACTIVATION READ
        // ----------------------------------------------------

        if (output_activation_read_enable)
            output_activation_data <=
                hidden_activation_buffer[output_activation_address];


        // ----------------------------------------------------
        // OUTPUT LAYER PARAMETER READS
        // ----------------------------------------------------

        if (output_bias_read_enable)
            output_bias_data <=
                output_bias_memory[output_bias_address];

        if (output_multiplier_read_enable)
            output_multiplier_data <=
                output_multiplier_memory[output_multiplier_address];

        if (output_shift_read_enable)
            output_shift_data <=
                output_shift_memory[output_shift_address];


        // ----------------------------------------------------
        // FINAL OUTPUT WRITES
        // ----------------------------------------------------

        if (output_result_write_enable &&
            output_result_address < OUTPUT_CLASSES) begin

            output_scores[output_result_address] <=
                output_result_data;

        end

    end


    // ========================================================
    // TOP-LEVEL CONTROL FSM WITH SEQUENTIAL ARGMAX
    // ========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            state <= IDLE;

            predicted_class <= 5'd0;

            argmax_counter <= 5'd0;

            argmax_best_score <= -9'sd129;

            argmax_best_index <= 5'd0;

        end

        else begin

            case (state)

                IDLE: begin

                    if (start)
                        state <= START_HIDDEN;

                end


                START_HIDDEN: begin

                    state <= WAIT_HIDDEN;

                end


                WAIT_HIDDEN: begin

                    if (hidden_done)
                        state <= START_OUTPUT;

                end


                START_OUTPUT: begin

                    state <= WAIT_OUTPUT;

                end


                WAIT_OUTPUT: begin

                    if (output_done) begin

                        argmax_counter <= 5'd0;

                        argmax_best_score <= -9'sd129;

                        argmax_best_index <= 5'd0;

                        state <= FIND_MAX;

                    end

                end


                FIND_MAX: begin

                    // Strict greater-than means ties select
                    // the first class encountered.

                    if (argmax_current_score > argmax_best_score) begin

                        argmax_best_score <= argmax_current_score;

                        argmax_best_index <= argmax_counter;

                    end

                    if (argmax_counter == 5'd31) begin

                        // Account for a possible class 31 win
                        // in the current cycle.

                        if (argmax_current_score > argmax_best_score)
                            predicted_class <= argmax_counter;

                        else
                            predicted_class <= argmax_best_index;

                        state <= FINISHED;

                    end

                    else begin

                        argmax_counter <= argmax_counter + 1'b1;

                    end

                end


                FINISHED: begin

                    state <= IDLE;

                end


                default: begin

                    state <= IDLE;

                end

            endcase

        end

    end


    // ========================================================
    // HARDWARE INFERENCE CYCLE COUNTER
    // ========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            inference_cycle_counter <= 32'd0;

        end

        else if (state == IDLE) begin

            inference_cycle_counter <= 32'd0;

        end

        else if (state != FINISHED) begin

            inference_cycle_counter <=
                inference_cycle_counter + 1'b1;

        end

    end


    // ========================================================
    // TOP-LEVEL STATUS SIGNALS
    // ========================================================

    assign done = (state == FINISHED);

    assign busy = (state != IDLE) && (state != FINISHED);

endmodule
