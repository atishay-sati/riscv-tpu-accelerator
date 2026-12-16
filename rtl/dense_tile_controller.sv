`timescale 1ns / 1ps

// ============================================================
// Module: dense_tile_controller
//
// Purpose:
//   Wraps the shared 8x8 systolic array so it can execute all
//   three core matrix primitives required for inference and
//   backpropagation without duplicating DSPs or registers:
//
//   1. Forward Matrix-Vector Tile (b_signed=0, outer_product_mode=0):
//      - A[r][c] = weight_tile[r][c]           (signed INT8)
//      - B[c][c] = activation_tile[c]          (unsigned INT8, diagonal)
//      - partial_sums[r] = sum_c( W[r][c] * u[c] )
//
//   2. Backward Transposed Error Tile (b_signed=1, outer_product_mode=0):
//      - A[r][c] = weight_tile[r][c] = W_o[c][r] (signed INT8, transposed)
//      - B[c][c] = activation_tile[c] = delta_o[c] (signed INT8, diagonal)
//      - partial_sums[r] = sum_c( W_o[c][r] * delta_o[c] )
//
//   3. Backward Outer-Product Gradient Tile (b_signed=0, outer_product_mode=1):
//      - Caller places 8 signed errors delta[0:7] in column 0 of
//        weight_tile (weight_tile[r][0] = delta[r]) and 8 unsigned
//        activations u[0:7] in activation_tile[0:7].
//      - Controller forms rank-1 matrices:
//          A[r][0] = weight_tile[r][0],  A[r][1..7] = 0
//          B[0][c] = activation_tile[c], B[1..7][c] = 0
//      - Systolic array computes all 64 outer-product gradients in parallel:
//          outer_products[r][c] = delta[r] * u[c]
//      - Zero extra registers are used: outer_products wires directly
//        to the systolic array's existing matrix_c PE accumulators.
// ============================================================
module dense_tile_controller #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32
)(
    input logic clk,
    input logic reset,
    input logic start,

    // Mode controls (default to 0 for standard forward inference).
    input logic b_signed           = 1'b0,
    input logic outer_product_mode = 1'b0,

    // Eight rows x eight columns of signed INT8 inputs.
    // In outer_product_mode, column 0 holds signed delta[0:7].
    input logic signed [DATA_WIDTH-1:0] weight_tile [0:7][0:7],

    // Eight 8-bit vector inputs:
    //   - Unsigned activations (0..255) when b_signed = 0
    //   - Signed errors (-128..+127)    when b_signed = 1
    input logic [DATA_WIDTH-1:0] activation_tile [0:7],

    // Eight row-reduced partial sums (used in matrix-vector modes 1 & 2).
    output logic signed [ACC_WIDTH+2:0] partial_sums [0:7],

    // Direct 8x8 accumulator view (used in outer_product_mode 3).
    // Held stable inside the PE accumulators until the next start pulse.
    output logic signed [ACC_WIDTH-1:0] outer_products [0:7][0:7],

    output logic done,
    output logic busy
);

    // --------------------------------------------------------
    // FSM states
    // --------------------------------------------------------

    localparam IDLE        = 3'b000;
    localparam START_ARRAY = 3'b001;
    localparam WAIT_ARRAY  = 3'b010;
    localparam REDUCE      = 3'b011;
    localparam FINISHED    = 3'b100;

    logic [2:0] state;

    // --------------------------------------------------------
    // Systolic array signals
    // --------------------------------------------------------

    logic array_start;
    logic array_done;
    logic array_busy;

    // Registered mode flags latched at tile start so cross-chip
    // controller fanout does not feed DSP48E1 setup paths directly.
    (* max_fanout = 32 *)
    logic b_signed_reg;

    (* max_fanout = 32 *)
    logic outer_product_mode_reg;

    logic signed [DATA_WIDTH-1:0] matrix_a [0:7][0:7];
    logic [DATA_WIDTH-1:0] matrix_b [0:7][0:7];

    logic signed [ACC_WIDTH-1:0] matrix_c [0:7][0:7];

    // Temporary combinational variable for row reduction.
    logic signed [ACC_WIDTH+2:0] sum_temp;

    integer r;
    integer c;

    // --------------------------------------------------------
    // Construct operand matrices A and B based on mode:
    //
    // Standard / Transposed Matrix-Vector (outer_product_mode = 0):
    //   A[row][col] = weight_tile[row][col]
    //   B[row][col] = (row == col) ? activation_tile[row] : 0
    //   -> C[row][col] = weight_tile[row][col] * activation_tile[col]
    //   -> Summing across col gives each neuron's dot product.
    //
    // Outer-Product Gradient Mode (outer_product_mode = 1):
    //   A[row][0] = weight_tile[row][0] (delta[row]), A[row][1..7] = 0
    //   B[0][col] = activation_tile[col] (u[col]),    B[1..7][col] = 0
    //   -> C[row][col] = delta[row] * u[col] for all 64 entries!
    // --------------------------------------------------------

    always_comb begin
        for (int row = 0; row < 8; row++) begin
            for (int col = 0; col < 8; col++) begin

                // Matrix A formatting
                if (outer_product_mode_reg && (col != 0))
                    matrix_a[row][col] = '0;
                else
                    matrix_a[row][col] = weight_tile[row][col];

                // Matrix B formatting
                if (outer_product_mode_reg) begin
                    if (row == 0)
                        matrix_b[row][col] = activation_tile[col];
                    else
                        matrix_b[row][col] = '0;
                end else begin
                    if (row == col)
                        matrix_b[row][col] = activation_tile[row];
                    else
                        matrix_b[row][col] = '0;
                end

            end
        end
    end

    // Expose the 64 PE accumulators directly with zero extra registers.
    assign outer_products = matrix_c;

    // --------------------------------------------------------
    // Instantiate the general-purpose 8x8 systolic array.
    // --------------------------------------------------------

    systolic_array_8x8 #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH)
    ) array (
        .clk(clk),
        .reset(reset),
        .start(array_start),
        .b_signed(b_signed_reg),

        .matrix_a(matrix_a),
        .matrix_b(matrix_b),
        .matrix_c(matrix_c),

        .done(array_done),
        .busy(array_busy)
    );

    // --------------------------------------------------------
    // Controller FSM
    // --------------------------------------------------------

    always_ff @(posedge clk) begin

        if (reset) begin

            state                  <= IDLE;
            array_start            <= 0;
            done                   <= 0;
            busy                   <= 0;
            b_signed_reg           <= 1'b0;
            outer_product_mode_reg <= 1'b0;

            for (r = 0; r < 8; r = r + 1)
                partial_sums[r] <= '0;

        end else begin

            // Default one-cycle pulses.
            array_start <= 0;
            done        <= 0;

            case (state)

                // --------------------------------------------
                // IDLE: Wait for a tile request.
                // --------------------------------------------

                IDLE: begin

                    busy <= 0;

                    if (start) begin

                        b_signed_reg           <= b_signed;
                        outer_product_mode_reg <= outer_product_mode;
                        busy                   <= 1;
                        state                  <= START_ARRAY;

                    end

                end

                // --------------------------------------------
                // START_ARRAY: Send a one-cycle start pulse.
                // --------------------------------------------

                START_ARRAY: begin

                    array_start <= 1;
                    busy        <= 1;
                    state       <= WAIT_ARRAY;

                end

                // --------------------------------------------
                // WAIT_ARRAY: Wait for 22-cycle systolic wave.
                // --------------------------------------------

                WAIT_ARRAY: begin

                    busy <= 1;

                    if (array_done) begin
                        state <= REDUCE;
                    end

                end

                // --------------------------------------------
                // REDUCE: Sum each row of matrix_c into
                // partial_sums[r] (for matrix-vector modes).
                // In outer_product_mode, outer_products[r][c]
                // is already valid in matrix_c.
                // --------------------------------------------

                REDUCE: begin

                    for (r = 0; r < 8; r = r + 1) begin

                        sum_temp = '0;

                        for (c = 0; c < 8; c = c + 1) begin

                            sum_temp = sum_temp + matrix_c[r][c];

                        end

                        partial_sums[r] <= sum_temp;

                    end

                    state <= FINISHED;

                end

                // --------------------------------------------
                // FINISHED: Signal completion for one cycle.
                // --------------------------------------------

                FINISHED: begin

                    done  <= 1;
                    busy  <= 0;
                    state <= IDLE;

                end

                default: begin

                    state       <= IDLE;
                    array_start <= 0;
                    done        <= 0;
                    busy        <= 0;

                end

            endcase

        end

    end

endmodule
