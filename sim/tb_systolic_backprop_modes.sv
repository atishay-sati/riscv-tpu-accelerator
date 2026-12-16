`timescale 1ns / 1ps

// ============================================================
// Testbench: tb_systolic_backprop_modes
//
// Purpose:
//   Standalone Stage-1 verification of the upgraded systolic
//   datapath (systolic_pe -> systolic_array_8x8 ->
//   dense_tile_controller) across all three operating modes:
//
//   Test 1: Forward Inference Tile Mode
//           (b_signed = 0, outer_product_mode = 0)
//           Signed INT8 weights * Unsigned INT8 activations (0..255),
//           including values >= 128 to verify unsigned handling.
//
//   Test 2: Backward Hidden-Error Transposed Tile Mode
//           (b_signed = 1, outer_product_mode = 0)
//           Signed INT8 transposed weights * Signed INT8 errors
//           (-128..+127), including extreme corners (-128 * -128).
//
//   Test 3: Backward Weight-Gradient Outer-Product Mode
//           (b_signed = 0, outer_product_mode = 1)
//           Signed INT8 delta[0:7] (in weight_tile[r][0]) *
//           Unsigned INT8 activation u[0:7], checking all 64
//           outer_products[r][c] AND verifying they hold stable
//           for multiple clock cycles after done (zero-FF reuse).
//
//   Test 4: Clean Return to Forward Inference Mode
//           Confirms switching back to forward mode clears prior
//           outer-product accumulators and matches golden sums.
// ============================================================
module tb_systolic_backprop_modes;

    localparam DATA_WIDTH = 8;
    localparam ACC_WIDTH  = 32;

    // --------------------------------------------------------
    // Clock and DUT signals
    // --------------------------------------------------------

    logic clk = 1'b0;
    always #5 clk = ~clk; // 100 MHz

    logic reset;
    logic start;
    logic b_signed;
    logic outer_product_mode;

    logic signed [DATA_WIDTH-1:0] weight_tile [0:7][0:7];
    logic [DATA_WIDTH-1:0]        activation_tile [0:7];

    logic signed [ACC_WIDTH+2:0]  partial_sums [0:7];
    logic signed [ACC_WIDTH-1:0]  outer_products [0:7][0:7];

    logic done;
    logic busy;

    // --------------------------------------------------------
    // Instantiate dense_tile_controller (includes 8x8 array)
    // --------------------------------------------------------

    dense_tile_controller #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .b_signed(b_signed),
        .outer_product_mode(outer_product_mode),
        .weight_tile(weight_tile),
        .activation_tile(activation_tile),
        .partial_sums(partial_sums),
        .outer_products(outer_products),
        .done(done),
        .busy(busy)
    );

    // --------------------------------------------------------
    // Reference scoreboard variables
    // --------------------------------------------------------

    integer expected_sums  [0:7];
    integer expected_outer [0:7][0:7];
    integer r, c;

    // Helper task: pulse start for one cycle and wait for done
    task automatic run_tile();
        begin
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            wait (done == 1'b1);
            @(negedge clk);
        end
    endtask

    // --------------------------------------------------------
    // Main test sequence
    // --------------------------------------------------------

    initial begin
        $display("==================================================");
        $display("STARTING STAGE 1: tb_systolic_backprop_modes");
        $display("==================================================");

        reset              = 1'b1;
        start              = 1'b0;
        b_signed           = 1'b0;
        outer_product_mode = 1'b0;

        for (r = 0; r < 8; r = r + 1) begin
            activation_tile[r] = 8'd0;
            for (c = 0; c < 8; c = c + 1)
                weight_tile[r][c] = 8'sd0;
        end

        repeat (3) @(negedge clk);
        reset = 1'b0;
        @(negedge clk);

        // ====================================================
        // TEST 1: Forward Matrix-Vector (Signed W * Unsigned u)
        // ====================================================

        b_signed           = 1'b0;
        outer_product_mode = 1'b0;

        // Include activations >= 128 (e.g. 200, 255) so any accidental
        // sign extension would immediately produce negative products.
        activation_tile[0] = 8'd0;
        activation_tile[1] = 8'd15;
        activation_tile[2] = 8'd127;
        activation_tile[3] = 8'd128;
        activation_tile[4] = 8'd200;
        activation_tile[5] = 8'd240;
        activation_tile[6] = 8'd255;
        activation_tile[7] = 8'd42;

        for (r = 0; r < 8; r = r + 1) begin
            expected_sums[r] = 0;
            for (c = 0; c < 8; c = c + 1) begin
                weight_tile[r][c] = $signed((r * 19) - (c * 23) - 30);
                expected_sums[r]  = expected_sums[r] +
                    (int'($signed(weight_tile[r][c])) * int'($unsigned(activation_tile[c])));
            end
        end

        run_tile();

        for (r = 0; r < 8; r = r + 1) begin
            if (partial_sums[r] !== expected_sums[r]) begin
                $fatal(1, "TEST 1 FAIL row %0d: got %0d, expected %0d",
                       r, partial_sums[r], expected_sums[r]);
            end
        end
        $display("PASS [Test 1]: Forward Signed*Unsigned Matrix-Vector exact.");

        // ====================================================
        // TEST 2: Backward Transposed Error (Signed W^T * Signed delta)
        // ====================================================

        b_signed           = 1'b1;
        outer_product_mode = 1'b0;

        // Signed errors spanning full INT8 range [-128, +127]
        activation_tile[0] = 8'h80; // -128
        activation_tile[1] = 8'hFF; // -1
        activation_tile[2] = 8'h00; //  0
        activation_tile[3] = 8'h7F; // +127
        activation_tile[4] = 8'hCE; // -50
        activation_tile[5] = 8'h32; // +50
        activation_tile[6] = 8'h9C; // -100
        activation_tile[7] = 8'h4B; // +75

        for (r = 0; r < 8; r = r + 1) begin
            expected_sums[r] = 0;
            for (c = 0; c < 8; c = c + 1) begin
                // Exercise extreme -128 * -128 = +16384 at [0][0]
                if (r == 0 && c == 0)
                    weight_tile[r][c] = -8'sd128;
                else if (r == 1 && c == 0)
                    weight_tile[r][c] = 8'sd127;
                else
                    weight_tile[r][c] = $signed((c * 17) - (r * 21) + 11);

                expected_sums[r] = expected_sums[r] +
                    (int'($signed(weight_tile[r][c])) * int'($signed(activation_tile[c])));
            end
        end

        run_tile();

        for (r = 0; r < 8; r = r + 1) begin
            if (partial_sums[r] !== expected_sums[r]) begin
                $fatal(1, "TEST 2 FAIL row %0d: got %0d, expected %0d",
                       r, partial_sums[r], expected_sums[r]);
            end
        end
        $display("PASS [Test 2]: Backward Signed*Signed W^T * delta_o exact (including -128*-128).");

        // ====================================================
        // TEST 3: Outer-Product Mode (Signed delta[0:7] * Unsigned u[0:7])
        // ====================================================

        b_signed           = 1'b0;
        outer_product_mode = 1'b1;

        // Unsigned shifted activations u in [0..255]
        activation_tile[0] = 8'd0;
        activation_tile[1] = 8'd1;
        activation_tile[2] = 8'd64;
        activation_tile[3] = 8'd128;
        activation_tile[4] = 8'd192;
        activation_tile[5] = 8'd250;
        activation_tile[6] = 8'd255;
        activation_tile[7] = 8'd33;

        // Place signed delta[r] in column 0, and put non-zero decoy values
        // in columns 1..7 to prove dense_tile_controller masks them to 0!
        weight_tile[0][0] = -8'sd128;
        weight_tile[1][0] = -8'sd45;
        weight_tile[2][0] = -8'sd1;
        weight_tile[3][0] =  8'sd0;
        weight_tile[4][0] =  8'sd1;
        weight_tile[5][0] =  8'sd63;
        weight_tile[6][0] =  8'sd127;
        weight_tile[7][0] = -8'sd99;

        for (r = 0; r < 8; r = r + 1) begin
            for (c = 1; c < 8; c = c + 1) begin
                weight_tile[r][c] = 8'sd77; // Decoy non-zero values
            end
            for (c = 0; c < 8; c = c + 1) begin
                expected_outer[r][c] =
                    int'($signed(weight_tile[r][0])) * int'($unsigned(activation_tile[c]));
            end
        end

        run_tile();

        // Check immediately after done
        for (r = 0; r < 8; r = r + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                if (outer_products[r][c] !== expected_outer[r][c]) begin
                    $fatal(1, "TEST 3 FAIL [%0d][%0d]: got %0d, expected %0d",
                           r, c, outer_products[r][c], expected_outer[r][c]);
                end
            end
        end

        // Wait 16 extra clock cycles (simulating bank read-modify-write latency)
        // and verify outer_products stays completely stable with 0 extra FFs!
        repeat (16) @(negedge clk);

        for (r = 0; r < 8; r = r + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                if (outer_products[r][c] !== expected_outer[r][c]) begin
                    $fatal(1, "TEST 3 HOLD FAIL [%0d][%0d]: got %0d, expected %0d",
                           r, c, outer_products[r][c], expected_outer[r][c]);
                end
            end
        end
        $display("PASS [Test 3]: Outer-Product 8x8 tile (all 64 gradients + 16-cycle hold) exact.");

        // ====================================================
        // TEST 4: Return to Forward Inference Mode
        // ====================================================

        b_signed           = 1'b0;
        outer_product_mode = 1'b0;

        for (r = 0; r < 8; r = r + 1) begin
            activation_tile[r] = 8'd10 + r * 8'd20;
        end

        for (r = 0; r < 8; r = r + 1) begin
            expected_sums[r] = 0;
            for (c = 0; c < 8; c = c + 1) begin
                weight_tile[r][c] = $signed(r - c + 3);
                expected_sums[r]  = expected_sums[r] +
                    (int'($signed(weight_tile[r][c])) * int'($unsigned(activation_tile[c])));
            end
        end

        run_tile();

        for (r = 0; r < 8; r = r + 1) begin
            if (partial_sums[r] !== expected_sums[r]) begin
                $fatal(1, "TEST 4 FAIL row %0d: got %0d, expected %0d",
                       r, partial_sums[r], expected_sums[r]);
            end
        end
        $display("PASS [Test 4]: Clean return to Forward Inference mode verified.");

        $display("==================================================");
        $display("ALL STAGE 1 SYSTOLIC BACKPROP MODE TESTS PASSED!");
        $display("==================================================");
        $finish;
    end

endmodule
