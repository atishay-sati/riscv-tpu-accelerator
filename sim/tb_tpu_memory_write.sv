
`timescale 1ns / 1ps

//============================================================
// Testbench: tb_tpu_memory_write
//
// Description:
// Tests the four runtime memory write interfaces added
// to tpu_top:
//
//   1. Hidden weight banks
//   2. Output weight banks
//   3. Hidden bias memory
//   4. Output bias memory
//
// The testbench instantiates tpu_top directly.
//
// Memory contents are inspected using hierarchical
// references. No additional debug ports are required.
//
// Tests:
//   TEST 1: Hidden weight write and readback
//   TEST 2: Output weight write and readback
//   TEST 3: Hidden bias write and readback
//   TEST 4: Output bias write and readback
//   TEST 5: Verify writes are blocked while TPU is busy
//
//============================================================

module tb_tpu_memory_write;

    //========================================================
    // CLOCK CONFIGURATION
    //========================================================

    localparam integer CLOCK_PERIOD_NS = 10;

    logic clk;
    logic reset;

    //========================================================
    // TPU CONTROL SIGNALS
    //========================================================

    logic start;

    wire [4:0] predicted_class;
    wire busy;
    wire done;

    wire [31:0] inference_cycles;

    //========================================================
    // INPUT IMAGE WRITE INTERFACE
    //
    // Not needed for these memory tests.
    //========================================================

    logic input_write_enable;
    logic [9:0] input_write_address;
    logic [7:0] input_write_data;

    //========================================================
    // HIDDEN WEIGHT WRITE INTERFACE
    //========================================================

    logic hidden_weight_write_enable;
    logic [2:0] hidden_weight_write_bank;
    logic [13:0] hidden_weight_write_address;
    logic signed [7:0] hidden_weight_write_data;

    //========================================================
    // OUTPUT WEIGHT WRITE INTERFACE
    //========================================================

    logic output_weight_write_enable;
    logic [2:0] output_weight_write_bank;
    logic [8:0] output_weight_write_address;
    logic signed [7:0] output_weight_write_data;

    //========================================================
    // HIDDEN BIAS WRITE INTERFACE
    //========================================================

    logic hidden_bias_write_enable;
    logic [6:0] hidden_bias_write_address;
    logic signed [31:0] hidden_bias_write_data;

    //========================================================
    // OUTPUT BIAS WRITE INTERFACE
    //========================================================

    logic output_bias_write_enable;
    logic [4:0] output_bias_write_address;
    logic signed [31:0] output_bias_write_data;

    //========================================================
    // TEST MONITORING
    //========================================================

    integer errors;
    logic test_finished;

    //========================================================
    // EXPECTED VALUES
    //========================================================

    logic signed [7:0] expected_hidden_weight;
    logic signed [7:0] expected_output_weight;

    logic signed [31:0] expected_hidden_bias;
    logic signed [31:0] expected_output_bias;

    //========================================================
    // DUT INSTANTIATION
    //
    // Use the existing default model memory-file parameters.
    //
    // LOAD_INPUT_FROM_FILE is disabled because this test
    // does not need a preloaded image.
    //========================================================

    tpu_top #(

        .LOAD_INPUT_FROM_FILE(1'b0)

    ) dut (

        .clk(clk),
        .reset(reset),

        .start(start),

        // Image memory interface.
        .input_write_enable(input_write_enable),
        .input_write_address(input_write_address),
        .input_write_data(input_write_data),

        // Hidden weight write interface.
        .hidden_weight_write_enable(
            hidden_weight_write_enable
        ),

        .hidden_weight_write_bank(
            hidden_weight_write_bank
        ),

        .hidden_weight_write_address(
            hidden_weight_write_address
        ),

        .hidden_weight_write_data(
            hidden_weight_write_data
        ),

        // Output weight write interface.
        .output_weight_write_enable(
            output_weight_write_enable
        ),

        .output_weight_write_bank(
            output_weight_write_bank
        ),

        .output_weight_write_address(
            output_weight_write_address
        ),

        .output_weight_write_data(
            output_weight_write_data
        ),

        // Hidden bias write interface.
        .hidden_bias_write_enable(
            hidden_bias_write_enable
        ),

        .hidden_bias_write_address(
            hidden_bias_write_address
        ),

        .hidden_bias_write_data(
            hidden_bias_write_data
        ),

        // Output bias write interface.
        .output_bias_write_enable(
            output_bias_write_enable
        ),

        .output_bias_write_address(
            output_bias_write_address
        ),

        .output_bias_write_data(
            output_bias_write_data
        ),

        // TPU outputs.
        .predicted_class(predicted_class),

        .busy(busy),
        .done(done),

        .inference_cycles(inference_cycles)

    );

    //========================================================
    // CLOCK GENERATION
    //========================================================

    initial begin

        clk = 1'b0;

        forever #(CLOCK_PERIOD_NS / 2)
            clk = ~clk;

    end

    //========================================================
    // TASK: CHECK TEST RESULT
    //========================================================

    task automatic report_result(
        input logic passed,
        input string test_name
    );

        begin

            if (passed) begin

                $display(
                    "PASS: %s",
                    test_name
                );

            end

            else begin

                $display(
                    "FAIL: %s",
                    test_name
                );

                errors = errors + 1;

            end

        end

    endtask

    //========================================================
    // MAIN TEST SEQUENCE
    //========================================================

    initial begin

        //====================================================
        // INITIALIZE TESTBENCH SIGNALS
        //====================================================

        reset = 1'b1;
        start = 1'b0;

        input_write_enable = 1'b0;
        input_write_address = 10'd0;
        input_write_data = 8'd0;

        hidden_weight_write_enable = 1'b0;
        hidden_weight_write_bank = 3'd0;
        hidden_weight_write_address = 14'd0;
        hidden_weight_write_data = 8'sd0;

        output_weight_write_enable = 1'b0;
        output_weight_write_bank = 3'd0;
        output_weight_write_address = 9'd0;
        output_weight_write_data = 8'sd0;

        hidden_bias_write_enable = 1'b0;
        hidden_bias_write_address = 7'd0;
        hidden_bias_write_data = 32'sd0;

        output_bias_write_enable = 1'b0;
        output_bias_write_address = 5'd0;
        output_bias_write_data = 32'sd0;

        errors = 0;
        test_finished = 1'b0;

        expected_hidden_weight = -8'sd37;
        expected_output_weight = 8'sd91;

        expected_hidden_bias = 32'sd1234567;
        expected_output_bias = -32'sd7654321;

        //====================================================
        // DISPLAY TEST INFORMATION
        //====================================================

        $display("");
        $display("========================================");
        $display("TPU MEMORY WRITE INTERFACE TEST");
        $display("========================================");

        //====================================================
        // APPLY RESET
        //====================================================

        $display("");
        $display("Applying TPU reset...");

        repeat (10)
            @(posedge clk);

        @(negedge clk);

        reset = 1'b0;

        repeat (5)
            @(posedge clk);

        if (busy === 1'b0) begin

            $display(
                "PASS: TPU is idle after reset."
            );

        end

        else begin

            $display(
                "FAIL: TPU is not idle after reset."
            );

            errors = errors + 1;

        end

        //====================================================
        // TEST 1: HIDDEN WEIGHT WRITE
        //====================================================

        $display("");
        $display("----------------------------------------");
        $display("TEST 1: HIDDEN WEIGHT MEMORY");
        $display("----------------------------------------");

        // Write bank 1, address 100.
        //
        // Expected value: -37
        //
        // The write occurs on the next rising clock edge.

        @(negedge clk);

        hidden_weight_write_enable = 1'b1;
        hidden_weight_write_bank = 3'd1;
        hidden_weight_write_address = 14'd100;
        hidden_weight_write_data = expected_hidden_weight;

        @(posedge clk);

        @(negedge clk);

        hidden_weight_write_enable = 1'b0;

        #1;

        // Inspect the actual internal memory.

        if (dut.hidden_weight_bank1[100] ===
            expected_hidden_weight) begin

            report_result(
                1'b1,
                "Hidden weight bank 1 stored the correct value."
            );

        end

        else begin

            $display(
                "Expected: %0d, Actual: %0d",
                expected_hidden_weight,
                dut.hidden_weight_bank1[100]
            );

            report_result(
                1'b0,
                "Hidden weight bank 1 stored the correct value."
            );

        end

        //====================================================
        // TEST 2: OUTPUT WEIGHT WRITE
        //====================================================

        $display("");
        $display("----------------------------------------");
        $display("TEST 2: OUTPUT WEIGHT MEMORY");
        $display("----------------------------------------");

        // Write bank 3, address 50.
        //
        // Expected value: 91

        @(negedge clk);

        output_weight_write_enable = 1'b1;
        output_weight_write_bank = 3'd3;
        output_weight_write_address = 9'd50;
        output_weight_write_data = expected_output_weight;

        @(posedge clk);

        @(negedge clk);

        output_weight_write_enable = 1'b0;

        #1;

        if (dut.output_weight_bank3[50] ===
            expected_output_weight) begin

            report_result(
                1'b1,
                "Output weight bank 3 stored the correct value."
            );

        end

        else begin

            $display(
                "Expected: %0d, Actual: %0d",
                expected_output_weight,
                dut.output_weight_bank3[50]
            );

            report_result(
                1'b0,
                "Output weight bank 3 stored the correct value."
            );

        end

        //====================================================
        // TEST 3: HIDDEN BIAS WRITE
        //====================================================

        $display("");
        $display("----------------------------------------");
        $display("TEST 3: HIDDEN BIAS MEMORY");
        $display("----------------------------------------");

        // Write hidden bias address 10.
        //
        // Expected value: 1234567

        @(negedge clk);

        hidden_bias_write_enable = 1'b1;
        hidden_bias_write_address = 7'd10;
        hidden_bias_write_data = expected_hidden_bias;

        @(posedge clk);

        @(negedge clk);

        hidden_bias_write_enable = 1'b0;

        #1;

        if (dut.hidden_bias_memory[10] ===
            expected_hidden_bias) begin

            report_result(
                1'b1,
                "Hidden bias memory stored the correct value."
            );

        end

        else begin

            $display(
                "Expected: %0d, Actual: %0d",
                expected_hidden_bias,
                dut.hidden_bias_memory[10]
            );

            report_result(
                1'b0,
                "Hidden bias memory stored the correct value."
            );

        end

        //====================================================
        // TEST 4: OUTPUT BIAS WRITE
        //====================================================

        $display("");
        $display("----------------------------------------");
        $display("TEST 4: OUTPUT BIAS MEMORY");
        $display("----------------------------------------");

        // Write output bias address 5.
        //
        // Expected value: -7654321

        @(negedge clk);

        output_bias_write_enable = 1'b1;
        output_bias_write_address = 5'd5;
        output_bias_write_data = expected_output_bias;

        @(posedge clk);

        @(negedge clk);

        output_bias_write_enable = 1'b0;

        #1;

        if (dut.output_bias_memory[5] ===
            expected_output_bias) begin

            report_result(
                1'b1,
                "Output bias memory stored the correct value."
            );

        end

        else begin

            $display(
                "Expected: %0d, Actual: %0d",
                expected_output_bias,
                dut.output_bias_memory[5]
            );

            report_result(
                1'b0,
                "Output bias memory stored the correct value."
            );

        end

        //====================================================
        // TEST 5: BLOCK WRITES WHILE TPU IS BUSY
        //====================================================

        $display("");
        $display("----------------------------------------");
        $display("TEST 5: WRITE PROTECTION WHILE BUSY");
        $display("----------------------------------------");

        // Save the values already stored.
        //
        // We will attempt to overwrite all four locations
        // while the TPU is busy.
        //
        // The original values must remain unchanged.

        // Start TPU inference.

        @(negedge clk);

        start = 1'b1;

        @(negedge clk);

        start = 1'b0;

        // Wait until the TPU actually becomes busy.

        wait (busy === 1'b1);

        $display(
            "TPU entered busy state."
        );

        // Attempt to overwrite all four memory locations.

        @(negedge clk);

        hidden_weight_write_enable = 1'b1;
        hidden_weight_write_bank = 3'd1;
        hidden_weight_write_address = 14'd100;
        hidden_weight_write_data = 8'sd12;

        output_weight_write_enable = 1'b1;
        output_weight_write_bank = 3'd3;
        output_weight_write_address = 9'd50;
        output_weight_write_data = -8'sd12;

        hidden_bias_write_enable = 1'b1;
        hidden_bias_write_address = 7'd10;
        hidden_bias_write_data = 32'sd999;

        output_bias_write_enable = 1'b1;
        output_bias_write_address = 5'd5;
        output_bias_write_data = -32'sd999;

        // The next rising edge occurs while busy is high.

        @(posedge clk);

        @(negedge clk);

        // Disable all write enables.

        hidden_weight_write_enable = 1'b0;
        output_weight_write_enable = 1'b0;

        hidden_bias_write_enable = 1'b0;
        output_bias_write_enable = 1'b0;

        #1;

        // Verify that the original values were preserved.

        if (dut.hidden_weight_bank1[100] ===
            expected_hidden_weight) begin

            report_result(
                1'b1,
                "Hidden weight write blocked while busy."
            );

        end

        else begin

            $display(
                "ERROR: Hidden weight changed to %0d",
                dut.hidden_weight_bank1[100]
            );

            report_result(
                1'b0,
                "Hidden weight write blocked while busy."
            );

        end

        if (dut.output_weight_bank3[50] ===
            expected_output_weight) begin

            report_result(
                1'b1,
                "Output weight write blocked while busy."
            );

        end

        else begin

            $display(
                "ERROR: Output weight changed to %0d",
                dut.output_weight_bank3[50]
            );

            report_result(
                1'b0,
                "Output weight write blocked while busy."
            );

        end

        if (dut.hidden_bias_memory[10] ===
            expected_hidden_bias) begin

            report_result(
                1'b1,
                "Hidden bias write blocked while busy."
            );

        end

        else begin

            $display(
                "ERROR: Hidden bias changed to %0d",
                dut.hidden_bias_memory[10]
            );

            report_result(
                1'b0,
                "Hidden bias write blocked while busy."
            );

        end

        if (dut.output_bias_memory[5] ===
            expected_output_bias) begin

            report_result(
                1'b1,
                "Output bias write blocked while busy."
            );

        end

        else begin

            $display(
                "ERROR: Output bias changed to %0d",
                dut.output_bias_memory[5]
            );

            report_result(
                1'b0,
                "Output bias write blocked while busy."
            );

        end

        //====================================================
        // FINAL TEST SUMMARY
        //====================================================

        $display("");
        $display("");
        $display("========================================");
        $display("TPU MEMORY WRITE TEST SUMMARY");
        $display("========================================");

        $display(
            "Hidden weight : %0d",
            dut.hidden_weight_bank1[100]
        );

        $display(
            "Output weight : %0d",
            dut.output_weight_bank3[50]
        );

        $display(
            "Hidden bias   : %0d",
            dut.hidden_bias_memory[10]
        );

        $display(
            "Output bias   : %0d",
            dut.output_bias_memory[5]
        );

        $display(
            "Total errors  : %0d",
            errors
        );

        if (errors == 0) begin

            $display("");
            $display("========================================");
            $display("TPU MEMORY WRITE TEST PASSED");
            $display("========================================");

        end

        else begin

            $display("");
            $display("========================================");
            $display("TPU MEMORY WRITE TEST FAILED");
            $display("========================================");

        end

        test_finished = 1'b1;

        #100;

        $finish;

    end

    //========================================================
    // SIMULATION TIMEOUT
    //
    // This test should finish quickly. The timeout protects
    // against a failure to enter the busy state.
    //========================================================

    initial begin

        repeat (1000)
            @(posedge clk);

        if (!test_finished) begin

            $display("");
            $display("========================================");
            $display("ERROR: MEMORY TEST TIMEOUT");
            $display("========================================");

            $fatal(
                1,
                "TPU memory write test timed out."
            );

        end

    end

endmodule
