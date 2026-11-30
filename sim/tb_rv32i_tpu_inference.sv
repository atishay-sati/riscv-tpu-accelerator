
`timescale 1ns / 1ps

//============================================================
// Testbench: tb_rv32i_tpu_inference
//
// Description:
// Verifies CPU-controlled TPU inference.
//
// Tests:
//   1. Loads 784 pixels from pixels.mem.
//   2. Initializes CPU data memory.
//   3. Runs the CPU program.
//   4. Monitors all CPU-to-TPU pixel writes.
//   5. Checks the prediction.
//   6. Checks the TPU inference cycle count.
//
// Pixel writes are checked through the actual signals
// connected to the tpu_accelerator instance.
//============================================================

module tb_rv32i_tpu_inference;

    //========================================================
    // Clock and reset
    //========================================================

    logic clk;
    logic reset;

    //========================================================
    // CPU debug signals
    //========================================================

    logic [31:0] pc;
    logic [31:0] current_instruction;
    logic [2:0]  current_state;

    logic instruction_done;
    logic illegal_instruction;

    //========================================================
    // Testbench storage
    //========================================================

    logic [7:0] pixel_bytes [0:783];

    integer i;
    integer cycle_count;

    integer transfer_count;
    integer transfer_errors;
    integer inference_errors;
    integer total_errors;

    logic [9:0] monitored_address;
    logic [7:0] monitored_data;

    localparam integer IMAGE_SIZE = 784;
    localparam [31:0] COMPLETION_MARKER = 32'd123;

    //========================================================
    // Clock generation
    //========================================================

    initial begin
        clk = 1'b0;
        forever #5 clk = ~clk;
    end

    //========================================================
    // Device under test
    //========================================================

    rv32i_cpu #(
        .DATA_FILE("")
    ) uut (
        .clk                 (clk),
        .reset               (reset),

        .pc                  (pc),
        .current_instruction (current_instruction),
        .current_state       (current_state),

        .instruction_done    (instruction_done),
        .illegal_instruction (illegal_instruction)
    );

    //========================================================
    // Monitor actual CPU-to-TPU pixel writes
    //
    // These signals are declared directly in rv32i_cpu.sv:
    //
    //   tpu_input_write_enable
    //   tpu_input_write_address
    //   tpu_input_write_data
    //
    // This avoids assuming the internal memory structure
    // inside tpu_top.
    //========================================================

    always @(posedge clk) begin

        if (reset) begin

            transfer_count  = 0;
            transfer_errors = 0;

        end

        else if (uut.tpu_input_write_enable) begin

            monitored_address = uut.tpu_input_write_address;
            monitored_data    = uut.tpu_input_write_data;

            transfer_count = transfer_count + 1;

            if (monitored_address >= IMAGE_SIZE) begin

                if (transfer_errors < 20) begin
                    $display(
                        "ERROR: Invalid TPU write address: %0d",
                        monitored_address
                    );
                end

                transfer_errors = transfer_errors + 1;

            end

            else if (
                monitored_data !== pixel_bytes[monitored_address]
            ) begin

                if (transfer_errors < 20) begin

                    $display(
                        "PIXEL MISMATCH: address=%0d expected=%h actual=%h",
                        monitored_address,
                        pixel_bytes[monitored_address],
                        monitored_data
                    );

                end

                transfer_errors = transfer_errors + 1;

            end

        end

    end

    //========================================================
    // Main test sequence
    //========================================================

    initial begin

        reset = 1'b1;

        cycle_count = 0;
        inference_errors = 0;
        total_errors = 0;

        $display("\n");
        $display("================================================");
        $display("       CPU-TO-TPU INFERENCE TEST");
        $display("================================================");

        //====================================================
        // STEP 1: Load pixel file
        //====================================================

        $display("\nLoading mem_files/pixels.mem...");

        $readmemh("mem_files/pixels.mem", pixel_bytes);

        #1;

        for (i = 0; i < IMAGE_SIZE; i = i + 1) begin

            if (^pixel_bytes[i] === 1'bx) begin

                $display(
                    "ERROR: Unknown pixel at index %0d",
                    i
                );

                inference_errors = inference_errors + 1;

            end

        end

        $display("First four pixels:");

        $display(
            "%h %h %h %h",
            pixel_bytes[0],
            pixel_bytes[1],
            pixel_bytes[2],
            pixel_bytes[3]
        );

        //====================================================
        // STEP 2: Initialize CPU data memory
        //
        // Four pixels are packed into each 32-bit word.
        //
        // Little-endian arrangement:
        //
        // [7:0]   = pixel 0
        // [15:8]  = pixel 1
        // [23:16] = pixel 2
        // [31:24] = pixel 3
        //
        // 784 / 4 = 196 words.
        //====================================================

        $display("\nInitializing CPU data memory...");

        for (i = 0; i < 196; i = i + 1) begin

            uut.data_mem.memory[i] = {
                pixel_bytes[4*i + 3],
                pixel_bytes[4*i + 2],
                pixel_bytes[4*i + 1],
                pixel_bytes[4*i]
            };

        end

        $display("CPU data memory initialized.");

        $display(
            "Data memory word 0 = %h",
            uut.data_mem.memory[0]
        );

        $display(
            "Data memory word 1 = %h",
            uut.data_mem.memory[1]
        );

        //====================================================
        // STEP 3: Reset CPU
        //====================================================

        $display("\nApplying reset...");

        repeat (5) @(posedge clk);

        @(negedge clk);

        reset = 1'b0;

        $display("Reset released.");
        $display("Starting CPU execution.");

        //====================================================
        // STEP 4: Wait for CPU completion
        //====================================================

        while (
            (uut.datapath.registers.registers[24]
                !== COMPLETION_MARKER)
            &&
            (cycle_count < 500000)
            &&
            (illegal_instruction !== 1'b1)
        ) begin

            @(posedge clk);
            #1;

            cycle_count = cycle_count + 1;

        end

        // Allow final signals to settle.
        #1;

        //====================================================
        // STEP 5: CPU execution result
        //====================================================

        $display("\n----------------------------------------");
        $display("CPU PROGRAM EXECUTION");
        $display("----------------------------------------");

        if (illegal_instruction === 1'b1) begin

            $display("FAIL: Illegal instruction detected.");

            inference_errors = inference_errors + 1;

        end

        else if (
            uut.datapath.registers.registers[24]
            === COMPLETION_MARKER
        ) begin

            $display("PASS: CPU program completed.");

        end

        else begin

            $display("FAIL: CPU program timed out.");

            inference_errors = inference_errors + 1;

        end

        //====================================================
        // STEP 6: CPU register diagnostics
        //====================================================

        $display("\n----------------------------------------");
        $display("CPU REGISTER DEBUG");
        $display("----------------------------------------");

        $display("x1  source pointer   = %h",
                 uut.datapath.registers.registers[1]);

        $display("x2  destination ptr  = %h",
                 uut.datapath.registers.registers[2]);

        $display("x3  remaining pixels = %h",
                 uut.datapath.registers.registers[3]);

        $display("x5  TPU start value  = %h",
                 uut.datapath.registers.registers[5]);

        $display("x6  MMIO base        = %h",
                 uut.datapath.registers.registers[6]);

        $display("x7  TPU status       = %h",
                 uut.datapath.registers.registers[7]);

        $display("x8  status bit       = %h",
                 uut.datapath.registers.registers[8]);

        $display("x9  prediction       = %h",
                 uut.datapath.registers.registers[9]);

        $display("x10 inference cycles = %h",
                 uut.datapath.registers.registers[10]);

        $display("x24 completion       = %h",
                 uut.datapath.registers.registers[24]);

        //====================================================
        // STEP 7: Pixel transfer verification
        //====================================================

        $display("\n----------------------------------------");
        $display("TPU PIXEL TRANSFER CHECK");
        $display("----------------------------------------");

        $display(
            "Total pixel write transactions = %0d",
            transfer_count
        );

        $display(
            "Pixel data mismatches           = %0d",
            transfer_errors
        );

        if (transfer_count != IMAGE_SIZE) begin

            $display(
                "FAIL: Expected 784 writes, received %0d.",
                transfer_count
            );

            inference_errors = inference_errors + 1;

        end

        else if (transfer_errors != 0) begin

            $display("FAIL: Pixel transfer contained mismatches.");

        end

        else begin

            $display("PASS: All 784 pixel writes verified.");

        end

        //====================================================
        // STEP 8: TPU interface diagnostics
        //====================================================

        $display("\n----------------------------------------");
        $display("TPU INTERFACE DEBUG");
        $display("----------------------------------------");

        $display("TPU busy             = %b", uut.tpu_busy);
        $display("TPU done             = %b", uut.tpu_done);
        $display("TPU start            = %b", uut.tpu_start);

        $display(
            "TPU predicted class  = %0d",
            uut.tpu_predicted_class
        );

        $display(
            "TPU inference cycles = %0d",
            uut.tpu_inference_cycles
        );

        //====================================================
        // STEP 9: Prediction verification
        //====================================================

        $display("\n----------------------------------------");
        $display("TPU PREDICTION");
        $display("----------------------------------------");

        if (
            (^uut.datapath.registers.registers[9]) === 1'bx
        ) begin

            $display("FAIL: Prediction contains unknown bits.");

            inference_errors = inference_errors + 1;

        end

        else if (
            uut.datapath.registers.registers[9] > 31
        ) begin

            $display("FAIL: Prediction outside valid class range.");

            inference_errors = inference_errors + 1;

        end

        else begin

            $display(
                "PASS: TPU returned class %0d.",
                uut.datapath.registers.registers[9]
            );

        end

        //====================================================
        // STEP 10: Inference cycle verification
        //====================================================

        $display("\n----------------------------------------");
        $display("TPU INFERENCE CYCLES");
        $display("----------------------------------------");

        if (
            (^uut.datapath.registers.registers[10]) === 1'bx
        ) begin

            $display("FAIL: Cycle count contains unknown bits.");

            inference_errors = inference_errors + 1;

        end

        else if (
            uut.datapath.registers.registers[10] == 0
        ) begin

            $display("FAIL: TPU inference cycle count is zero.");

            inference_errors = inference_errors + 1;

        end

        else begin

            $display(
                "PASS: TPU inference cycles = %0d",
                uut.datapath.registers.registers[10]
            );

        end

        //====================================================
        // STEP 11: Final summary
        //====================================================

        total_errors = transfer_errors + inference_errors;

        $display("\n================================================");
        $display("                 TEST SUMMARY");
        $display("================================================");

        $display("CPU clock cycles: %0d", cycle_count);

        $display(
            "Pixel writes:     %0d",
            transfer_count
        );

        $display(
            "Predicted class:  %0d",
            uut.datapath.registers.registers[9]
        );

        $display(
            "TPU cycles:       %0d",
            uut.datapath.registers.registers[10]
        );

        $display(
            "Pixel errors:     %0d",
            transfer_errors
        );

        $display(
            "Inference errors: %0d",
            inference_errors
        );

        $display(
            "Total errors:     %0d",
            total_errors
        );

        if (total_errors == 0) begin

            $display("\nCPU-TO-TPU INFERENCE TEST PASSED");

        end

        else begin

            $display("\nCPU-TO-TPU INFERENCE TEST FAILED");

        end

        $display("================================================");

        $finish;

    end

endmodule
