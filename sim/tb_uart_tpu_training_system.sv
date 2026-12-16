`timescale 1ns / 1ps

// ============================================================
// Testbench: tb_uart_tpu_training_system
//
// Purpose:
//   Stage C full end-to-end verification of the C-compiled
//   RV32I firmware (programs/program.mem) and multi-command
//   UART protocol across uart_rx_pin / uart_tx_pin:
//
//   Test 1 (0xAA Predict):
//     Sends pre-trained test image -> verifies FPGA returns 30.
//
//   Test 2 (0xBB Live Fine-Tuning -> Class 13):
//     Sends 0xBB + target(13) + 784 pixels until UART returns 13,
//     then sends a standalone 0xAA Predict packet to confirm
//     learned weights persist across UART transactions!
//
//   Test 3 (0xCC Blank-Slate Randomize + Scratch Training -> Class 7):
//     Sends single-byte 0xCC command -> verifies biases zeroed
//     and scratch_mode_active = 1 (persisting across packets!),
//     trains toward Class 7 using lr_preset = 1 (0x27), and
//     confirms a standalone 0xAA Predict packet returns Class 7!
// ============================================================
module tb_uart_tpu_training_system;

    localparam integer CLOCK_FREQ_HZ = 100_000_000;
    localparam integer SIM_BAUD_RATE = 5_000_000; // 20 clocks/bit for fast sim

    logic clk = 1'b0;
    always #5 clk = ~clk; // 100 MHz

    logic       reset;
    logic       uart_rx_pin;
    logic       uart_tx_pin;
    logic       controller_busy;
    logic       tpu_busy;
    logic       packet_done;
    logic       packet_error;
    logic [4:0] predicted_class;

    // Host UART helper modules (reusing verified uart_tx / uart_rx!)
    logic [7:0] host_tx_byte;
    logic       host_tx_start;
    logic       host_tx_busy;
    logic       host_tx_done;

    logic [7:0] host_rx_byte;
    logic       host_rx_valid;
    logic       host_rx_framing_err;

    uart_tx #(
        .CLOCK_FREQ_HZ(CLOCK_FREQ_HZ),
        .BAUD_RATE    (SIM_BAUD_RATE)
    ) host_transmitter (
        .clk     (clk),
        .reset   (reset),
        .data_in (host_tx_byte),
        .tx_start(host_tx_start),
        .tx      (uart_rx_pin),
        .tx_busy (host_tx_busy),
        .tx_done (host_tx_done)
    );

    uart_rx #(
        .CLOCK_FREQ_HZ(CLOCK_FREQ_HZ),
        .BAUD_RATE    (SIM_BAUD_RATE)
    ) host_receiver (
        .clk          (clk),
        .reset        (reset),
        .rx           (uart_tx_pin),
        .data_out     (host_rx_byte),
        .data_valid   (host_rx_valid),
        .framing_error(host_rx_framing_err),
        .rx_sync      ()
    );

    // --------------------------------------------------------
    // Full UART + RV32I (running C-compiled program.mem!) + TPU
    // --------------------------------------------------------
    uart_tpu_system #(
        .CLOCK_FREQ_HZ   (CLOCK_FREQ_HZ),
        .BAUD_RATE       (SIM_BAUD_RATE),
        .INSTRUCTION_FILE("programs/program.mem")
    ) dut (
        .clk            (clk),
        .reset          (reset),
        .uart_rx_pin    (uart_rx_pin),
        .uart_tx_pin    (uart_tx_pin),
        .controller_busy(controller_busy),
        .tpu_busy       (tpu_busy),
        .packet_done    (packet_done),
        .packet_error   (packet_error),
        .predicted_class(predicted_class)
    );

    // --------------------------------------------------------
    // Helper tasks
    // --------------------------------------------------------
    logic [7:0] test_image [0:783];
    integer     illegal_seen;

    always @(posedge clk) begin
        if (reset)
            illegal_seen <= 0;
        else if (!dut.cpu_reset && dut.cpu_illegal_instruction)
            illegal_seen <= illegal_seen + 1;
    end

    task automatic send_byte(input [7:0] b);
        begin
            @(negedge clk);
            while (host_tx_busy) @(negedge clk);
            host_tx_byte  = b;
            host_tx_start = 1'b1;
            @(negedge clk);
            host_tx_start = 1'b0;
            wait (host_tx_done == 1'b1);
        end
    endtask

    // 0xAA + 784 bytes -> returns 1-byte prediction
    task automatic uart_predict(
        input  logic [7:0] img [0:783],
        output logic [7:0] resp
    );
        integer idx;
        begin
            fork
                begin
                    send_byte(8'hAA);
                    for (idx = 0; idx < 784; idx = idx + 1)
                        send_byte(img[idx]);
                end
                begin
                    wait (host_rx_valid == 1'b1);
                    resp = host_rx_byte;
                end
            join
            repeat (20) @(negedge clk);
        end
    endtask

    // 0xBB + param + 784 bytes -> returns 1-byte post-update prediction
    task automatic uart_train_sample(
        input  logic [7:0] param_byte,
        input  logic [7:0] img [0:783],
        output logic [7:0] resp
    );
        integer idx;
        begin
            fork
                begin
                    send_byte(8'hBB);
                    send_byte(param_byte);
                    for (idx = 0; idx < 784; idx = idx + 1)
                        send_byte(img[idx]);
                end
                begin
                    wait (host_rx_valid == 1'b1);
                    resp = host_rx_byte;
                end
            join
            repeat (20) @(negedge clk);
        end
    endtask

    // 0xCC -> 1-byte wipe & randomize command -> returns 1-byte ack
    task automatic uart_randomize_weights(output logic [7:0] resp);
        begin
            fork
                begin
                    send_byte(8'hCC);
                end
                begin
                    wait (host_rx_valid == 1'b1);
                    resp = host_rx_byte;
                end
            join
            repeat (20) @(negedge clk);
        end
    endtask

    // --------------------------------------------------------
    // Main test sequence
    // --------------------------------------------------------
    logic [7:0] rx_pred;
    integer     step;
    integer     k;

    initial begin
        $display("==========================================================");
        $display("STARTING STAGE C: tb_uart_tpu_training_system (C Firmware)");
        $display("==========================================================");

        $readmemh("mem_files/dense_layer_test/input_pixels.mem", test_image);

        reset         = 1'b1;
        host_tx_byte  = 8'h00;
        host_tx_start = 1'b0;

        repeat (10) @(negedge clk);
        reset = 1'b0;
        repeat (10) @(negedge clk);

        // ====================================================
        // TEST 1: 0xAA Predict on Pre-Trained Model
        // ====================================================
        uart_predict(test_image, rx_pred);
        $display("[Test 1] 0xAA Predict response = %0d (expected 30)", rx_pred);
        if (rx_pred !== 8'd30)
            $fatal(1, "FAIL: Expected initial prediction 30, got %0d", rx_pred);

        // ====================================================
        // TEST 2: 0xBB Live Fine-Tuning -> Class 13 (Sun)
        // ====================================================
        for (step = 1; step <= 6; step = step + 1) begin
            if (rx_pred != 8'd13) begin
                // lr_preset = 0 (default fine-tune), target_class = 13
                uart_train_sample(8'd13, test_image, rx_pred);
                $display("         0xBB Fine-Tune Step %0d -> UART returned pred = %0d",
                         step, rx_pred);
            end
        end

        if (rx_pred !== 8'd13)
            $fatal(1, "FAIL: Fine-tuning over UART did not converge to 13!");

        // Verify persistence with a standalone 0xAA Predict packet!
        uart_predict(test_image, rx_pred);
        $display("         Standalone 0xAA Predict check -> %0d (expected 13)", rx_pred);
        if (rx_pred !== 8'd13)
            $fatal(1, "FAIL: Learned weights did not persist across 0xAA packet!");
        $display("PASS [Test 2]: Live 0xBB fine-tuning + 0xAA persistence verified!");

        // ====================================================
        // TEST 3: 0xCC Randomize + Train From Scratch -> Class 7
        // ====================================================
        uart_randomize_weights(rx_pred);
        $display("[Test 3] 0xCC Randomize completed (ack byte = %0d).", rx_pred);

        if (dut.cpu.tpu_accelerator.scratch_mode_active !== 1'b1)
            $fatal(1, "FAIL: scratch_mode_active was not set or got cleared!");

        for (k = 0; k < 32; k = k + 1)
            if (dut.cpu.tpu_accelerator.output_bias_memory[k] !== 32'sd0)
                $fatal(1, "FAIL: output_bias_memory[%0d] not zeroed by 0xCC!", k);

        // Train from blank-slate random weights toward Class 7 (lr_preset=1 -> 0x20 | 7 = 0x27)
        rx_pred = 8'hFF;
        for (step = 1; step <= 8; step = step + 1) begin
            if (rx_pred != 8'd7) begin
                uart_train_sample(8'h27, test_image, rx_pred);
                $display("         0xBB Scratch Step %0d (lr_preset=1) -> pred = %0d",
                         step, rx_pred);
            end
        end

        if (rx_pred !== 8'd7)
            $fatal(1, "FAIL: Scratch training over UART did not converge to Class 7!");

        // Standalone 0xAA check confirming scratch_mode_active survived packet reset!
        uart_predict(test_image, rx_pred);
        $display("         Post-scratch standalone 0xAA Predict -> %0d (expected 7)", rx_pred);
        if (rx_pred !== 8'd7)
            $fatal(1, "FAIL: Post-scratch 0xAA Predict returned %0d instead of 7!", rx_pred);

        if (illegal_seen !== 0)
            $fatal(1, "FAIL: CPU encountered %0d illegal instructions in C firmware!", illegal_seen);

        $display("PASS [Test 3]: 0xCC Blank-Slate Wipe + Scratch Training + 0xAA Predict verified!");
        $display("==========================================================");
        $display("ALL STAGE C UART + C FIRMWARE TESTS PASSED!");
        $display("==========================================================");
        $finish;
    end

endmodule
