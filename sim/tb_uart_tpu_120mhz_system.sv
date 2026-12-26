`timescale 1ns / 1ps

// ============================================================
// Testbench: tb_uart_tpu_144mhz_system
//
// Purpose:
//   End-to-end Stage 0 verification of the single-domain
//   144 MHz MMCM + 3,000,000 Baud UART + RV32I + INT8 TPU system.
//   (Module name preserved as tb_uart_tpu_120mhz_system so it
//   drops directly into the existing Vivado simulation top.)
//
//   - TEST_USE_MMCM = 1 (default, for Vivado XSim):
//       Drives 100.000 MHz on dut.clk, waits for MMCME2_BASE lock
//       and sys_reset deassertion, and verifies dut.sys_clk runs
//       at ~144.000 MHz (6.944 ns period).
//   - TEST_USE_MMCM = 0 (for Icarus / Verilator / fast bypass):
//       Bypasses MMCME2_BASE and drives ~144 MHz directly on dut.clk.
//
//   Tests:
//     Test 0: MMCM lock + 144 MHz sys_clk frequency verification
//     Test 1: 0xAA Predict @ 3 MBaud -> expects Class 30
//     Test 2: 0xBB Live Fine-Tuning -> Class 13 + 0xAA persistence
//     Test 3: 0xCC Wipe + Scratch Training -> Class 7 + 0xAA persistence
// ============================================================

module tb_uart_tpu_144mhz_system #(
    parameter bit TEST_USE_MMCM = 1'b1
);

    localparam integer DUT_SYS_CLK_HZ = 144_000_000;
    localparam integer TEST_BAUD_RATE = 3_000_000; // Exact 48 clks/bit @ 144 MHz

    // --------------------------------------------------------
    // Clocks:
    //   board_clk : 100.000 MHz Basys 3 oscillator (10.000 ns)
    //   host_clk  : ~144.009 MHz async host UART clock (6.944 ns, 0.006% err)
    // --------------------------------------------------------
    logic board_clk = 1'b0;
    always #5.000 board_clk = ~board_clk;

    logic host_clk = 1'b0;
    always #3.472 host_clk = ~host_clk;

    logic dut_clk_in;
    assign dut_clk_in = TEST_USE_MMCM ? board_clk : host_clk;

    // --------------------------------------------------------
    // System & Host UART Signals
    // --------------------------------------------------------
    logic       reset;
    logic       uart_rx_pin;
    logic       uart_tx_pin;
    logic       controller_busy;
    logic       tpu_busy;
    logic       packet_done;
    logic       packet_error;
    logic [4:0] predicted_class;

    logic [7:0] host_tx_byte;
    logic       host_tx_start;
    logic       host_tx_busy;
    logic       host_tx_done;
    logic [7:0] host_rx_byte;
    logic       host_rx_valid;
    logic       host_rx_framing_err;

    // --------------------------------------------------------
    // Host UART Transmitter & Receiver (144 MHz / 3,000,000 Baud)
    // --------------------------------------------------------
    uart_tx #(
        .CLOCK_FREQ_HZ(DUT_SYS_CLK_HZ),
        .BAUD_RATE    (TEST_BAUD_RATE)
    ) host_transmitter (
        .clk     (host_clk),
        .reset   (reset),
        .data_in (host_tx_byte),
        .tx_start(host_tx_start),
        .tx      (uart_rx_pin),
        .tx_busy (host_tx_busy),
        .tx_done (host_tx_done)
    );

    uart_rx #(
        .CLOCK_FREQ_HZ(DUT_SYS_CLK_HZ),
        .BAUD_RATE    (TEST_BAUD_RATE)
    ) host_receiver (
        .clk          (host_clk),
        .reset        (reset),
        .rx           (uart_tx_pin),
        .data_out     (host_rx_byte),
        .data_valid   (host_rx_valid),
        .framing_error(host_rx_framing_err),
        .rx_sync      ()
    );

    // --------------------------------------------------------
    // DUT: 144 MHz Single-Clock UART + RV32I + INT8 TPU System
    // --------------------------------------------------------
    uart_tpu_system #(
        .CLOCK_FREQ_HZ   (DUT_SYS_CLK_HZ),
        .BAUD_RATE       (TEST_BAUD_RATE),
        .USE_MMCM        (TEST_USE_MMCM),
        .INSTRUCTION_FILE("programs/program.mem")
    ) dut (
        .clk            (dut_clk_in),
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
    // Error & Illegal Instruction Monitors (in DUT sys_clk domain)
    // --------------------------------------------------------
    logic [7:0] test_image [0:783];
    integer     illegal_seen;
    integer     packet_err_seen;
    integer     host_framing_err_seen;

    always @(posedge dut.sys_clk) begin
        if (dut.sys_reset) begin
            illegal_seen    <= 0;
            packet_err_seen <= 0;
        end else begin
            if (!dut.cpu_reset && dut.cpu_illegal_instruction)
                illegal_seen <= illegal_seen + 1;
            if (packet_error)
                packet_err_seen <= packet_err_seen + 1;
        end
    end

    always @(posedge host_clk) begin
        if (reset)
            host_framing_err_seen <= 0;
        else if (host_rx_framing_err)
            host_framing_err_seen <= host_framing_err_seen + 1;
    end

    // --------------------------------------------------------
    // UART Helper Tasks (on host_clk @ 3,000,000 Baud)
    // --------------------------------------------------------
    task automatic send_byte(input [7:0] b);
        begin
            @(negedge host_clk);
            while (host_tx_busy) @(negedge host_clk);
            host_tx_byte  = b;
            host_tx_start = 1'b1;
            @(negedge host_clk);
            host_tx_start = 1'b0;
            wait (host_tx_done == 1'b1);
        end
    endtask

    task automatic recv_byte(output logic [7:0] resp);
        begin
            wait (host_rx_valid == 1'b1);
            resp = host_rx_byte;
            wait (host_rx_valid == 1'b0);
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
                    recv_byte(resp);
                end
            join
            repeat (20) @(negedge host_clk);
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
                    recv_byte(resp);
                end
            join
            repeat (20) @(negedge host_clk);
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
                    recv_byte(resp);
                end
            join
            repeat (20) @(negedge host_clk);
        end
    endtask

    // --------------------------------------------------------
    // Main Test Sequence
    // --------------------------------------------------------
    logic [7:0] rx_pred;
    integer     step;
    integer     k;
    realtime    t_start;
    realtime    t_end;
    real        measured_period_ns;
    real        measured_freq_mhz;

    initial begin
        $display("==============================================================");
        $display("STARTING STAGE 0 TEST: tb_uart_tpu_144mhz_system");
        $display("  TEST_USE_MMCM = %0d | Target sys_clk = 144 MHz | Baud = %0d",
                 TEST_USE_MMCM, TEST_BAUD_RATE);
        $display("==============================================================");

        $readmemh("mem_files/dense_layer_test/input_pixels.mem", test_image);

        reset         = 1'b1;
        host_tx_byte  = 8'h00;
        host_tx_start = 1'b0;

        // Hold external reset for 200 ns (20 cycles of 100 MHz board_clk)
        repeat (20) @(negedge board_clk);
        reset = 1'b0;

        // ====================================================
        // TEST 0: Wait for MMCM Lock & Verify 144 MHz sys_clk
        // ====================================================
        fork
            begin : wait_lock
                wait (dut.sys_reset === 1'b0);
                disable lock_timeout;
            end
            begin : lock_timeout
                #100_000; // 100 us timeout guard
                $fatal(1, "FAIL [Test 0]: Timed out waiting for MMCM lock / sys_reset == 0!");
            end
        join

        // Measure 10 consecutive cycles of dut.sys_clk
        @(posedge dut.sys_clk);
        t_start = $realtime;
        repeat (10) @(posedge dut.sys_clk);
        t_end = $realtime;

        measured_period_ns = (t_end - t_start) / 10.0;
        measured_freq_mhz  = 1000.0 / measured_period_ns;

        $display("[Test 0] MMCM unlocked->locked OK! Measured sys_clk = %.3f MHz (period = %.3f ns)",
                 measured_freq_mhz, measured_period_ns);

        if (measured_freq_mhz < 143.0 || measured_freq_mhz > 145.0)
            $fatal(1, "FAIL [Test 0]: Expected ~144.0 MHz sys_clk, got %.3f MHz!",
                   measured_freq_mhz);

        repeat (20) @(negedge host_clk);

        // ====================================================
        // TEST 1: 0xAA Predict on Pre-Trained Model @ 3 MBaud
        // ====================================================
        uart_predict(test_image, rx_pred);
        $display("[Test 1] 0xAA Predict response = %0d (expected 30)", rx_pred);
        if (rx_pred !== 8'd30)
            $fatal(1, "FAIL [Test 1]: Expected initial prediction 30, got %0d", rx_pred);

        // ====================================================
        // TEST 2: 0xBB Live Fine-Tuning -> Class 13 (Sun)
        // ====================================================
        for (step = 1; step <= 6; step = step + 1) begin
            if (rx_pred != 8'd13) begin
                uart_train_sample(8'd13, test_image, rx_pred);
                $display("         0xBB Fine-Tune Step %0d -> UART returned pred = %0d",
                         step, rx_pred);
            end
        end
        if (rx_pred !== 8'd13)
            $fatal(1, "FAIL [Test 2]: Fine-tuning over 3 MBaud UART did not converge to 13!");

        uart_predict(test_image, rx_pred);
        $display("         Standalone 0xAA Predict check -> %0d (expected 13)", rx_pred);
        if (rx_pred !== 8'd13)
            $fatal(1, "FAIL [Test 2]: Learned weights did not persist across 0xAA packet!");
        $display("PASS [Test 2]: Live 0xBB fine-tuning + 0xAA persistence verified @ 144 MHz!");

        // ====================================================
        // TEST 3: 0xCC Randomize + Train From Scratch -> Class 7
        // ====================================================
        uart_randomize_weights(rx_pred);
        $display("[Test 3] 0xCC Randomize completed (ack byte = %0d).", rx_pred);

        if (dut.cpu.tpu_accelerator.scratch_mode_active !== 1'b1)
            $fatal(1, "FAIL [Test 3]: scratch_mode_active was not set or got cleared!");

        for (k = 0; k < 32; k = k + 1) begin
            if (dut.cpu.tpu_accelerator.output_bias_memory[k] !== 32'sd0)
                $fatal(1, "FAIL [Test 3]: output_bias_memory[%0d] not zeroed by 0xCC!", k);
        end

        rx_pred = 8'hFF;
        for (step = 1; step <= 8; step = step + 1) begin
            if (rx_pred != 8'd7) begin
                uart_train_sample(8'h27, test_image, rx_pred);
                $display("         0xBB Scratch Step %0d (lr_preset=1) -> pred = %0d",
                         step, rx_pred);
            end
        end
        if (rx_pred !== 8'd7)
            $fatal(1, "FAIL [Test 3]: Scratch training over 3 MBaud UART did not converge to 7!");

        uart_predict(test_image, rx_pred);
        $display("         Post-scratch standalone 0xAA Predict -> %0d (expected 7)", rx_pred);
        if (rx_pred !== 8'd7)
            $fatal(1, "FAIL [Test 3]: Post-scratch 0xAA Predict returned %0d instead of 7!", rx_pred);

        // ====================================================
        // Final Integrity Checks
        // ====================================================
        if (illegal_seen !== 0)
            $fatal(1, "FAIL: CPU encountered %0d illegal instructions!", illegal_seen);
        if (packet_err_seen !== 0)
            $fatal(1, "FAIL: DUT flagged %0d UART packet/framing errors!", packet_err_seen);
        if (host_framing_err_seen !== 0)
            $fatal(1, "FAIL: Host UART RX flagged %0d framing errors!", host_framing_err_seen);

        $display("==============================================================");
        $display("ALL STAGE 0 (144 MHz MMCM + 3 MBaud) SYSTEM TESTS PASSED!");
        $display("==============================================================");
        $finish;
    end

endmodule
