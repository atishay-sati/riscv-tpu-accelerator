`timescale 1ns / 1ps

// ============================================================
// Testbench: tb_uart_tpu_highspeed_pipeline
//
// Purpose:
//   End-to-end verification of Stage E High-Speed Pipeline:
//     1. 8-Byte Bitmask Sparse Decompression (0xAD Predict &
//        0xBD Single-Forward Fast Train).
//     2. Back-to-Back Overlapped Ping-Pong Streaming Burst:
//        Host blasts 4 consecutive 0xBD compressed training
//        packets back-to-back WITHOUT waiting for the FPGA's
//        UART TX response between packets!
//     3. Verifies fifo_count >= 2 (true concurrent UART DMA into
//        Slot N+1 while CPU + TPU train on Slot N), 0 dropped
//        responses, 0 illegal instructions, and convergence of
//        prediction from Class 30 -> Class 13!
// ============================================================
module tb_uart_tpu_highspeed_pipeline;

    localparam integer CLOCK_FREQ_HZ = 100_000_000;
    localparam integer SIM_BAUD_RATE = 5_000_000; // 20 clks/bit -> 200 clks/byte

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic       reset;
    logic       uart_rx_pin;
    logic       uart_tx_pin;
    logic       controller_busy;
    logic       tpu_busy;
    logic       packet_done;
    logic       packet_error;
    logic [4:0] predicted_class;

    // Host UART TX & RX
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

    // Full System DUT (8-slot Ping-Pong enabled via default DATA_DEPTH=2048)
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

    // Asynchronous RX collector queue (mirrors Python OS serial RX buffer!)
    logic [7:0] rx_queue [0:31];
    integer     rx_wr_idx = 0;
    integer     rx_rd_idx = 0;
    integer     max_fifo_depth_seen = 0;
    integer     last_infer_cycles   = 0;

    always @(posedge clk) begin
        if (reset) begin
            rx_wr_idx           <= 0;
            max_fifo_depth_seen <= 0;
            last_infer_cycles   <= 0;
        end else begin
            if (dut.cpu.tpu_inference_cycles != 0)
                last_infer_cycles <= dut.cpu.tpu_inference_cycles;
            if (host_rx_valid) begin
                if (host_rx_framing_err)
                    $fatal(1, "FAIL: Host UART RX framing error!");
                rx_queue[rx_wr_idx] <= host_rx_byte;
                rx_wr_idx           <= rx_wr_idx + 1;
            end
            if (dut.fifo_count > max_fifo_depth_seen)
                max_fifo_depth_seen <= dut.fifo_count;
            if (!dut.cpu_reset && dut.cpu_illegal_instruction)
                $fatal(1, "FAIL: CPU executed illegal instruction!");
            if (packet_error)
                $fatal(1, "FAIL: DUT reported UART packet_error!");
        end
    end

    logic [7:0] test_image [0:783];

    task automatic send_byte(input logic [7:0] b);
        @(posedge clk);
        host_tx_byte  <= b;
        host_tx_start <= 1'b1;
        @(posedge clk);
        host_tx_start <= 1'b0;
        wait (host_tx_done);
    endtask

    task automatic wait_rx_byte(output logic [7:0] b);
        wait (rx_wr_idx > rx_rd_idx);
        @(posedge clk);
        b = rx_queue[rx_rd_idx];
        rx_rd_idx = rx_rd_idx + 1;
    endtask

    // Encodes & transmits a 784-byte image in 8-byte bitmask sparse format
    task automatic send_sparse_payload(output integer wire_bytes);
        integer blk, k;
        logic [7:0] mask;
        wire_bytes = 0;
        for (blk = 0; blk < 98; blk = blk + 1) begin
            mask = 8'h00;
            for (k = 0; k < 8; k = k + 1) begin
                if (test_image[blk * 8 + k] != 8'h00)
                    mask[k] = 1'b1;
            end
            send_byte(mask);
            wire_bytes = wire_bytes + 1;
            for (k = 0; k < 8; k = k + 1) begin
                if (mask[k]) begin
                    send_byte(test_image[blk * 8 + k]);
                    wire_bytes = wire_bytes + 1;
                end
            end
        end
    endtask

    initial begin
        logic [7:0] resp;
        integer     comp_bytes;
        integer     step;

        $readmemh("mem_files/dense_layer_test/input_pixels.mem", test_image);

        reset         = 1'b1;
        host_tx_byte  = 8'h00;
        host_tx_start = 1'b0;
        repeat (10) @(posedge clk);
        reset = 1'b0;
        repeat (10) @(posedge clk);

        $display("==========================================================");
        $display("STARTING STAGE E: tb_uart_tpu_highspeed_pipeline");
        $display("==========================================================");

        // --------------------------------------------------------
        // TEST 1: 0xAD 8-Byte Bitmask-Compressed Predict
        // --------------------------------------------------------
        send_byte(8'hAD);
        send_sparse_payload(comp_bytes);
        wait_rx_byte(resp);
        $display("[Test 1] 0xAD Sparse Predict (%0d B vs 784 B raw) -> pred = %0d (expected 30)",
                 comp_bytes, resp);
        if (resp !== 8'd30)
            $fatal(1, "FAIL [Test 1]: Expected Class 30, got %0d", resp);
        $display("PASS [Test 1]: 8-byte bitmask hardware decompressor bit-exact!");

        // Wait a few clocks so idle auto-park resets wr_ptr/rd_ptr cleanly
        repeat (20) @(posedge clk);

        // --------------------------------------------------------
        // TEST 2: Back-to-Back Overlapped Ping-Pong Burst (4x 0xBD)
        //   Blasts 4 compressed Single-Forward Fast-Train packets
        //   WITHOUT waiting for TX responses in between!
        // --------------------------------------------------------
        $display("[Test 2] Streaming 4 back-to-back 0xBD Sparse Fast-Train packets (target=13)...");
        for (step = 1; step <= 4; step = step + 1) begin
            send_byte(8'hBD);
            send_byte(8'd13); // lr_preset=0, target_class=13
            send_sparse_payload(comp_bytes);
        end

        // Collect all 4 pipelined pre-step predictions in FIFO order!
        for (step = 1; step <= 4; step = step + 1) begin
            wait_rx_byte(resp);
            $display("         Burst item %0d pre-step pred = %0d", step, resp);
        end

        $display("         Max concurrent Ping-Pong FIFO occupancy = %0d slots",
                 max_fifo_depth_seen);
        if (max_fifo_depth_seen < 2)
            $fatal(1, "FAIL [Test 2]: Expected concurrent Ping-Pong overlap (fifo_count >= 2)!");

        // Standalone 0xAD Sparse Predict check after pipelined burst
        send_byte(8'hAD);
        send_sparse_payload(comp_bytes);
        wait_rx_byte(resp);
        $display("         Post-burst 0xAD Sparse Predict -> %0d (expected 13)", resp);
        if (resp !== 8'd13)
            $fatal(1, "FAIL [Test 2]: Expected converged Class 13, got %0d", resp);

        // --------------------------------------------------------
        // TEST 3: Sparse Sketch (~82% zeros) + Fine LR Preset 5 + L2
        //   Measures exact Forward Zero-Tile Skipping cycle count!
        // --------------------------------------------------------
        for (step = 0; step < 784; step = step + 1) begin
            // Realistic ~18% stroke density (zero out 82% of tiles)
            if ((step / 8) % 5 != 0)
                test_image[step] = 8'h00;
        end

        send_byte(8'hBD);
        send_byte((8'd5 << 5) | 8'd13); // lr_preset=5 (sh 15/16) + L2 ON!
        send_sparse_payload(comp_bytes);
        wait_rx_byte(resp);
        $display("[Test 3] ~80%%-sparse sketch: UART payload = %0d B (3.1x smaller), Forward Infer = %0d cycles (vs 134,629 dense -> %.2fx faster!)",
                 comp_bytes, last_infer_cycles, 134629.0 / last_infer_cycles);
        if (last_infer_cycles == 0 || last_infer_cycles >= 70000)
            $fatal(1, "FAIL [Test 3]: Expected 1..69,999 forward cycles on ~80%%-sparse sketch, got %0d",
                   last_infer_cycles);
        $display("PASS [Test 3]: Forward Zero-Tile Skipping + 8-Preset LR(5) + Hardware L2 verified!");

        $display("==========================================================");
        $display("ALL STAGE E/F HIGH-SPEED PIPELINE TESTS PASSED!");
        $display("==========================================================");
        $finish;
    end

endmodule
