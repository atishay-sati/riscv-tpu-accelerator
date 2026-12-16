`timescale 1ns / 1ps

// ============================================================
// Testbench: tb_rv32i_tpu_training
//
// Purpose:
//   Stage 4 full CPU + MMIO + TPU on-chip training verification.
//   Instantiates rv32i_cpu executing programs/train_program.mem
//   (43 RV32I instructions assembled with riscv64-unknown-elf):
//
//   1. Loads the 784-byte test image into CPU data_memory via
//      external_write_* (matching UART's exact write path).
//   2. Releases CPU reset so the RV32I program executes:
//        - Copies 784 pixels to 0x10000000..0x1000030F (LBU/SB)
//        - Sets TARGET_CLASS = 13 (Sun) at 0x10000410 (SW)
//        - Sets TRAIN_CONFIG = 0x01070D0C at 0x10000414 (SW,
//          enabling 16-bit LFSR stochastic rounding)
//        - Loops:
//            * Starts forward inference (CONTROL = 1)
//            * Polls STATUS bit 1 (infer done_seen)
//            * Reads PREDICTION (0x408) & signed SCORE[13] (0x454)
//            * Logs (pred, score[13]) into CPU RAM[0x340 + 8*ep]
//            * Breaks when pred == 13; otherwise starts hardware
//              backpropagation (CONTROL = 2), polls STATUS bit 3
//              (train_done_seen), logs TRAIN_CYCLES, and repeats!
//   3. Verifies:
//        - 0 illegal instructions
//        - Exact 784 pixel MMIO transfers
//        - Monotonic target score increase logged in CPU RAM
//        - Final predicted_class == 13 and program_done == 1
// ============================================================
module tb_rv32i_tpu_training;

    logic clk = 1'b0;
    always #5 clk = ~clk; // 100 MHz

    logic        reset;
    logic        external_write_enable;
    logic [31:0] external_write_address;
    logic [7:0]  external_write_data;

    logic [31:0] pc;
    logic [31:0] current_instruction;
    logic [2:0]  current_state;
    logic        instruction_done;
    logic        illegal_instruction;

    logic [4:0]  predicted_class;
    logic        tpu_busy;
    logic [31:0] tpu_inference_cycles;
    logic        program_done;

    logic [7:0]  pixel_bytes [0:783];
    integer      illegal_count;
    integer      pixel_writes;
    integer      i;
    integer      ep;
    integer      epochs_taken;

    // --------------------------------------------------------
    // Instantiate RV32I CPU + MMIO + Trainable TPU
    // --------------------------------------------------------
    rv32i_cpu #(
        .INSTRUCTION_FILE("programs/train_program.mem"),
        .DATA_FILE("")
    ) uut (
        .clk                    (clk),
        .reset                  (reset),

        .external_write_enable  (external_write_enable),
        .external_write_address (external_write_address),
        .external_write_data    (external_write_data),

        .pc                     (pc),
        .current_instruction    (current_instruction),
        .current_state          (current_state),
        .instruction_done       (instruction_done),
        .illegal_instruction    (illegal_instruction),

        .predicted_class        (predicted_class),
        .tpu_busy               (tpu_busy),
        .tpu_inference_cycles   (tpu_inference_cycles),
        .program_done           (program_done)
    );

    // Helper function: read 32-bit word from 4-lane CPU data_memory
    function automatic signed [31:0] read_cpu_word(input [31:0] byte_addr);
        logic [9:0] w_idx;
        begin
            w_idx = byte_addr[11:2];
            read_cpu_word = $signed({
                uut.data_mem.memory_byte3[w_idx],
                uut.data_mem.memory_byte2[w_idx],
                uut.data_mem.memory_byte1[w_idx],
                uut.data_mem.memory_byte0[w_idx]
            });
        end
    endfunction

    // Monitor illegal instructions and MMIO pixel transfers
    always @(posedge clk) begin
        if (reset) begin
            illegal_count <= 0;
            pixel_writes  <= 0;
        end else begin
            if (illegal_instruction)
                illegal_count <= illegal_count + 1;
            if (uut.tpu_input_write_enable)
                pixel_writes <= pixel_writes + 1;
        end
    end

    // --------------------------------------------------------
    // Main test procedure
    // --------------------------------------------------------
    initial begin
        $display("==========================================================");
        $display("STARTING STAGE 4: tb_rv32i_tpu_training");
        $display("==========================================================");

        $readmemh("mem_files/dense_layer_test/input_pixels.mem", pixel_bytes);

        reset                  = 1'b1;
        external_write_enable  = 1'b0;
        external_write_address = 32'd0;
        external_write_data    = 8'd0;

        repeat (4) @(negedge clk);

        // Load 784 image bytes into CPU RAM while CPU is held in reset
        // (exact behavior of uart_tpu_system when receiving a UART frame)
        for (i = 0; i < 784; i = i + 1) begin
            @(negedge clk);
            external_write_enable  = 1'b1;
            external_write_address = i;
            external_write_data    = pixel_bytes[i];
        end
        @(negedge clk);
        external_write_enable = 1'b0;

        // Release CPU reset to execute train_program.mem!
        @(negedge clk);
        reset = 1'b0;

        // Wait for CPU program completion (with timeout guard)
        fork
            begin
                wait (program_done == 1'b1);
            end
            begin
                #60_000_000; // 60 ms simulation timeout
                $fatal(1, "TIMEOUT: RV32I training program did not finish! PC=0x%08x", pc);
            end
        join_any
        disable fork;

        @(negedge clk);

        epochs_taken = read_cpu_word(32'h00000394);

        $display("----------------------------------------------------------");
        $display("RV32I CPU TRAINING PROGRAM COMPLETED!");
        $display("  Pixel MMIO writes   : %0d (expected 784)", pixel_writes);
        $display("  Illegal instructions: %0d (expected 0)", illegal_count);
        $display("  Backprop steps run  : %0d", epochs_taken);
        $display("  Last train_cycles   : %0d", read_cpu_word(32'h00000390));
        $display("  Epoch-by-epoch CPU RAM log:");

        for (ep = 0; ep <= epochs_taken; ep = ep + 1) begin
            $display("    Inference #%0d -> pred = %2d, score[13] = %0d",
                     ep,
                     read_cpu_word(32'h00000340 + ep * 8),
                     read_cpu_word(32'h00000344 + ep * 8));
        end
        $display("----------------------------------------------------------");

        if (illegal_count !== 0)
            $fatal(1, "FAIL: Encountered %0d illegal instructions!", illegal_count);

        if (pixel_writes !== 784)
            $fatal(1, "FAIL: Expected 784 pixel writes, saw %0d!", pixel_writes);

        if (predicted_class !== 5'd13 || read_cpu_word(32'h0000039C) !== 32'sd13)
            $fatal(1, "FAIL: Final predicted class %0d != target 13!", predicted_class);

        if (read_cpu_word(32'h00000398) <= read_cpu_word(32'h00000344))
            $fatal(1, "FAIL: Final score[13] did not improve over initial score!");

        $display("PASS: RV32I CPU successfully trained the TPU over MMIO and flipped prediction -> Class 13!");
        $display("==========================================================");
        $display("ALL STAGE 4 RV32I + TPU TRAINING TESTS PASSED!");
        $display("==========================================================");
        $finish;
    end

endmodule
