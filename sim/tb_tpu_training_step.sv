`timescale 1ns / 1ps

// ============================================================
// Testbench: tb_tpu_training_step
//
// Purpose:
//   Standalone Stage 2 & 3 end-to-end verification of hardware
//   backpropagation and in-place fine-tuning on the REAL 32-class
//   Quick, Draw! neural network inside tpu_top:
//
//   Test 1: Baseline Forward Inference
//           Runs inference on the preloaded test image, records
//           initial predicted_class and all 32 class logits.
//
//   Test 2: Single Hardware Backprop Step (Softmax+CE, Deterministic)
//           Verifies:
//             - delta_o[target] < 0 and delta_o[wrong_winner] > 0
//             - 100% of ReLU-inactive hidden neurons get delta_h == 0
//             - Active hidden neurons receive non-zero W_o^T * delta_o
//             - Both output weights/biases AND hidden weights/biases
//               update in-place without corrupting inference state
//
//   Test 3: Multi-Step On-Chip Fine-Tuning & Stochastic Rounding
//           Runs iterative forward + backward steps (exercising
//           16-bit LFSR stochastic rounding) toward Class 13 (Sun)
//           and verifies that target logit rises, rival logit drops,
//           and predicted_class converges to Class 13!
//
//   Test 4: CPU-Driven delta_o Override Mode (use_cpu_delta = 1)
//           Preloads custom C-style loss gradients via cpu_delta_write_*
//           toward Class 23 (Lightning) and verifies score[23] rises.
// ============================================================
module tb_tpu_training_step;

    // --------------------------------------------------------
    // Clock and reset
    // --------------------------------------------------------
    logic clk = 1'b0;
    always #5 clk = ~clk; // 100 MHz

    logic reset;
    logic start;

    // External image / manual runtime write ports (idle here)
    logic        input_write_enable          = 1'b0;
    logic [9:0]  input_write_address         = 10'd0;
    logic [7:0]  input_write_data            = 8'd0;

    logic               hidden_weight_write_enable  = 1'b0;
    logic [2:0]         hidden_weight_write_bank    = 3'd0;
    logic [13:0]        hidden_weight_write_address = 14'd0;
    logic signed [7:0]  hidden_weight_write_data    = 8'sd0;

    logic               output_weight_write_enable  = 1'b0;
    logic [2:0]         output_weight_write_bank    = 3'd0;
    logic [8:0]         output_weight_write_address = 9'd0;
    logic signed [7:0]  output_weight_write_data    = 8'sd0;

    logic               hidden_bias_write_enable    = 1'b0;
    logic [6:0]         hidden_bias_write_address   = 7'd0;
    logic signed [31:0] hidden_bias_write_data      = 32'sd0;

    logic               output_bias_write_enable    = 1'b0;
    logic [4:0]         output_bias_write_address   = 5'd0;
    logic signed [31:0] output_bias_write_data      = 32'sd0;

    // Training control ports
    logic               train_start;
    logic [4:0]         train_target_class;
    logic               train_use_cpu_delta;
    logic               train_round_mode;
    logic [4:0]         train_out_lr_shift;
    logic [4:0]         train_hid_lr_shift;
    logic [4:0]         train_err_shift;

    logic               cpu_delta_write_enable;
    logic [4:0]         cpu_delta_write_address;
    logic signed [7:0]  cpu_delta_write_data;

    logic [4:0]         cpu_score_read_address;
    logic signed [7:0]  cpu_score_read_data;

    logic               train_busy;
    logic               train_done;
    logic [31:0]        train_cycles;

    logic [4:0]         predicted_class;
    logic               busy;
    logic               done;
    logic [31:0]        inference_cycles;

    // --------------------------------------------------------
    // Instantiate tpu_top with real Quick, Draw! memories
    // --------------------------------------------------------
    tpu_top #(
        .LOAD_INPUT_FROM_FILE(1'b1)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),

        .input_write_enable(input_write_enable),
        .input_write_address(input_write_address),
        .input_write_data(input_write_data),

        .hidden_weight_write_enable(hidden_weight_write_enable),
        .hidden_weight_write_bank(hidden_weight_write_bank),
        .hidden_weight_write_address(hidden_weight_write_address),
        .hidden_weight_write_data(hidden_weight_write_data),

        .output_weight_write_enable(output_weight_write_enable),
        .output_weight_write_bank(output_weight_write_bank),
        .output_weight_write_address(output_weight_write_address),
        .output_weight_write_data(output_weight_write_data),

        .hidden_bias_write_enable(hidden_bias_write_enable),
        .hidden_bias_write_address(hidden_bias_write_address),
        .hidden_bias_write_data(hidden_bias_write_data),

        .output_bias_write_enable(output_bias_write_enable),
        .output_bias_write_address(output_bias_write_address),
        .output_bias_write_data(output_bias_write_data),

        .train_start(train_start),
        .train_target_class(train_target_class),
        .train_use_cpu_delta(train_use_cpu_delta),
        .train_round_mode(train_round_mode),
        .train_out_lr_shift(train_out_lr_shift),
        .train_hid_lr_shift(train_hid_lr_shift),
        .train_err_shift(train_err_shift),

        .cpu_delta_write_enable(cpu_delta_write_enable),
        .cpu_delta_write_address(cpu_delta_write_address),
        .cpu_delta_write_data(cpu_delta_write_data),

        .cpu_score_read_address(cpu_score_read_address),
        .cpu_score_read_data(cpu_score_read_data),

        .train_busy(train_busy),
        .train_done(train_done),
        .train_cycles(train_cycles),

        .predicted_class(predicted_class),
        .busy(busy),
        .done(done),
        .inference_cycles(inference_cycles)
    );

    // --------------------------------------------------------
    // Helper tasks
    // --------------------------------------------------------
    task automatic run_inference();
        begin
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            wait (done == 1'b1);
            @(negedge clk);
        end
    endtask

    task automatic run_training_step();
        begin
            @(negedge clk);
            train_start = 1'b1;
            @(negedge clk);
            train_start = 1'b0;

            wait (train_done == 1'b1);
            @(negedge clk);
        end
    endtask

    function automatic signed [7:0] read_score(input [4:0] cls);
        begin
            read_score = dut.output_scores[cls];
        end
    endfunction

    // --------------------------------------------------------
    // Scoreboard variables
    // --------------------------------------------------------
    logic [4:0]        initial_pred;
    logic [4:0]        target_cls;
    logic signed [7:0] initial_target_score;
    logic signed [7:0] initial_rival_score;
    logic signed [7:0] post_step1_target_score;
    logic signed [7:0] pre_cpu_score_23;

    logic signed [7:0] snap_out_w5 [0:511]; // Bank 5 holds Class 13 (13 % 8 = 5)
    logic signed [7:0] snap_out_w6 [0:511]; // Bank 6 holds Class 30 (30 % 8 = 6)
    logic signed [7:0] snap_hid_w0 [0:12543];
    logic signed [31:0] snap_out_b [0:31];
    logic signed [31:0] snap_hid_b [0:127];

    integer out_w_changed;
    integer hid_w_changed;
    integer out_b_changed;
    integer hid_b_changed;
    integer active_hid_err_count;
    integer step_idx;
    integer k;

    // --------------------------------------------------------
    // Main verification sequence
    // --------------------------------------------------------
    initial begin
        $display("==========================================================");
        $display("STARTING STAGE 2 & 3: tb_tpu_training_step");
        $display("==========================================================");

        reset                   = 1'b1;
        start                   = 1'b0;
        train_start             = 1'b0;
        train_target_class      = 5'd13; // Sun
        train_use_cpu_delta     = 1'b0;
        train_round_mode        = 1'b0;
        train_out_lr_shift      = 5'd12;
        train_hid_lr_shift      = 5'd13;
        train_err_shift         = 5'd7;
        cpu_delta_write_enable  = 1'b0;
        cpu_delta_write_address = 5'd0;
        cpu_delta_write_data    = 8'sd0;
        cpu_score_read_address  = 5'd0;

        repeat (4) @(negedge clk);
        reset = 1'b0;
        @(negedge clk);

        // Snapshot initial weights & biases before training
        for (k = 0; k < 512; k = k + 1) begin
            snap_out_w5[k] = dut.output_weight_bank5[k];
            snap_out_w6[k] = dut.output_weight_bank6[k];
        end
        for (k = 0; k < 12544; k = k + 1)
            snap_hid_w0[k] = dut.hidden_weight_bank0[k];
        for (k = 0; k < 32; k = k + 1)
            snap_out_b[k] = dut.output_bias_memory[k];
        for (k = 0; k < 128; k = k + 1)
            snap_hid_b[k] = dut.hidden_bias_memory[k];

        // ====================================================
        // TEST 1: Baseline Forward Pass
        // ====================================================
        run_inference();

        initial_pred = predicted_class;
        target_cls   = (initial_pred == 5'd13) ? 5'd23 : 5'd13;

        cpu_score_read_address = target_cls;
        #1;
        if (cpu_score_read_data !== read_score(target_cls)) begin
            $fatal(1, "FAIL: cpu_score_read_data port mismatch!");
        end

        initial_target_score = read_score(target_cls);
        initial_rival_score  = read_score(initial_pred);

        $display("[Test 1] Initial inference complete in %0d cycles:", inference_cycles);
        $display("         Initial predicted class = %0d (score = %0d)",
                 initial_pred, initial_rival_score);
        $display("         Target class            = %0d (score = %0d)",
                 target_cls, initial_target_score);

        // ====================================================
        // TEST 2: Single Hardware Backprop Step (Deterministic)
        // ====================================================
        train_target_class  = target_cls;
        train_use_cpu_delta = 1'b0;  // Hardware Softmax + Cross-Entropy
        train_round_mode    = 1'b0;  // Deterministic nearest rounding
        train_out_lr_shift  = 5'd12;
        train_hid_lr_shift  = 5'd13;
        train_err_shift     = 5'd7;

        run_training_step();

        $display("[Test 2] Backprop step 1 finished in %0d cycles (zero-skip active).",
                 train_cycles);
        $display("         delta_o[target=%0d] = %0d, delta_o[rival=%0d] = %0d",
                 target_cls,
                 dut.training_controller.output_error_buffer[target_cls],
                 initial_pred,
                 dut.training_controller.output_error_buffer[initial_pred]);

        // Check Softmax+CE error signs
        if (dut.training_controller.output_error_buffer[target_cls] >= 8'sd0) begin
            $fatal(1, "FAIL: delta_o[target] should be negative, got %0d",
                   dut.training_controller.output_error_buffer[target_cls]);
        end
        if (dut.training_controller.output_error_buffer[initial_pred] <= 8'sd0) begin
            $fatal(1, "FAIL: delta_o[rival] should be positive, got %0d",
                   dut.training_controller.output_error_buffer[initial_pred]);
        end

        // Check ReLU derivative gating across all 128 hidden neurons
        active_hid_err_count = 0;
        for (k = 0; k < 128; k = k + 1) begin
            if (dut.hidden_activation_buffer[k] == 8'd0) begin
                if (dut.training_controller.hidden_error_buffer[k] !== 8'sd0) begin
                    $fatal(1, "FAIL: ReLU-inactive neuron %0d got non-zero delta_h=%0d",
                           k, dut.training_controller.hidden_error_buffer[k]);
                end
            end else if (dut.training_controller.hidden_error_buffer[k] != 8'sd0) begin
                active_hid_err_count = active_hid_err_count + 1;
            end
        end

        if (active_hid_err_count == 0) begin
            $fatal(1, "FAIL: Zero active hidden errors propagated!");
        end
        $display("PASS [Test 2a]: ReLU mask exact; %0d active hidden neurons received gradients.",
                 active_hid_err_count);

        // Verify in-place updates occurred in weights and biases
        out_w_changed = 0;
        hid_w_changed = 0;
        out_b_changed = 0;
        hid_b_changed = 0;

        for (k = 0; k < 512; k = k + 1) begin
            if (dut.output_weight_bank5[k] !== snap_out_w5[k])
                out_w_changed = out_w_changed + 1;
            if (dut.output_weight_bank6[k] !== snap_out_w6[k])
                out_w_changed = out_w_changed + 1;
        end

        for (k = 0; k < 12544; k = k + 1)
            if (dut.hidden_weight_bank0[k] !== snap_hid_w0[k])
                hid_w_changed = hid_w_changed + 1;

        for (k = 0; k < 32; k = k + 1)
            if (dut.output_bias_memory[k] !== snap_out_b[k])
                out_b_changed = out_b_changed + 1;

        for (k = 0; k < 128; k = k + 1)
            if (dut.hidden_bias_memory[k] !== snap_hid_b[k])
                hid_b_changed = hid_b_changed + 1;

        $display("         Updated counts -> out_w(banks 5&6): %0d, hid_w(bank0): %0d, out_b: %0d, hid_b: %0d",
                 out_w_changed, hid_w_changed, out_b_changed, hid_b_changed);

        if (out_w_changed == 0 || hid_w_changed == 0 || out_b_changed == 0 || hid_b_changed == 0) begin
            $fatal(1, "FAIL: Expected non-zero updates across weights and biases!");
        end

        // Re-run forward inference after 1 training step
        run_inference();
        post_step1_target_score = read_score(target_cls);
        $display("         After Step 1 -> target score: %0d -> %0d, rival score: %0d -> %0d, pred = %0d",
                 initial_target_score, post_step1_target_score,
                 initial_rival_score, read_score(initial_pred),
                 predicted_class);

        if (post_step1_target_score <= initial_target_score) begin
            $fatal(1, "FAIL: Target class score did not improve after Step 1!");
        end
        $display("PASS [Test 2b]: Single training step improved target class score!");

        // ====================================================
        // TEST 3: Multi-Step Fine-Tuning with LFSR Stochastic Rounding
        // ====================================================
        train_round_mode   = 1'b1;  // Enable 16-bit LFSR Stochastic Rounding!
        train_out_lr_shift = 5'd13; // Gentler learning rate exercising fractional steps
        train_hid_lr_shift = 5'd14;

        for (step_idx = 2; step_idx <= 8; step_idx = step_idx + 1) begin
            if (predicted_class != target_cls) begin
                run_training_step();
                run_inference();
                $display("         After Step %0d (LFSR Stochastic) -> score[%0d]=%0d, score[%0d]=%0d, pred=%0d",
                         step_idx,
                         target_cls, read_score(target_cls),
                         initial_pred, read_score(initial_pred),
                         predicted_class);
            end
        end

        if (predicted_class !== target_cls) begin
            $fatal(1, "FAIL: Network did not converge to target class %0d (got %0d)",
                   target_cls, predicted_class);
        end
        $display("PASS [Test 3]: On-chip fine-tuning converged! Predicted class flipped %0d -> %0d!",
                 initial_pred, predicted_class);

        // ====================================================
        // TEST 4: CPU-Driven delta_o Override Mode
        // ====================================================
        pre_cpu_score_23 = read_score(5'd23);

        // Preload custom CPU loss vector: push class 23 up (delta = -120)
        for (k = 0; k < 32; k = k + 1) begin
            @(negedge clk);
            cpu_delta_write_enable  = 1'b1;
            cpu_delta_write_address = k[4:0];
            cpu_delta_write_data    = (k == 23) ? -8'sd120 : 8'sd4;
        end
        @(negedge clk);
        cpu_delta_write_enable = 1'b0;

        train_use_cpu_delta = 1'b1;
        train_round_mode    = 1'b1;
        train_out_lr_shift  = 5'd12;
        train_hid_lr_shift  = 5'd13;

        run_training_step();
        run_inference();

        $display("[Test 4] CPU delta_o override -> class 23 score: %0d -> %0d",
                 pre_cpu_score_23, read_score(5'd23));

        if (read_score(5'd23) <= pre_cpu_score_23) begin
            $fatal(1, "FAIL: CPU delta_o override did not raise class 23 score!");
        end
        $display("PASS [Test 4]: CPU-driven delta_o override verified!");

        $display("==========================================================");
        $display("ALL STAGE 2 & 3 TPU TRAINING TESTS PASSED!");
        $display("==========================================================");
        $finish;
    end

endmodule
