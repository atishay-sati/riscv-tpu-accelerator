%% Basys 3 RV32I + INT8 TPU — Multi-Run CSV Training & Telemetry Analysis
% Reads a single master CSV (training_logs.csv) where each run is separated
% by a blank row and tagged with a unique run_id.

clear; clc; close all;

%% 1. Load Data (Master CSV with blank-row run separators, or built-in fallback)
USE_CSV   = true;
CSV_FILE  = "training_logs.csv";
RUN_INDEX = 0;   % 0 = latest run; 1, 2, ... = specific run number in CSV

has_multi_runs = false;

if USE_CSV && isfile(CSV_FILE)
    opts = detectImportOptions(CSV_FILE, 'Delimiter', ',');
    opts.EmptyLineRule = 'skip';
    opts = setvartype(opts, 'run_id', 'string');
    T_all = readtable(CSV_FILE, opts);

    % Also drop any blank/all-comma rows in case Excel re-saved the CSV
    valid_mask = ~ismissing(T_all.run_id) & strlength(strtrim(T_all.run_id)) > 0;
    T_all = T_all(valid_mask, :);

    run_ids  = unique(T_all.run_id, 'stable');
    num_runs = numel(run_ids);
    fprintf('Loaded %d run(s) from %s:\n', num_runs, CSV_FILE);
    for r = 1:num_runs
        fprintf('  [%d] %s\n', r, run_ids(r));
    end

    if RUN_INDEX <= 0 || RUN_INDEX > num_runs
        sel_idx = num_runs; % Default to newest run
    else
        sel_idx = RUN_INDEX;
    end

    sel_run_id = run_ids(sel_idx);
    T = T_all(T_all.run_id == sel_run_id, :);

    epochs    = T.epoch';
    val_fixed = T.val_acc';
    onl_fixed = T.online_acc';
    rt_fixed  = T.epoch_sec';
    lr_fixed  = T.lr_preset';
    run_label = sprintf('Fixed RTL — Run %d (%s)', sel_idx, strrep(sel_run_id, '_', '\_'));
    has_multi_runs = (num_runs > 1);
else
    % Built-in fallback: Actual 40-epoch Basys 3 Hardware Benchmark (32 cls, 500/cls)
    epochs = 1:40;
    val_fixed = [51.88, 62.12, 64.25, 70.62, 70.38, 70.38, 72.25, 71.88, ...
                 72.88, 74.00, 73.75, 73.62, 73.75, 75.12, 74.38, 73.75, ...
                 73.38, 74.62, 75.12, 76.25, 76.62, 76.25, 77.12, 76.88, ...
                 75.75, 76.50, 75.38, 75.88, 77.00, 75.75, 76.12, 76.88, ...
                 76.25, 76.88, 76.62, 76.38, 76.25, 76.00, 76.38, 76.62];

    onl_fixed = [41.8, 58.1, 60.4, 66.7, 68.1, 70.0, 70.4, 71.2, ...
                 71.4, 71.9, 71.1, 71.6, 71.4, 73.3, 73.1, 73.3, ...
                 73.1, 73.8, 77.0, 77.4, 77.2, 77.2, 77.5, 77.4, ...
                 77.5, 77.1, 77.5, 77.2, 77.9, 77.7, 78.1, 78.2, ...
                 78.5, 78.3, 78.6, 78.3, 78.0, 78.6, 78.6, 78.5];

    rt_fixed  = [51.5, 48.7, 48.4, 47.3, 48.8, 49.2, 49.7, 50.3, ...
                 50.4, 51.1, 51.5, 51.6, 51.7, 51.8, 51.8, 51.8, ...
                 51.9, 52.0, 50.5, 50.7, 50.6, 50.8, 50.9, 50.8, ...
                 50.9, 51.1, 50.9, 50.8, 50.7, 50.6, 50.7, 50.5, ...
                 50.6, 50.8, 50.9, 50.6, 50.8, 50.8, 51.1, 51.2];

    lr_fixed  = [1, 2, 2, 0, 0, 3*ones(1,8), 4*ones(1,5), 5*ones(1,9), 6*ones(1,4), 7*ones(1,9)];
    run_label = 'Fixed RTL — Held-Out Val Acc';
end

% Pre-Fix RTL Baseline (Uncoupled L2 + Asymmetric Bias Rounding -> Ep 29 Crash)
epochs_old = 1:40;
val_old = [49.38, 60.50, 64.25, 70.88, 70.25, 71.62, 73.25, 73.00, ...
           71.62, 74.25, 73.38, 74.38, 75.38, 75.50, 74.62, 75.25, ...
           76.50, 75.12, 74.88, 74.75, 75.50, 74.00, 75.50, 74.25, ...
           77.25, 76.12, 76.12, 75.75, 70.62, 66.88, 67.25, 67.50, ...
           68.25, 67.62, 66.38, 65.00, 67.88, 67.62, 67.62, 67.50];

rt_old  = [51.3, 48.5, 49.2, 48.8, 50.1, 50.4, 50.8, 51.6, ...
           52.1, 52.6, 52.6, 53.1, 52.9, 52.9, 53.0, 53.7, ...
           53.8, 54.3, 54.2, 54.8, 55.2, 55.3, 55.6, 55.5, ...
           56.0, 55.0, 55.3, 55.6, 54.8, 53.0, 50.9, 49.6, ...
           49.0, 48.9, 48.9, 48.0, 47.7, 47.0, 47.0, 47.4];

%% 2. Figure 1: Convergence & Stability (Selected Run vs. Old RTL)
fig1 = figure('Color', 'w', 'Position', [100, 100, 960, 480]);
hold on; grid on; box on;

p1 = plot(epochs, val_fixed, '-o', 'LineWidth', 2.2, 'MarkerSize', 4.5, ...
          'Color', [0.00, 0.45, 0.74], 'DisplayName', run_label);
p2 = plot(epochs, onl_fixed, '--', 'LineWidth', 1.8, ...
          'Color', [0.18, 0.63, 0.35], 'DisplayName', 'Online Train Acc');
p3 = plot(epochs_old, val_old, '-s', 'LineWidth', 1.8, 'MarkerSize', 4, ...
          'Color', [0.85, 0.33, 0.10], 'DisplayName', 'Old RTL — Val Acc (Ep 29 Crash)');

yline(85.0, ':', 'Offline FP32/QAT Baseline (85.0%)', ...
      'Color', [0.35, 0.35, 0.35], 'LineWidth', 1.5, ...
      'LabelHorizontalAlignment', 'left', 'FontWeight', 'bold');

% Automatically mark LR=5, LR=6, LR=7 transitions from the logged lr_preset column
for lr_stage = [5, 6, 7]
    first_ep = find(lr_fixed == lr_stage, 1, 'first');
    if ~isempty(first_ep)
        xline(epochs(first_ep), '--', sprintf('LR=%d', lr_stage), ...
              'Color', [0.5 0.5 0.5], 'LabelVerticalAlignment', 'bottom');
    end
end

[peak_val, peak_idx] = max(val_fixed);
p4 = plot(epochs(peak_idx), peak_val, 'p', 'MarkerSize', 12, ...
          'MarkerFaceColor', [0.93, 0.69, 0.13], 'MarkerEdgeColor', 'k', ...
          'DisplayName', sprintf('Peak Val Acc: %.2f%% (Ep %d)', peak_val, epochs(peak_idx)));

xlabel('Training Epoch', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('Classification Accuracy (%)', 'FontSize', 11, 'FontWeight', 'bold');
title('Basys 3 INT8 TPU On-Chip Training From Scratch', 'FontSize', 13, 'FontWeight', 'bold');
xlim([1, max(max(epochs), 40)]); ylim([40, 90]);
legend([p1, p2, p3, p4], 'Location', 'southeast', 'FontSize', 9.5);

exportgraphics(fig1, 'fpga_tpu_convergence.png', 'Resolution', 300);

%% 3. Figure 2: Epoch Runtime as a Hardware ReLU Health Diagnostic
fig2 = figure('Color', 'w', 'Position', [140, 140, 960, 400]);
hold on; grid on; box on;

plot(epochs, rt_fixed, '-o', 'LineWidth', 2.2, 'MarkerSize', 4.5, ...
     'Color', [0.00, 0.45, 0.74], 'DisplayName', 'Selected Run (Stable ReLU Activity)');
plot(epochs_old, rt_old, '-s', 'LineWidth', 2.0, 'MarkerSize', 4, ...
     'Color', [0.85, 0.33, 0.10], 'DisplayName', 'Old RTL (ReLU Death Speedup at Ep 29)');

xline(29, '--r', 'Epoch 29 Bias Drift Collapse', 'LineWidth', 1.3, ...
      'LabelVerticalAlignment', 'bottom');

xlabel('Training Epoch', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('Epoch Wall-Clock Runtime (s)', 'FontSize', 11, 'FontWeight', 'bold');
title('Hardware Zero-Tile Skipping Runtime: Detecting ReLU Neuron Death on FPGA', ...
      'FontSize', 13, 'FontWeight', 'bold');
xlim([1, max(max(epochs), 40)]);
legend('Location', 'southwest', 'FontSize', 10);

exportgraphics(fig2, 'fpga_tpu_relu_health.png', 'Resolution', 300);

%% 4. Figure 3: Compare All Runs Logged in training_logs.csv (when >= 2 runs exist)
if has_multi_runs
    fig_cmp = figure('Color', 'w', 'Position', [160, 160, 960, 460]);
    hold on; grid on; box on;
    colors = lines(num_runs);

    for r = 1:num_runs
        Tr = T_all(T_all.run_id == run_ids(r), :);
        lbl = sprintf('Run %d: %s (Peak %.2f%%)', r, strrep(run_ids(r), '_', '\_'), max(Tr.val_acc));
        plot(Tr.epoch, Tr.val_acc, '-o', 'LineWidth', 1.8, 'MarkerSize', 3.5, ...
             'Color', colors(r, :), 'DisplayName', lbl);
    end

    xlabel('Training Epoch', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel('Held-Out Validation Accuracy (%)', 'FontSize', 11, 'FontWeight', 'bold');
    title('All Logged Basys 3 TPU Runs (training\_logs.csv)', 'FontSize', 13, 'FontWeight', 'bold');
    legend('Location', 'southeast', 'FontSize', 9);
    exportgraphics(fig_cmp, 'fpga_tpu_all_runs.png', 'Resolution', 300);
end

%% 5. Figure 4: System Timing & Compression Summary
fig3 = figure('Color', 'w', 'Position', [180, 180, 820, 380]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
stages = categorical({'UART Wire\n(2 MBaud Sparse)', 'FPGA Forward\n(Inference)', 'FPGA Full Train\n(Fwd + Backprop)'});
stages = reordercats(stages, {'UART Wire\n(2 MBaud Sparse)', 'FPGA Forward\n(Inference)', 'FPGA Full Train\n(Fwd + Backprop)'});
times_ms = [1.51, 1.35, 3.00];
b1 = bar(stages, times_ms, 'FaceColor', [0.15, 0.50, 0.75]);
ylabel('Latency per Sketch (ms)', 'FontWeight', 'bold');
title('Per-Sketch Pipeline Timing', 'FontWeight', 'bold');
grid on; ylim([0, 3.6]);
text(b1.XEndPoints, b1.YEndPoints + 0.12, string(times_ms) + " ms", ...
     'HorizontalAlignment', 'center', 'FontWeight', 'bold');

nexttile;
payloads = categorical({'Raw 28x28\nSketch', '8-Byte Bitmask\nSparse Avg'});
payloads = reordercats(payloads, {'Raw 28x28\nSketch', '8-Byte Bitmask\nSparse Avg'});
bytes_sz = [784, 301];
b2 = bar(payloads, bytes_sz, 'FaceColor', [0.18, 0.63, 0.35]);
ylabel('UART Payload Size (Bytes)', 'FontWeight', 'bold');
title('Sparse Transport Compression (2.61x)', 'FontWeight', 'bold');
grid on; ylim([0, 900]);
text(b2.XEndPoints, b2.YEndPoints + 25, string(bytes_sz) + " B", ...
     'HorizontalAlignment', 'center', 'FontWeight', 'bold');

exportgraphics(fig3, 'fpga_tpu_latency_summary.png', 'Resolution', 300);
fprintf('Saved 300-DPI figures to current folder.\n');