%% 32-Class Confusion Matrix & Per-Class Accuracy (Single Master CSV)
clear; clc; close all;

CSV_FILE  = "val_predictions.csv";
RUN_INDEX = 0;   % 0 = latest run; 1, 2, ... = specific run number in CSV

opts = detectImportOptions(CSV_FILE, 'Delimiter', ',');
opts.EmptyLineRule = 'skip';
opts = setvartype(opts, {'run_id', 'y_true_label', 'y_pred_label'}, 'string');
T_all = readtable(CSV_FILE, opts);

% Drop any empty/all-comma separator rows
valid_mask = ~ismissing(T_all.run_id) & strlength(strtrim(T_all.run_id)) > 0;
T_all = T_all(valid_mask, :);

run_ids  = unique(T_all.run_id, 'stable');
num_runs = numel(run_ids);
sel_idx  = (RUN_INDEX <= 0 || RUN_INDEX > num_runs) * num_runs + ...
    (RUN_INDEX > 0 && RUN_INDEX <= num_runs) * RUN_INDEX;

sel_run_id = run_ids(sel_idx);
T = T_all(T_all.run_id == sel_run_id, :);
fprintf('Plotting confusion matrix for Run %d/%d: %s (%d samples)\n', ...
    sel_idx, num_runs, sel_run_id, height(T));

yTrue = categorical(T.y_true_label);
yPred = categorical(T.y_pred_label);

% 1. Full 32x32 Confusion Matrix
fig1 = figure('Color', 'w', 'Position', [80, 80, 1000, 850]);
cm = confusionchart(yTrue, yPred);
cm.Title = sprintf('Basys 3 INT8 TPU — 32-Class Confusion Matrix | Run %d (Acc: %.2f%%)', ...
    sel_idx, 100 * mean(yTrue == yPred));
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';
exportgraphics(fig1, 'fpga_tpu_confusion_matrix.png', 'Resolution', 300);

% 2. Sorted Per-Class Accuracy Bar Chart
classes = categories(yTrue);
class_acc = zeros(numel(classes), 1);
for k = 1:numel(classes)
    idx = (yTrue == classes{k});
    class_acc(k) = 100 * mean(yPred(idx) == yTrue(idx));
end

[sorted_acc, order] = sort(class_acc, 'ascend');
sorted_cls = categorical(classes(order), classes(order));

fig2 = figure('Color', 'w', 'Position', [120, 120, 700, 750]);
barh(sorted_cls, sorted_acc, 'FaceColor', [0.00, 0.45, 0.74]);
grid on; xlim([0, 105]);
xlabel('Held-Out Validation Accuracy (%)', 'FontWeight', 'bold');
title(sprintf('Per-Class Accuracy on Basys 3 INT8 TPU (Run %d)', sel_idx), 'FontWeight', 'bold');
exportgraphics(fig2, 'fpga_tpu_per_class_acc.png', 'Resolution', 300);