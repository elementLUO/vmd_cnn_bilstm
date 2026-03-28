%% 三算法对比评估脚本
% 功能：对比 GWO-VMD、SSA-VMD、OCSSA-VMD 三种优化算法的诊断性能
% 输出：准确率/精确率/召回率/F1表格、混淆矩阵、收敛曲线、最佳参数表
% 数据：各算法自己的 smart 目录下的 fine_model.mat + vmddata.mat

clc; clear; close all;

%% 路径设置
script_dir   = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);
addpath(genpath(fullfile(project_root, '03_Core_Functions')));

algo_names  = {'GWO', 'SSA', 'OCSSA'};
algo_colors = [0.85, 0.33, 0.10;   % 深橙 - GWO
               0.47, 0.67, 0.19;   % 深绿 - SSA
               0.00, 0.45, 0.74];  % 深蓝 - OCSSA

num_classes        = 10;
samples_per_class  = 120;
train_ratio        = 0.75;
n_train = round(samples_per_class * train_ratio);
n_test  = samples_per_class - n_train;

class_labels = {'正常','内圈0.007','滚动体0.007','外圈0.007', ...
                '内圈0.014','滚动体0.014','外圈0.014', ...
                '内圈0.021','滚动体0.021','外圈0.021'};

%% 初始化结果容器
n_algo      = numel(algo_names);
acc_all     = zeros(1, n_algo);
prec_all    = zeros(1, n_algo);
rec_all     = zeros(1, n_algo);
f1_all      = zeros(1, n_algo);
conf_all    = cell(1, n_algo);
best_fitness = zeros(1, n_algo);
best_params  = zeros(n_algo, 3);   % [alpha, K, idx] 第1类故障
conv_curves  = cell(1, n_algo);

%% 逐算法加载结果并评估
for a = 1:n_algo
    algo = algo_names{a};
    res_dir = fullfile(project_root, '05_Results', [algo, '_Result'], 'smart');

    fprintf('\n========== %s ==========\n', algo);

    % --- 加载特征数据 ---
    feat_file = fullfile(res_dir, 'vmddata.mat');
    if ~exist(feat_file, 'file')
        error('[%s] 未找到特征文件: %s', algo, feat_file);
    end
    feat_struct = load(feat_file);
    vmddata = feat_struct.vmddata;

    % 划分训练/测试集
    X_test = []; Y_test = [];
    for c = 1:num_classes
        rs = (c-1)*samples_per_class + 1;
        re = c * samples_per_class;
        class_feats = vmddata(rs:re, :);
        X_test = [X_test; class_feats(n_train+1:end, :)];
        Y_test = [Y_test; c * ones(n_test, 1)];
    end

    % --- 加载模型并预测 ---
    model_file = fullfile(res_dir, 'fine_model.mat');
    if ~exist(model_file, 'file')
        error('[%s] 未找到模型文件: %s', algo, model_file);
    end
    m = load(model_file);

    % 归一化（使用模型保存的 inputps）
    if isfield(m, 'inputps')
        X_test_n = mapminmax('apply', X_test', m.inputps)';
    else
        [~, ps_tmp] = mapminmax(X_test', -1, 1);
        X_test_n = mapminmax('apply', X_test', ps_tmp)';
        warning('[%s] 未找到 inputps，使用测试集自身归一化（结果仅供参考）', algo);
    end

    % 预测（fine_model.mat 保存字段为 trained_model）
    net = m.trained_model;
    X_cell = num2cell(X_test_n', 1);
    Y_pred_cat = classify(net, X_cell);
    Y_pred = str2double(string(Y_pred_cat));

    % --- 计算指标 ---
    [acc, prec, rec, f1, cm] = calc_metrics(Y_test, Y_pred, num_classes);
    acc_all(a)  = acc;
    prec_all(a) = prec;
    rec_all(a)  = rec;
    f1_all(a)   = f1;
    conf_all{a} = cm;

    fprintf('  准确率: %.2f%%  精确率: %.2f%%  召回率: %.2f%%  F1: %.2f%%\n', ...
        acc, prec, rec, f1);

    % --- 加载优化结果 ---
    zj_file = fullfile(res_dir, 'zuijiazhi.mat');
    qx_file = fullfile(res_dir, 'quxian.mat');

    if exist(zj_file, 'file')
        zj = load(zj_file);
        best_params(a, :) = zj.zuijiazhi(1, :);
    end

    if exist(qx_file, 'file')
        qx = load(qx_file);
        conv_curves{a} = qx.quxian(1, :);  % 取第1类故障的收敛曲线
    end

    % 加载最佳适应度
    zq_file = fullfile(res_dir, 'zhunquelv.mat');
    if exist(zq_file, 'file')
        zq = load(zq_file);
        if isfield(zq, 'best_fitness_value')
            best_fitness(a) = zq.best_fitness_value;
        end
    end
end

%% ===== 图1：三线表 - 诊断性能对比 =====
fig_table = figure('Name', '算法性能对比三线表', 'Color', 'w', 'Position', [50, 50, 680, 220]);
ax_t = axes(fig_table, 'Visible', 'off');
ax_t.Position = [0, 0, 1, 1];

col_headers = {'算法', '准确率 (%)', '精确率 (%)', '召回率 (%)', 'F1-Score (%)'};
n_cols = numel(col_headers);
n_rows = n_algo;

% 布局参数
left   = 0.05;  right_end = 0.97;
top    = 0.88;  row_h = 0.16;
col_w  = (right_end - left) / n_cols;

% 顶线
annotation(fig_table, 'line', [left, right_end], [top+0.04, top+0.04], 'LineWidth', 1.5);
% 表头下线
annotation(fig_table, 'line', [left, right_end], [top - row_h + 0.02, top - row_h + 0.02], 'LineWidth', 1.0);

% 表头文字
for j = 1:n_cols
    x_c = left + (j-1)*col_w + col_w/2;
    text(ax_t, x_c, top - row_h/2 + 0.04, col_headers{j}, ...
        'Units','normalized', 'HorizontalAlignment','center', ...
        'FontSize', 11, 'FontWeight', 'bold', 'FontName', 'SimSun');
end

% 数据行
row_data = {
    [algo_names{1},'-VMD'], acc_all(1), prec_all(1), rec_all(1), f1_all(1);
    [algo_names{2},'-VMD'], acc_all(2), prec_all(2), rec_all(2), f1_all(2);
    [algo_names{3},'-VMD'], acc_all(3), prec_all(3), rec_all(3), f1_all(3);
};

for i = 1:n_rows
    y_c = top - row_h/2 + 0.04 - i*row_h;
    for j = 1:n_cols
        x_c = left + (j-1)*col_w + col_w/2;
        if j == 1
            val_str = row_data{i,1};
        else
            val_str = sprintf('%.2f', row_data{i,j});
        end
        text(ax_t, x_c, y_c, val_str, ...
            'Units','normalized', 'HorizontalAlignment','center', ...
            'FontSize', 11, 'FontName', 'SimSun');
    end
end

% 底线
bottom_y = top + 0.04 - (n_rows+1)*row_h;
annotation(fig_table, 'line', [left, right_end], [bottom_y, bottom_y], 'LineWidth', 1.5);

title(ax_t, '表X  三种优化算法诊断性能对比', ...
    'Units','normalized', 'Position',[0.5, 0.97], ...
    'FontSize', 12, 'FontWeight', 'bold', 'FontName', 'SimSun');

%% ===== 图2：混淆矩阵（三算法并排，学术风格）=====
fig_cm = figure('Name', '混淆矩阵对比', 'Color', 'w', 'Position', [50, 50, 1500, 520]);

% 学术配色：白->浅蓝->深蓝，对角线突出但非对角线可读
cmap_academic = [linspace(1,0.18,64)', linspace(1,0.46,64)', linspace(1,0.71,64)'];

short_labels = {'正常','内0.007','滚0.007','外0.007', ...
                '内0.014','滚0.014','外0.014', ...
                '内0.021','滚0.021','外0.021'};

% 手动设置三个子图位置，留足边距避免裁切
% [left, bottom, width, height]  单位：归一化
cm_positions = {
    [0.04,  0.12, 0.27, 0.75];   % GWO
    [0.36,  0.12, 0.27, 0.75];   % SSA
    [0.68,  0.12, 0.27, 0.75];   % OCSSA
};

for a = 1:n_algo
    ax_cm = subplot(1, 3, a);
    ax_cm.Position = cm_positions{a};
    cm = conf_all{a};

    % 转为百分比（按真实类别行归一化）
    cm_pct = cm ./ (sum(cm, 2) + 1e-10) * 100;

    imagesc(cm_pct, [0, 100]);
    colormap(ax_cm, cmap_academic);

    if a == n_algo
        cb = colorbar;
        cb.Label.String = '识别率 (%)';
        cb.Label.FontSize = 10;
        cb.FontSize = 9;
    end

    % 数值标注：显示百分比，深色格用白字，浅色格用黑字
    for r = 1:num_classes
        for c = 1:num_classes
            pct = cm_pct(r, c);
            if pct < 1 && cm(r,c) == 0, continue; end
            if pct > 55
                txt_color = [1 1 1];   % 白字
            else
                txt_color = [0 0 0];   % 黑字
            end
            if pct >= 1
                label_str = sprintf('%.0f%%', pct);
            else
                label_str = sprintf('%d', cm(r,c));
            end
            text(c, r, label_str, ...
                'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
                'Color', txt_color, 'FontSize', 8, 'FontName', 'SimSun');
        end
    end

    % 坐标轴设置
    xticks(1:num_classes); yticks(1:num_classes);
    xticklabels(short_labels); yticklabels(short_labels);
    xtickangle(45);
    ax_cm.FontSize  = 9;
    ax_cm.FontName  = 'SimSun';
    ax_cm.LineWidth = 1.0;
    ax_cm.TickLength = [0 0];
    ax_cm.DataAspectRatio = [1 1 1];
    box on;

    % 网格线（细分隔线）
    hold on;
    for k = 0.5:1:num_classes+0.5
        plot([k k], [0.5 num_classes+0.5], 'Color', [0.85 0.85 0.85], 'LineWidth', 0.4);
        plot([0.5 num_classes+0.5], [k k], 'Color', [0.85 0.85 0.85], 'LineWidth', 0.4);
    end
    hold off;

    xlabel('预测类别', 'FontSize', 10, 'FontName', 'SimSun');
    ylabel('真实类别', 'FontSize', 10, 'FontName', 'SimSun');
    title(sprintf('%s-VMD-CNN-BiLSTM  (Acc=%.2f%%)', algo_names{a}, acc_all(a)), ...
        'FontSize', 11, 'FontWeight', 'bold', 'FontName', 'SimSun');
end

sgtitle('三种优化算法混淆矩阵对比', 'FontSize', 13, 'FontWeight', 'bold', 'FontName', 'SimSun');

%% ===== 图3：各类别 F1 雷达图（折线近似）=====
figure('Name', '各类别F1对比', 'Color', 'w', 'Position', [1000, 50, 700, 500]);
hold on;

f1_per_class = zeros(n_algo, num_classes);
for a = 1:n_algo
    cm = conf_all{a};
    for c = 1:num_classes
        tp = cm(c,c);
        fp = sum(cm(:,c)) - tp;
        fn = sum(cm(c,:)) - tp;
        p  = tp / (tp + fp + 1e-10);
        r  = tp / (tp + fn + 1e-10);
        f1_per_class(a,c) = 2*p*r/(p+r+1e-10) * 100;
    end
    plot(1:num_classes, f1_per_class(a,:), '-o', ...
        'Color', algo_colors(a,:), 'LineWidth', 1.8, 'MarkerSize', 6, ...
        'MarkerFaceColor', algo_colors(a,:));
end

ax = gca;
ax.XTick = 1:num_classes;
ax.XTickLabel = class_labels;
ax.XTickLabelRotation = 30;
ax.FontSize  = 10;
ax.GridAlpha = 0.3;
ax.YLim = [max(0, min(f1_per_class(:)) - 5), 102];
grid on; box on;

xlabel('故障类别', 'FontSize', 12);
ylabel('F1-Score (%)', 'FontSize', 12);
title('各故障类别 F1-Score 对比', 'FontSize', 13, 'FontWeight', 'bold');
legend(algo_names, 'Location', 'southeast', 'FontSize', 11);

%% ===== 图4：三线表 - 各类别F1明细 =====
fig_f1 = figure('Name', '各类别F1三线表', 'Color', 'w', 'Position', [800, 50, 720, 480]);
ax_f = axes(fig_f1, 'Visible', 'off');
ax_f.Position = [0, 0, 1, 1];

f1_col_headers = {'故障类别', 'GWO (%)', 'SSA (%)', 'OCSSA (%)'};
nfc = numel(f1_col_headers);
nfr = num_classes + 1;  % 数据行 + 宏平均行
f1_left = 0.04; f1_right = 0.97;
f1_top  = 0.90; f1_rowh  = 0.072;
f1_colw = (f1_right - f1_left) / nfc;

annotation(fig_f1,'line',[f1_left,f1_right],[f1_top+0.04,f1_top+0.04],'LineWidth',1.5);
annotation(fig_f1,'line',[f1_left,f1_right],[f1_top-f1_rowh+0.02,f1_top-f1_rowh+0.02],'LineWidth',1.0);

for j = 1:nfc
    xc = f1_left + (j-1)*f1_colw + f1_colw/2;
    text(ax_f, xc, f1_top - f1_rowh/2 + 0.04, f1_col_headers{j}, ...
        'Units','normalized','HorizontalAlignment','center', ...
        'FontSize',10,'FontWeight','bold','FontName','SimSun');
end

for i = 1:num_classes
    yc = f1_top - f1_rowh/2 + 0.04 - i*f1_rowh;
    for j = 1:nfc
        xc = f1_left + (j-1)*f1_colw + f1_colw/2;
        if j == 1
            vs = class_labels{i};
        else
            vs = sprintf('%.2f', f1_per_class(j-1, i));
        end
        text(ax_f, xc, yc, vs, 'Units','normalized', ...
            'HorizontalAlignment','center','FontSize',10,'FontName','SimSun');
    end
end

% 宏平均行
yc_avg = f1_top - f1_rowh/2 + 0.04 - (num_classes+1)*f1_rowh;
annotation(fig_f1,'line',[f1_left,f1_right],[yc_avg+f1_rowh/2+0.01, yc_avg+f1_rowh/2+0.01],'LineWidth',0.8,'LineStyle','--');
for j = 1:nfc
    xc = f1_left + (j-1)*f1_colw + f1_colw/2;
    vs = '宏平均'; if j > 1, vs = sprintf('%.2f', f1_all(j-1)); end
    text(ax_f, xc, yc_avg, vs, 'Units','normalized', ...
        'HorizontalAlignment','center','FontSize',10,'FontWeight','bold','FontName','SimSun');
end

f1_bottom = f1_top + 0.04 - (nfr+1)*f1_rowh;
annotation(fig_f1,'line',[f1_left,f1_right],[f1_bottom,f1_bottom],'LineWidth',1.5);

title(ax_f,'表X  各故障类别 F1-Score 明细 (%)', ...
    'Units','normalized','Position',[0.5,0.97], ...
    'FontSize',12,'FontWeight','bold','FontName','SimSun');

%% ===== 控制台：打印论文用三线表 =====
sep_long  = repmat('─', 1, 62);
sep_short = repmat('─', 1, 62);

fprintf('\n\n');
fprintf('%s\n', sep_long);
fprintf('  表X  三种优化算法诊断性能对比\n');
fprintf('%s\n', sep_long);
fprintf('  %-14s  %9s  %9s  %9s  %9s\n', '算法', '准确率(%)', '精确率(%)', '召回率(%)', 'F1(%)');
fprintf('%s\n', sep_short);
for a = 1:n_algo
    fprintf('  %-14s  %9.2f  %9.2f  %9.2f  %9.2f\n', ...
        [algo_names{a},'-VMD'], acc_all(a), prec_all(a), rec_all(a), f1_all(a));
end
fprintf('%s\n\n', sep_long);

fprintf('%s\n', sep_long);
fprintf('  表X  三种算法最优VMD参数（第1类故障）\n');
fprintf('%s\n', sep_long);
fprintf('  %-14s  %10s  %8s  %10s\n', '算法', 'alpha', 'K', 'IMF索引');
fprintf('%s\n', sep_short);
for a = 1:n_algo
    fprintf('  %-14s  %10d  %8d  %10d\n', algo_names{a}, ...
        best_params(a,1), best_params(a,2), best_params(a,3));
end
fprintf('%s\n\n', sep_long);

fprintf('%s\n', sep_long);
fprintf('  表X  各故障类别 F1-Score 明细 (%%)\n');
fprintf('%s\n', sep_long);
hdr = sprintf('  %-18s', '故障类别');
for a = 1:n_algo, hdr = [hdr, sprintf('%12s', algo_names{a})]; end
fprintf('%s\n', hdr);
fprintf('%s\n', sep_short);
for c = 1:num_classes
    row = sprintf('  %-18s', class_labels{c});
    for a = 1:n_algo
        row = [row, sprintf('%12.2f', f1_per_class(a,c))];
    end
    fprintf('%s\n', row);
end
fprintf('%s\n', sep_short);
row = sprintf('  %-18s', '宏平均');
for a = 1:n_algo, row = [row, sprintf('%12.2f', f1_all(a))]; end
fprintf('%s\n', row);
fprintf('%s\n\n', sep_long);

fprintf('评估完成。\n');

%% ===== 局部函数 =====
function [acc, prec, rec, f1, cm] = calc_metrics(y_true, y_pred, num_classes)
    cm  = confusionmat(y_true, y_pred, 'Order', 1:num_classes);
    acc = sum(diag(cm)) / sum(cm(:)) * 100;

    p_cls = zeros(num_classes,1);
    r_cls = zeros(num_classes,1);
    f_cls = zeros(num_classes,1);
    for c = 1:num_classes
        tp = cm(c,c);
        fp = sum(cm(:,c)) - tp;
        fn = sum(cm(c,:)) - tp;
        p_cls(c) = tp / (tp + fp + 1e-10);
        r_cls(c) = tp / (tp + fn + 1e-10);
        f_cls(c) = 2*p_cls(c)*r_cls(c) / (p_cls(c)+r_cls(c)+1e-10);
    end
    prec = mean(p_cls) * 100;
    rec  = mean(r_cls) * 100;
    f1   = mean(f_cls) * 100;
end
