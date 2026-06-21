%% 消融实验绘图脚本
% 功能：加载4个模型的训练结果，绘制准确率/F1分数对比图和混淆矩阵对比图
% 作者：Trae AI Assistant
% 日期：2026-01-25

clc; clear; close all;

%% 1. 数据加载与预处理
% 定义模型名称和对应的结果文件名
model_names = {'CNN-LSTM', 'CNN-BiLSTM', 'VMD-CNN-LSTM', 'VMD-CNN-BiLSTM'};
file_names = {
    'result_CNNLSTM.mat', ...
    'result_CNNBILSTM.mat', ...
    'result_VMD_CNNLSTM.mat', ...
    'result_VMD_CNNBILSTM.mat'
};

% 结果存放路径
results_dir = fullfile(pwd, '05_Results', 'xiaorong');

% 初始化存储变量
accuracies = zeros(1, 4);
f1_scores = zeros(1, 4);
precisions = zeros(1, 4);
recalls = zeros(1, 4);
conf_matrices = cell(1, 4);

fprintf('正在加载消融实验数据...\n');

for i = 1:4
    file_path = fullfile(results_dir, file_names{i});
    
    if exist(file_path, 'file')
        data = load(file_path);
        accuracies(i) = data.accuracy * 100; % 转换为百分比
        f1_scores(i) = data.f1_score * 100;  % 转换为百分比
        
        % 尝试读取精确率和召回率，如果旧文件没有则通过混淆矩阵计算
        if isfield(data, 'precision') && isfield(data, 'recall')
            precisions(i) = data.precision * 100;
            recalls(i) = data.recall * 100;
        else
            cm = data.confMat;
            num_classes = size(cm, 1);
            prec_c = zeros(num_classes, 1);
            rec_c = zeros(num_classes, 1);
            for c = 1:num_classes
                tp = cm(c,c);
                fp = sum(cm(:,c)) - tp;
                fn = sum(cm(c,:)) - tp;
                prec_c(c) = tp / (tp + fp + eps);
                rec_c(c) = tp / (tp + fn + eps);
            end
            precisions(i) = mean(prec_c) * 100;
            recalls(i) = mean(rec_c) * 100;
        end
        
        conf_matrices{i} = data.confMat;
        fprintf('  [已加载] %s (Acc: %.2f%%, Prec: %.2f%%, Rec: %.2f%%, F1: %.2f%%)\n', ...
            model_names{i}, accuracies(i), precisions(i), recalls(i), f1_scores(i));
    else
        % 模拟数据（用于调试绘图风格）
        warning('文件 %s 不存在，使用模拟数据代替。', file_names{i});
        accuracies(i) = (0.85 + rand() * 0.14) * 100;
        f1_scores(i) = (0.84 + rand() * 0.15) * 100;
        precisions(i) = (0.83 + rand() * 0.16) * 100;
        recalls(i) = (0.84 + rand() * 0.15) * 100;
        
        % 模拟混淆矩阵 (4类)
        num_classes = 4;
        cm = diag(floor(80 + rand(1, num_classes) * 20)); % 对角线主导
        noise = floor(rand(num_classes) * 5);
        cm = cm + noise;
        conf_matrices{i} = cm;
    end
end

%% 2. 绘制性能对比柱状图 (Accuracy & F1-Score)
figure('Name', '消融实验-性能对比', 'Color', 'w', 'Position', [100, 100, 800, 600]);

% 准备数据
y_data = [accuracies; f1_scores]'; % 4行2列

% 绘制分组柱状图
b = bar(y_data, 'GroupWidth', 0.8);

% 设置颜色 (深蓝 & 砖红 - 论文常用配色)
colors = [0/255, 114/255, 189/255;  % 深蓝
          217/255, 83/255, 25/255]; % 砖红
    
for k = 1:length(b)
    b(k).FaceColor = colors(k,:);
end

% 美化图表
grid on;
ax = gca;
ax.GridAlpha = 0.3;
ax.LineWidth = 1.2;
ax.FontSize = 12;
ax.YLim = [min([accuracies, f1_scores]) - 5, 101.5]; % 留出顶部空间显示数值标注

ylabel('指标 (%)', 'FontSize', 14, 'FontWeight', 'bold');
xlabel('模型', 'FontSize', 14, 'FontWeight', 'bold');
title('消融实验：准确率与F1得分对比', 'FontSize', 16, 'FontWeight', 'bold');
legend({'准确率', 'F1 得分'}, 'Location', 'northwest', 'FontSize', 12);
xticklabels(model_names);

% 在柱子上方显示数值
for i = 1:length(b)
    x_pos = b(i).XEndPoints;
    y_pos = b(i).YEndPoints;
    for j = 1:length(x_pos)
        text(x_pos(j), y_pos(j) + 0.5, sprintf('%.2f', y_pos(j)), ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', ...
            'FontSize', 10, 'FontWeight', 'bold');
    end
end

%% 打印表 3-3 所需的数据
fprintf('\n============================================================\n');
fprintf('                 表 3-3 时序网络结构消融实验诊断指标         \n');
fprintf('============================================================\n');
fprintf('%-20s | %-12s | %-12s | %-12s | %-12s\n', '评估模型名称', '准确率(%)', '精确率(%)', '召回率(%)', 'F1-Score(%)');
fprintf('---------------------|--------------|--------------|--------------|--------------\n');
for i = 1:4
    fprintf('%-20s | %-12.2f | %-12.2f | %-12.2f | %-12.2f\n', ...
        model_names{i}, accuracies(i), precisions(i), recalls(i), f1_scores(i));
end
fprintf('============================================================\n');

%% 3. 绘制混淆矩阵对比图
figure('Name', '消融实验-混淆矩阵对比', 'Color', 'w', 'Position', [150, 150, 1000, 800]);

for i = 1:4
    subplot(2, 2, i);
    cm = conf_matrices{i};
    
    % 使用 heatmap 绘图 (MATLAB 2017a及以上支持)
    if exist('heatmap', 'file')
        h = heatmap(cm);
        h.Title = model_names{i};
        h.XLabel = '预测类别';
        h.YLabel = '真实类别';
        h.Colormap = parula; % 或 sky
        h.CellLabelFormat = '%d';
        h.FontSize = 10;
    else
        % 兼容旧版本
        imagesc(cm);
        colormap(parula);
        colorbar;
        title(model_names{i});
        xlabel('预测类别');
        ylabel('真实类别');
        % 添加数值文本
        [rows, cols] = size(cm);
        for r = 1:rows
            for c = 1:cols
                text(c, r, num2str(cm(r, c)), 'HorizontalAlignment', 'center', 'Color', 'w');
            end
        end
    end
end

sgtitle('消融实验：混淆矩阵对比', 'FontSize', 16, 'FontWeight', 'bold');

fprintf('\n图表已生成，请导出用于论文。\n');
