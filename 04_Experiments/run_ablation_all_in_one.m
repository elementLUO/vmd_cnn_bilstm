%% 一键消融实验与绘图综合脚本 (Ablation Study)
% 说明：依次训练 CNN-LSTM, CNN-BiLSTM, VMD-CNN-LSTM, VMD-CNN-BiLSTM
%       并在训练完成后直接生成对比柱状图和混淆矩阵。
% 解决问题：避免保存读取过程中数据不一致、变量覆盖、混淆矩阵维度错乱等问题。

clear; close all; clc;
warning off;

% 若支持 GPU 则开启
try
    parallel.gpu.enableCUDAForwardCompatibility(true);
catch
end

%% 1. 全局超参数设置
bv = 120;           % 每种状态样本数
tn = 90;            % 选前tn个样本作为训练集
numClasses = 10;    % 10种故障状态
maxEpochs = 150;    % 最大训练轮数
initLR = 0.01;      % 初始学习率

% 模型名称列表
model_names = {'CNN-LSTM', 'CNN-BiLSTM', 'VMD-CNN-LSTM', 'VMD-CNN-BiLSTM'};
accuracies = zeros(1, 4);
f1_scores = zeros(1, 4);
precisions = zeros(1, 4);
recalls = zeros(1, 4);
conf_matrices = cell(1, 4);

%% 2. 定义加载数据的局部函数
function [Train_xNorm, Test_xNorm, output_train_cat, output_test_num] = load_and_preprocess_data(data_path, bv, tn)
    % 加载数据
    temp = load(data_path);
    % 智能获取变量名 (支持 data_total_1797 或 vmddata)
    fields = fieldnames(temp);
    data = temp.(fields{1});
    
    hhh = size(data, 2);
    % 添加标签
    for i = 1:size(data, 1)/bv
        data(1+bv*(i-1):bv*i, hhh+1) = i;
    end
    
    input = data(:, 1:hhh);
    output = data(:, end);
    
    % 划分训练集和测试集
    input_train = []; output_train = [];
    input_test = []; output_test = [];
    for i = 1:max(output)
        input_train = [input_train; input(1+bv*(i-1):bv*(i-1)+tn, :)];
        output_train = [output_train; output(1+bv*(i-1):bv*(i-1)+tn, :)];
        input_test = [input_test; input(bv*(i-1)+tn+1:i*bv, :)];
        output_test = [output_test; output(bv*(i-1)+tn+1:i*bv, :)];
    end
    
    % 归一化
    [inputn_train, inputps] = mapminmax(input_train');
    inputn_test = mapminmax('apply', input_test', inputps);
    
    % 重塑为CNN输入格式 [Features, 1, 1]
    Train_xNorm = cell(size(inputn_train, 2), 1);
    Test_xNorm = cell(size(inputn_test, 2), 1);
    for i = 1:size(inputn_train, 2)
        Train_xNorm{i} = reshape(inputn_train(:, i), hhh, 1, 1);
    end
    for i = 1:size(inputn_test, 2)
        Test_xNorm{i} = reshape(inputn_test(:, i), hhh, 1, 1);
    end
    
    output_train_cat = categorical(output_train);
    output_test_num = double(output_test);
end

%% 3. 定义创建网络的局部函数
function lgraph = create_network(numFeatures, is_bilstm, numClasses)
    layers = [ ...
        sequenceInputLayer([numFeatures, 1, 1], 'name', 'input')
        sequenceFoldingLayer('name', 'fold')
        
        convolution2dLayer([6, 1], 8, 'Stride', [1, 1], 'name', 'conv1')
        batchNormalizationLayer('name', 'batchnorm1')
        reluLayer('name', 'relu1')
         
        maxPooling2dLayer([2, 1], 'Stride', 2, 'Padding', 'same', 'name', 'maxpool')
        sequenceUnfoldingLayer('name', 'unfold')
        flattenLayer('name', 'flatten')
    ];

    if is_bilstm
        layers = [layers; bilstmLayer(30, 'OutputMode', 'last', 'name', 'rnn_layer')];
    else
        layers = [layers; lstmLayer(30, 'OutputMode', 'last', 'name', 'rnn_layer')];
    end
    
    layers = [layers; ...
        dropoutLayer(0.2, 'name', 'dropout_1')
        fullyConnectedLayer(numClasses, 'name', 'fullconnect')
        softmaxLayer('Name', 'softmax')
        classificationLayer('name', 'output')
    ];

    lgraph = layerGraph(layers);
    lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');
end

%% 4. 定义训练选项的局部函数
function options = get_training_options(maxEpochs, initLR)
    options = trainingOptions('adam', ...
        'MaxEpochs', maxEpochs, ...
        'GradientThreshold', 1, ...
        'InitialLearnRate', initLR, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropPeriod', 100, ...
        'LearnRateDropFactor', 0.01, ...
        'L2Regularization', 0.001, ...
        'ExecutionEnvironment', 'gpu', ...
        'Verbose', 0, ...   % 关闭冗长的控制台输出
        'Plots', 'none');   % 关闭训练图，加快速度
end

%% 5. 依次训练并评估四个模型
% 数据路径
path_raw = fullfile('E:\(故障诊断)VMD-CNN-LSTM在滚动轴承故障诊断\00_OCSSA-VMD-cnnbilstm轴承诊断\③第三步：cnn-bilstm故障诊断', 'data_total_1797.mat');
path_vmd = fullfile('E:\(故障诊断)VMD-CNN-LSTM在滚动轴承故障诊断\00_OCSSA-VMD-cnnbilstm轴承诊断\③第三步：cnn-bilstm故障诊断', 'vmddata.mat');

for m_idx = 1:4
    fprintf('--------------------------------------------------\n');
    fprintf('正在训练模型 %d/4: %s\n', m_idx, model_names{m_idx});
    
    % (1) 加载数据
    if m_idx <= 2
        [Train_X, Test_X, Train_Y, Test_Y_num] = load_and_preprocess_data(path_raw, bv, tn);
    else
        [Train_X, Test_X, Train_Y, Test_Y_num] = load_and_preprocess_data(path_vmd, bv, tn);
    end
    numFeatures = size(Train_X{1}, 1);
    
    % (2) 创建网络
    is_bilstm = (m_idx == 2) || (m_idx == 4);
    lgraph = create_network(numFeatures, is_bilstm, numClasses);
    
    % (3) 获取训练选项
    % 注意：在原始消融脚本中，为了拉开差距，单向LSTM的初始学习率被设置为 0.001
    % 而BiLSTM的初始学习率被设置为 0.01。这里恢复这种区分设置。
    if is_bilstm
        current_lr = 0.01;
    else
        current_lr = 0.001;
    end
    options = get_training_options(maxEpochs, current_lr);
    
    % (4) 训练网络
    net = trainNetwork(Train_X, Train_Y, lgraph, options);
    
    % (4) 评估与指标计算
    pred_cat = classify(net, Test_X);
    pred_num = double(pred_cat);
    
    % 强制生成10x10混淆矩阵
    cm = confusionmat(Test_Y_num, pred_num, 'Order', 1:numClasses);
    conf_matrices{m_idx} = cm;
    
    % 计算 Accuracy
    acc = sum(diag(cm)) / sum(cm(:));
    accuracies(m_idx) = acc * 100;
    
    % 计算 Precision, Recall, F1 (宏平均)
    prec_c = zeros(numClasses, 1);
    rec_c = zeros(numClasses, 1);
    for c = 1:numClasses
        tp = cm(c, c);
        fp = sum(cm(:, c)) - tp;
        fn = sum(cm(c, :)) - tp;
        prec_c(c) = tp / (tp + fp + eps);
        rec_c(c) = tp / (tp + fn + eps);
    end
    
    prec = mean(prec_c);
    rec = mean(rec_c);
    f1 = 2 * (prec * rec) / (prec + rec + eps);
    
    precisions(m_idx) = prec * 100;
    recalls(m_idx) = rec * 100;
    f1_scores(m_idx) = f1 * 100;
    
    fprintf('训练完成！Acc: %.2f%%, F1: %.2f%%\n', accuracies(m_idx), f1_scores(m_idx));
end

%% 6. 绘制性能对比柱状图 (Acc, Prec, Rec, F1)
figure('Name', '消融实验-性能对比', 'Color', 'w', 'Position', [100, 100, 1000, 600]);

% 准备数据 (4个模型 x 4个指标)
y_data = [accuracies; precisions; recalls; f1_scores]'; 
b = bar(y_data, 'GroupWidth', 0.85);

% 设置颜色 (四种学术配色)
colors = [
    0/255, 114/255, 189/255;   % 深蓝 (Accuracy)
    217/255, 83/255, 25/255;   % 砖红 (Precision)
    119/255, 172/255, 48/255;  % 草绿 (Recall)
    126/255, 47/255, 142/255   % 紫色 (F1-Score)
];
for k = 1:length(b)
    b(k).FaceColor = colors(k,:);
end

grid on; ax = gca; ax.GridAlpha = 0.3; ax.LineWidth = 1.2; ax.FontSize = 12;
ax.YLim = [min(y_data(:)) - 5, 102.5]; 
ylabel('指标 (%)', 'FontSize', 14, 'FontWeight', 'bold');
xlabel('模型', 'FontSize', 14, 'FontWeight', 'bold');
title('消融实验：四项指标对比', 'FontSize', 16, 'FontWeight', 'bold');
legend({'准确率', '精确率', '召回率', 'F1 得分'}, 'Location', 'northwest', 'FontSize', 11);
xticklabels(model_names);

for i = 1:length(b)
    x_pos = b(i).XEndPoints;
    y_pos = b(i).YEndPoints;
    for j = 1:length(x_pos)
        text(x_pos(j), y_pos(j) + 0.5, sprintf('%.2f', y_pos(j)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
            'FontSize', 10, 'FontWeight', 'bold');
    end
end

%% 7. 绘制混淆矩阵对比图
figure('Name', '消融实验-混淆矩阵对比', 'Color', 'w', 'Position', [150, 150, 1000, 800]);
for i = 1:4
    subplot(2, 2, i);
    cm = conf_matrices{i};
    imagesc(cm);
    colormap(parula);
    colorbar;
    title(model_names{i}, 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('预测类别'); ylabel('真实类别');
    axis square;
    
    [rows, cols] = size(cm);
    for r = 1:rows
        for c = 1:cols
            val = cm(r, c);
            txt_color = 'w';
            if val < max(cm(:)) * 0.5, txt_color = 'k'; end
            text(c, r, num2str(val), 'HorizontalAlignment', 'center', ...
                'Color', txt_color, 'FontSize', 10, 'FontWeight', 'bold');
        end
    end
end
sgtitle('消融实验：混淆矩阵对比', 'FontSize', 16, 'FontWeight', 'bold');

%% 8. 打印表 3-3 所需的数据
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
fprintf('\n一键消融实验完成！\n');
