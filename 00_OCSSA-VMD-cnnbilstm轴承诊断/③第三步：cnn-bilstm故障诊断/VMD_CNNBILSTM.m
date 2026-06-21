%% 初始化
clear
close all
clc
warning off
try
    parallel.gpu.enableCUDAForwardCompatibility(true);
catch
end

fprintf('==============================================\n');
fprintf('           VMD-CNN-BiLSTM故障诊断程序          \n');
fprintf('==============================================\n\n');

% 数据读取
fprintf('加载数据...\n');
addpath(genpath(pwd));
load vmddata.mat  % 加载处理得到的特征数据
data = vmddata;
fprintf('  数据加载完成！\n');
fprintf('  数据维度：%d × %d\n', size(data, 1), size(data, 2));
fprintf('  数据均值：%.4f\n', mean(data(:)));
fprintf('  数据方差：%.4f\n', var(data(:)));

% 参数设置
bv = 120;    % 每种状态有120个样本
fprintf('\n参数设置：\n');
fprintf('  每种状态样本数：%d\n', bv);

% 添加标签值
fprintf('添加样本标签...\n');
hhh = size(data, 2);
for i = 1:size(data, 1)/bv
    data(1 + bv * (i - 1):bv * i, hhh + 1) = i;
end
input = data(:, 1:hhh);
output = data(:, end);

fprintf('  标签添加完成！\n');
fprintf('  特征维度：%d\n', hhh);
fprintf('  标签类别数：%d\n', max(output));

% 保存原始输出标签用于后续分析
output_numeric = output;

% 划分训练集和测试集
fprintf('\n划分训练集和测试集...\n');
jg = bv;   % 每种120个样本
tn = 90;    % 选前tn个样本作为训练
input_train = []; output_train = [];
input_test = []; output_test = [];

for i = 1:max(data(:, end))
    input_train = [input_train; input(1 + jg * (i - 1):jg * (i - 1) + tn, :)];
    output_train = [output_train; output(1 + jg * (i - 1):jg * (i - 1) + tn, :)];
    input_test = [input_test; input(jg * (i - 1) + tn + 1:i * jg, :)];
    output_test = [output_test; output(jg * (i - 1) + tn + 1:i * jg, :)];
end

fprintf('  训练集样本数：%d\n', size(input_train, 1));
fprintf('  测试集样本数：%d\n', size(input_test, 1));
fprintf('  训练集与测试集比例：%d:%d\n', tn, jg - tn);

% 数据归一化
fprintf('\n数据归一化处理...\n');
input_train = input_train';
input_test = input_test';
[inputn_train, inputps] = mapminmax(input_train);
[inputn_test, inputtestps] = mapminmax('apply', input_test, inputps);
output_train_categorical = categorical(output_train);
output_test_categorical = categorical(output_test);
fprintf('  归一化完成！\n');

% 数据重塑为适合CNN输入的格式
fprintf('重塑数据格式...\n');
for i = 1:size(input_train, 2)
    Train_xNorm{i, :} = reshape(inputn_train(:, i), hhh, 1, 1);
end

for i = 1:size(input_test, 2)
    Test_xNorm{i, :} = reshape(inputn_test(:, i), hhh, 1, 1);
end
fprintf('  数据重塑完成！\n');

% 网络参数设置
numFeatures = size(input, 2);
numHiddens = 120;
numClasses = 10;

fprintf('\n网络参数设置：\n');
fprintf('  输入特征维度：%d\n', numFeatures);
fprintf('  BiLSTM隐藏层单元数：%d\n', numHiddens);
fprintf('  输出类别数：%d\n', numClasses);

% 构建网络结构
fprintf('构建VMD-CNN-BiLSTM网络结构...\n');
layers0 = [ ...
    sequenceInputLayer([numFeatures, 1, 1], 'name', 'input')   % 输入层
    sequenceFoldingLayer('name', 'fold')         % 序列折叠层
    
    convolution2dLayer([6, 1], 8, 'Stride', [1, 1], 'name', 'conv1')  % 卷积层
    batchNormalizationLayer('name', 'batchnorm1')  % BN层
    reluLayer('name', 'relu1')       % ReLU激活层
     
    maxPooling2dLayer([2, 1], 'Stride', 2, 'Padding', 'same', 'name', 'maxpool')   % 池化层
    sequenceUnfoldingLayer('name', 'unfold')       % 序列展开层
    flattenLayer('name', 'flatten')
    
    bilstmLayer(30, 'Outputmode', 'last', 'name', 'hidden1')  % BiLSTM层
    dropoutLayer(0.2, 'name', 'dropout_1')        % Dropout层

    fullyConnectedLayer(numClasses, 'name', 'fullconnect')   % 全连接层
    
    softmaxLayer('Name', 'softmax')
    classificationLayer('name', 'output')];

lgraph0 = layerGraph(layers0);
lgraph0 = connectLayers(lgraph0, 'fold/miniBatchSize', 'unfold/miniBatchSize');
fprintf('  网络结构构建完成！\n');

% 显示网络结构
fprintf('\n网络层数：%d\n', numel(layers0));
fprintf('==============================================\n');

% 设置训练超参数
fprintf('\n设置训练超参数...\n');
options0 = trainingOptions('adam', ...                 % 优化算法Adam
    'MaxEpochs', 150, ...                            % 最大训练轮数
    'GradientThreshold', 1, ...                       % 梯度阈值
    'InitialLearnRate', 0.01, ...         % 初始学习率
    'LearnRateSchedule', 'piecewise', ...             % 学习率调度
    'LearnRateDropPeriod', 100, ...                   % 训练100轮后开始降低学习率
    'LearnRateDropFactor', 0.01, ...                    % 学习率降低因子
    'L2Regularization', 0.001, ...         % L2正则化参数
    'ExecutionEnvironment', 'gpu', ...                 % 训练环境
    'Verbose', 1, ...                                 % 显示训练过程
    'Plots', 'training-progress', ...                 % 显示训练进度图
    'ValidationData', {Test_xNorm, output_test_categorical}, ...   % 验证数据
    'ValidationFrequency', 30);                       % 每30次迭代验证一次

fprintf('  超参数设置完成！\n');
fprintf('  最大训练轮数：%d\n', 150);
fprintf('  初始学习率：%.3f\n', 0.01);
fprintf('==============================================\n');

% 开始训练
fprintf('\n开始训练VMD-CNN-BiLSTM模型...\n');
t0 = tic;  % 开始计时
net = trainNetwork(Train_xNorm, output_train_categorical, lgraph0, options0);
trainingTime = toc(t0); % 记录训练时间
training_time = trainingTime; % 统一变量名


fprintf('  模型训练完成！\n');
fprintf('  总训练时间：%.2f 秒\n', trainingTime);

% 模型评估
fprintf('\n评估模型性能...\n');
pred_categorical = classify(net, Test_xNorm);

% 将预测结果和测试标签转换为数值类型以便计算
pred = double(pred_categorical);
output_test_numeric = double(output_test_categorical);

accuracy = sum(output_test_numeric == pred) / length(pred);   % 计算预测准确率

%% 保存消融实验结果
% 强制生成10×10混淆矩阵
if ~exist('confMat', 'var')
    if exist('output_test_numeric', 'var')
        confMat = confusionmat(output_test_numeric, pred, 'Order', 1:numClasses);
    elseif exist('output_test', 'var')
        confMat = confusionmat(output_test, pred, 'Order', 1:numClasses);
    end
end

num_classes = size(confMat, 1);
precision_c = zeros(num_classes, 1);
recall_c = zeros(num_classes, 1);
f1_c = zeros(num_classes, 1);

for i = 1:num_classes
    tp = confMat(i,i);
    fp = sum(confMat(:,i)) - tp;
    fn = sum(confMat(i,:)) - tp;
    
    precision_c(i) = tp / (tp + fp + eps);
    recall_c(i) = tp / (tp + fn + eps);
    f1_c(i) = 2 * precision_c(i) * recall_c(i) / (precision_c(i) + recall_c(i) + eps);
end

precision = mean(precision_c);
recall = mean(recall_c);
f1_score = mean(f1_c);

save_path = 'E:\(故障诊断)VMD-CNN-LSTM在滚动轴承故障诊断\05_Results\xiaorong\result_VMD_CNNBILSTM.mat';
if ~exist(fileparts(save_path), 'dir'), mkdir(fileparts(save_path)); end
save(save_path, 'accuracy', 'f1_score', 'confMat', 'precision', 'recall', 'training_time');
fprintf('消融实验数据已保存至: %s\n', save_path);

fprintf('==============================================\n');
fprintf('          模型评估结果\n');
fprintf('==============================================\n');
fprintf('测试集准确率：%.2f%%\n', accuracy * 100);
fprintf('测试集样本数：%d\n', length(pred));
fprintf('正确分类数：%d\n', sum(output_test_numeric == pred));
fprintf('错误分类数：%d\n', sum(output_test_numeric ~= pred));
fprintf('==============================================\n');

% 绘制混淆矩阵
fprintf('\n绘制混淆矩阵...\n');
figure
confMat = confusionmat(output_test_numeric, pred);  % 计算混淆矩阵
confusionchart(confMat);
xlabel('预测标签')
ylabel('真实标签')
title(['VMD-CNN-BiLSTM测试集准确率 = ', num2str(accuracy * 100), '%'])

% 绘制预测结果散点图
fprintf('绘制预测结果对比图...\n');
figure
scatter(1:length(pred), pred, 'r^')
hold on
scatter(1:length(pred), output_test_numeric, 'b*')
legend('预测类别', '真实类别', 'Location', 'NorthWest')
title(['VMD-CNN-BiLSTM测试集准确率 = ', num2str(accuracy * 100), '%'])
xlabel('样本序号')
ylabel('类别标签')
box on
set(gca, 'fontsize', 12)

fprintf('\n==============================================\n');
fprintf('          故障诊断完成！\n');
fprintf('==============================================\n');

% 显示详细分类报告
fprintf('\n分类报告：\n');
for i = 1:numClasses
    idx = find(output_test_numeric == i);
    correct = sum(pred(idx) == i);
    total = length(idx);
    if total > 0
        accuracy_per_class = correct / total * 100;
        fprintf('  类别 %d: %.1f%% (%d/%d)\n', i, accuracy_per_class, correct, total);
    else
        fprintf('  类别 %d: 无测试样本\n', i);
    end
end

% 计算并显示混淆矩阵的详细指标
fprintf('\n混淆矩阵详细指标：\n');
fprintf('%-10s %-10s %-10s %-10s %-10s\n', '类别', '精确率', '召回率', 'F1分数', '样本数');
for i = 1:numClasses
    % 计算精确率
    TP = confMat(i, i);
    FP = sum(confMat(:, i)) - TP;
    precision = TP / (TP + FP);
    
    % 计算召回率
    FN = sum(confMat(i, :)) - TP;
    recall = TP / (TP + FN);
    
    % 计算F1分数
    f1_score = 2 * (precision * recall) / (precision + recall);
    
    % 样本数
    total_samples = sum(confMat(i, :));
    
    fprintf('%-10d %-10.3f %-10.3f %-10.3f %-10d\n', i, precision, recall, f1_score, total_samples);
end

%% 删除路径，以免被其他函数混淆
rmpath(genpath(pwd))
fprintf('\n程序执行完毕！\n');