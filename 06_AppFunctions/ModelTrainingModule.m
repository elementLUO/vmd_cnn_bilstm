function [trained_model, training_info] = perform_model_training(epochs, learning_rate, lstm_units)
% 模型训练模块 - 基于VMD_CNNBILSTM.m的完整实现
%
% 输入参数:
%   epochs - 训练轮数
%   learning_rate - 学习率
%   lstm_units - BiLSTM隐藏单元数
%
% 输出参数:
%   trained_model - 训练好的模型
%   training_info - 训练信息结构体

    fprintf('=== 开始CNN-BiLSTM模型训练 ===\n');
    
    % 检查特征文件 - 优先基于脚本位置查找
    script_dir = fileparts(mfilename('fullpath'));
    project_base = fileparts(script_dir); % 414...
    
    feature_dir = fullfile(project_base, '②第二步：OCSSA-VMD-特征提取');
    if ~exist(feature_dir, 'dir')
         feature_dir = fullfile(pwd, '②第二步：OCSSA-VMD-特征提取');
    end
    
    vmd_file = fullfile(feature_dir, 'vmddata.mat');
    
    if ~exist(vmd_file, 'file')
        error('特征文件不存在: %s', vmd_file);
    end
    
    % 加载特征数据
    fprintf('加载特征数据...\n');
    vmd_struct = load(vmd_file);
    data = vmd_struct.vmddata;
    fprintf('  数据加载完成！\n');
    fprintf('  数据维度：%d × %d\n', size(data, 1), size(data, 2));
    
    % 参数设置（与VMD_CNNBILSTM.m一致）
    bv = 120;    % 每种状态有120个样本
    tn = 90;     % 选前90个样本作为训练
    
    fprintf('\n参数设置：\n');
    fprintf('  每种状态样本数：%d\n', bv);
    fprintf('  训练样本数：%d\n', tn);
    fprintf('  测试样本数：%d\n', bv - tn);
    
    % 数据预处理
    input = data(:, 1:end-1);
    output = data(:, end);
    
    fprintf('  特征维度：%d\n', size(input, 2));
    fprintf('  标签类别数：%d\n', max(output));
    
    % 划分训练集和测试集
    fprintf('\n划分训练集和测试集...\n');
    jg = bv;   % 每种120个样本
    input_train = []; output_train = [];
    input_test = []; output_test = [];
    
    for i = 1:max(output)
        input_train = [input_train; input(1 + jg * (i - 1):jg * (i - 1) + tn, :)];
        output_train = [output_train; output(1 + jg * (i - 1):jg * (i - 1) + tn, :)];
        input_test = [input_test; input(jg * (i - 1) + tn + 1:i * jg, :)];
        output_test = [output_test; output(jg * (i - 1) + tn + 1:i * jg, :)];
    end
    
    fprintf('  训练集样本数：%d\n', size(input_train, 1));
    fprintf('  测试集样本数：%d\n', size(input_test, 1));
    
    % 数据归一化
    fprintf('\n数据归一化处理...\n');
    input_train = input_train';
    input_test = input_test';
    [inputn_train, inputps] = mapminmax(input_train);
    inputn_test = mapminmax('apply', input_test, inputps);
    output_train_categorical = categorical(output_train);
    output_test_categorical = categorical(output_test);
    fprintf('  归一化完成！\n');
    
    % 数据重塑为适合CNN输入的格式
    fprintf('重塑数据格式...\n');
    numFeatures = size(input, 2);
    
    Train_xNorm = {};
    Test_xNorm = {};
    
    for i = 1:size(input_train, 2)
        Train_xNorm{i, :} = reshape(inputn_train(:, i), numFeatures, 1, 1);
    end
    
    for i = 1:size(input_test, 2)
        Test_xNorm{i, :} = reshape(inputn_test(:, i), numFeatures, 1, 1);
    end
    fprintf('  数据重塑完成！\n');
    
    % 网络参数设置
    numClasses = max(output);
    
    fprintf('\n网络参数设置：\n');
    fprintf('  输入特征维度：%d\n', numFeatures);
    fprintf('  BiLSTM隐藏层单元数：%d\n', lstm_units);
    fprintf('  输出类别数：%d\n', numClasses);
    
    % 构建VMD-CNN-BiLSTM网络结构（与VMD_CNNBILSTM.m完全一致）
    fprintf('构建VMD-CNN-BiLSTM网络结构...\n');
    layers = [ ...
        sequenceInputLayer([numFeatures, 1, 1], 'name', 'input')   % 输入层
        sequenceFoldingLayer('name', 'fold')         % 序列折叠层
        
        convolution2dLayer([6, 1], 8, 'Stride', [1, 1], 'name', 'conv1')  % 卷积层
        batchNormalizationLayer('name', 'batchnorm1')  % BN层
        reluLayer('name', 'relu1')       % ReLU激活层
         
        maxPooling2dLayer([2, 1], 'Stride', 2, 'Padding', 'same', 'name', 'maxpool')   % 池化层
        sequenceUnfoldingLayer('name', 'unfold')       % 序列展开层
        flattenLayer('name', 'flatten')
        
        bilstmLayer(lstm_units, 'Outputmode', 'last', 'name', 'hidden1')  % BiLSTM层
        dropoutLayer(0.2, 'name', 'dropout_1')        % Dropout层

        fullyConnectedLayer(numClasses, 'name', 'fullconnect')   % 全连接层
        
        softmaxLayer('Name', 'softmax')
        classificationLayer('name', 'output')];

    lgraph = layerGraph(layers);
    lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');
    fprintf('  网络结构构建完成！\n');
    
    % 显示网络结构
    fprintf('\n网络层数：%d\n', numel(layers));
    fprintf('==============================================\n');
    
    % 设置训练超参数（与VMD_CNNBILSTM.m完全一致）
    fprintf('\n设置训练超参数...\n');
    options = trainingOptions('adam', ...                 % 优化算法Adam
        'MaxEpochs', epochs, ...                          % 最大训练轮数
        'GradientThreshold', 1, ...                       % 梯度阈值
        'InitialLearnRate', learning_rate, ...            % 初始学习率
        'LearnRateSchedule', 'piecewise', ...             % 学习率调度
        'LearnRateDropPeriod', 100, ...                   % 训练100轮后开始降低学习率
        'LearnRateDropFactor', 0.01, ...                 % 学习率降低因子
        'L2Regularization', 0.001, ...                   % L2正则化参数
        'ExecutionEnvironment', 'cpu', ...                % 训练环境
        'Verbose', 0, ...                                 % 不显示详细训练过程
        'ValidationData', {Test_xNorm, output_test_categorical}, ...   % 验证数据
        'ValidationFrequency', 30);                       % 每30次迭代验证一次
    
    fprintf('  超参数设置完成！\n');
    fprintf('  最大训练轮数：%d\n', epochs);
    fprintf('  初始学习率：%.4f\n', learning_rate);
    fprintf('==============================================\n');
    
    % 开始训练
    fprintf('\n开始训练VMD-CNN-BiLSTM模型...\n');
    tic;
    trained_model = trainNetwork(Train_xNorm, output_train_categorical, lgraph, options);
    training_time = toc;
    fprintf('  模型训练完成！\n');
    fprintf('  总训练时间：%.2f 秒\n', training_time);
    
    % 模型评估
    fprintf('\n评估模型性能...\n');
    pred_categorical = classify(trained_model, Test_xNorm);
    
    % 将预测结果和测试标签转换为数值类型以便计算
    pred = double(pred_categorical);
    output_test_numeric = double(output_test_categorical);
    
    accuracy = sum(output_test_numeric == pred) / length(pred);   % 计算预测准确率
    
    fprintf('==============================================\n');
    fprintf('          模型评估结果\n');
    fprintf('==============================================\n');
    fprintf('测试集准确率：%.2f%%\n', accuracy * 100);
    fprintf('测试集样本数：%d\n', length(pred));
    fprintf('正确分类数：%d\n', sum(output_test_numeric == pred));
    fprintf('错误分类数：%d\n', sum(output_test_numeric ~= pred));
    fprintf('==============================================\n');
    
    % 计算混淆矩阵和详细指标
    confMat = confusionmat(output_test_numeric, pred);
    
    % 计算精确率、召回率、F1分数
    precision = diag(confMat) ./ sum(confMat, 1)';
    recall = diag(confMat) ./ sum(confMat, 2);
    f1_score = 2 * (precision .* recall) ./ (precision + recall);
    
    % 处理NaN值
    precision(isnan(precision)) = 0;
    recall(isnan(recall)) = 0;
    f1_score(isnan(f1_score)) = 0;
    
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
        total_samples = sum(confMat(i, :));
        fprintf('%-10d %-10.3f %-10.3f %-10.3f %-10d\n', i, precision(i), recall(i), f1_score(i), total_samples);
    end
    
    % 构建训练信息结构体
    training_info = struct();
    training_info.training_time = training_time;
    training_info.accuracy = accuracy;
    training_info.train_samples = size(input_train, 2);
    training_info.test_samples = size(input_test, 2);
    training_info.confusion_matrix = confMat;
    training_info.precision = precision;
    training_info.recall = recall;
    training_info.f1_score = f1_score;
    training_info.avg_precision = mean(precision, 'omitnan');
    training_info.avg_recall = mean(recall, 'omitnan');
    training_info.avg_f1 = mean(f1_score, 'omitnan');
    training_info.predictions = pred;
    training_info.true_labels = output_test_numeric;
    training_info.network_layers = numel(layers);
    
    fprintf('\n==============================================\n');
    fprintf('          模型训练完成！\n');
    fprintf('==============================================\n');
end