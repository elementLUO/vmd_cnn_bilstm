function [coarse_classifier, inputps] = TrainCoarseClassifier(data, vmd_features)
% 训练粗分类器 - 使用统一参数提取特征
%
% 输入参数:
%   data - 原始数据 (1200×1797, 10类×120样本)
%   vmd_features - 已有的VMD特征（用于获取归一化参数）
%
% 输出参数:
%   coarse_classifier - 训练好的粗分类器
%   inputps - 归一化参数（用于测试时的特征归一化）

    fprintf('=== 训练粗分类器 ===\n');
    
    % 统一参数设置
    global_alpha = 2000;
    global_k = 5;
    
    fprintf('统一参数: α=%d, K=%d\n', global_alpha, global_k);
    fprintf('使用峭度最大准则选择IMF分量\n\n');
    
    % 初始化
    coarse_features = [];
    labels = [];
    
    % 对所有10类样本使用相同参数提取特征
    for i = 1:10
        fprintf('处理第%d类样本...', i);
        tic;
        
        every_data = data(1+120*(i-1):120*i, :);
        class_features = zeros(120, 14);  % 14个特征
        
        % 对每个样本进行VMD分解和特征提取
        for j = 1:size(every_data, 1)
            signal = every_data(j, :);
            
            % VMD分解
            [u, ~, ~] = VMD(signal, global_alpha, 0, global_k, 0, 1, 1e-6);
            
            % 使用峭度最大准则选择IMF
            kurt_vals = arrayfun(@(k) kurtosis(u(k,:)), 1:global_k);
            [~, best_imf] = max(kurt_vals);
            
            % 提取时域特征
            class_features(j, :) = extract_time_domain_features(u(best_imf, :));
        end
        
        coarse_features = [coarse_features; class_features];
        labels = [labels; ones(120, 1) * i];
        
        elapsed = toc;
        fprintf(' 完成 (耗时: %.2f秒)\n', elapsed);
    end
    
    fprintf('\n特征提取完成！\n');
    fprintf('总样本数: %d\n', size(coarse_features, 1));
    fprintf('特征维度: %d\n', size(coarse_features, 2));
    
    % 数据划分（与精确模型保持一致）
    fprintf('\n划分训练集和测试集...\n');
    bv = 120;   % 每种状态120个样本
    tn = 90;    % 前90个作为训练
    
    input_train = [];
    output_train = [];
    input_test = [];
    output_test = [];
    
    for i = 1:10
        input_train = [input_train; coarse_features(1 + bv * (i - 1):bv * (i - 1) + tn, :)];
        output_train = [output_train; labels(1 + bv * (i - 1):bv * (i - 1) + tn, :)];
        input_test = [input_test; coarse_features(bv * (i - 1) + tn + 1:i * bv, :)];
        output_test = [output_test; labels(bv * (i - 1) + tn + 1:i * bv, :)];
    end
    
    fprintf('训练集样本数: %d\n', size(input_train, 1));
    fprintf('测试集样本数: %d\n', size(input_test, 1));
    
    % 数据归一化
    fprintf('\n数据归一化...\n');
    input_train = input_train';
    input_test = input_test';
    [inputn_train, inputps] = mapminmax(input_train);
    inputn_test = mapminmax('apply', input_test, inputps);
    output_train_categorical = categorical(output_train);
    output_test_categorical = categorical(output_test);
    
    % 数据重塑
    numFeatures = size(coarse_features, 2);
    num_train = size(input_train, 2);
    num_test = size(input_test, 2);
    
    Train_xNorm = cell(num_train, 1);
    Test_xNorm = cell(num_test, 1);
    
    for i = 1:num_train
        Train_xNorm{i} = reshape(inputn_train(:, i), numFeatures, 1, 1);
    end
    
    for i = 1:num_test
        Test_xNorm{i} = reshape(inputn_test(:, i), numFeatures, 1, 1);
    end
    
    % 构建简化的CNN-LSTM网络（比精确模型更简单）
    fprintf('\n构建粗分类器网络...\n');
    numClasses = 10;
    lstm_units = 20;  % 比精确模型少
    
    layers = [ ...
        sequenceInputLayer([numFeatures, 1, 1], 'name', 'input')
        sequenceFoldingLayer('name', 'fold')
        
        convolution2dLayer([4, 1], 6, 'Stride', [1, 1], 'name', 'conv1')  % 更小的卷积核
        batchNormalizationLayer('name', 'batchnorm1')
        reluLayer('name', 'relu1')
         
        maxPooling2dLayer([2, 1], 'Stride', 2, 'Padding', 'same', 'name', 'maxpool')
        sequenceUnfoldingLayer('name', 'unfold')
        flattenLayer('name', 'flatten')
        
        lstmLayer(lstm_units, 'Outputmode', 'last', 'name', 'hidden1')  % 单向LSTM
        dropoutLayer(0.2, 'name', 'dropout_1')

        fullyConnectedLayer(numClasses, 'name', 'fullconnect')
        
        softmaxLayer('Name', 'softmax')
        classificationLayer('name', 'output')];

    lgraph = layerGraph(layers);
    lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');
    
    % 训练参数（更快的训练）
    fprintf('设置训练参数...\n');
    options = trainingOptions('adam', ...
        'MaxEpochs', 100, ...                    % 较少的轮数
        'GradientThreshold', 1, ...
        'InitialLearnRate', 0.01, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropPeriod', 50, ...
        'LearnRateDropFactor', 0.1, ...
        'L2Regularization', 0.001, ...
        'ExecutionEnvironment', 'cpu', ...
        'Verbose', 0, ...
        'ValidationData', {Test_xNorm, output_test_categorical}, ...
        'ValidationFrequency', 30);
    
    % 开始训练
    fprintf('\n开始训练粗分类器...\n');
    tic;
    coarse_classifier = trainNetwork(Train_xNorm, output_train_categorical, lgraph, options);
    training_time = toc;
    
    fprintf('粗分类器训练完成！耗时: %.2f秒\n', training_time);
    
    % 评估粗分类器
    fprintf('\n评估粗分类器性能...\n');
    pred_categorical = classify(coarse_classifier, Test_xNorm);
    pred = double(pred_categorical);
    output_test_numeric = double(output_test_categorical);
    
    accuracy = sum(output_test_numeric == pred) / length(pred);
    
    fprintf('==============================================\n');
    fprintf('粗分类器测试集准确率: %.2f%%\n', accuracy * 100);
    fprintf('==============================================\n');
    
    % 计算混淆矩阵
    confMat = confusionmat(output_test_numeric, pred);
    
    fprintf('\n各类别准确率:\n');
    for i = 1:numClasses
        idx = find(output_test_numeric == i);
        if ~isempty(idx)
            correct = sum(pred(idx) == i);
            total = length(idx);
            fprintf('  类别 %d: %.1f%% (%d/%d)\n', i, correct/total*100, correct, total);
        end
    end
    
    fprintf('\n=== 粗分类器训练完成 ===\n');
end

function features = extract_time_domain_features(signal)
% 提取时域特征（14维）
    features = zeros(1, 14);
    
    % 1. 均值
    features(1) = mean(signal);
    
    % 2. 标准差
    features(2) = std(signal);
    
    % 3. 均方根
    features(3) = sqrt(mean(signal.^2));
    
    % 4. 峰值
    features(4) = max(abs(signal));
    
    % 5. 峰峰值
    features(5) = max(signal) - min(signal);
    
    % 6. 偏度
    features(6) = skewness(signal);
    
    % 7. 峭度
    features(7) = kurtosis(signal);
    
    % 8. 波形因子
    features(8) = features(3) / mean(abs(signal));
    
    % 9. 峰值因子
    features(9) = features(4) / features(3);
    
    % 10. 脉冲因子
    features(10) = features(4) / mean(abs(signal));
    
    % 11. 裕度因子
    features(11) = features(4) / (mean(sqrt(abs(signal)))^2);
    
    % 12. 能量
    features(12) = sum(signal.^2);
    
    % 13. 方差
    features(13) = var(signal);
    
    % 14. 绝对平均值
    features(14) = mean(abs(signal));
end

