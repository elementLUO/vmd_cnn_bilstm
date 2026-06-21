%% t-SNE 特征流形降维可视化脚本 (生成图 3-9)
% 功能：提取 VMD-CNN-BiLSTM 网络倒数第二层（全连接层）的高阶特征，
%       并使用 t-SNE 算法降维至二维平面进行可视化。
% 说明：此脚本会快速训练一遍网络以获取最新特征，确保可视化结果与您的模型完全一致。

clc; clear; close all;
warning off;

try
    parallel.gpu.enableCUDAForwardCompatibility(true);
catch
end

%% 1. 数据加载与预处理
project_root = fileparts(fileparts(mfilename('fullpath')));
vmd_feat_file = fullfile(project_root, '05_Results', 'OCSSA_Result', 'smart', 'vmddata.mat');

fprintf('正在加载 VMD 特征数据...\n');
feat_struct = load(vmd_feat_file);
vmddata = feat_struct.vmddata; 

numClasses = 10;
samples_per_class = 120;
train_ratio = 0.75;
tn = round(samples_per_class * train_ratio); % 90
bv = samples_per_class;

hhh = size(vmddata, 2);
for i = 1:size(vmddata, 1)/bv
    vmddata(1+bv*(i-1):bv*i, hhh+1) = i;
end
input_data = vmddata(:, 1:hhh);
output_data = vmddata(:, end);

input_train = []; output_train = [];
input_test = []; output_test = [];
for i = 1:max(output_data)
    input_train = [input_train; input_data(1+bv*(i-1):bv*(i-1)+tn, :)];
    output_train = [output_train; output_data(1+bv*(i-1):bv*(i-1)+tn, :)];
    input_test = [input_test; input_data(bv*(i-1)+tn+1:i*bv, :)];
    output_test = [output_test; output_data(bv*(i-1)+tn+1:i*bv, :)];
end

[inputn_train, inputps] = mapminmax(input_train');
inputn_test = mapminmax('apply', input_test', inputps);

Train_xNorm = cell(size(inputn_train, 2), 1);
Test_xNorm = cell(size(inputn_test, 2), 1);
for i = 1:size(inputn_train, 2)
    Train_xNorm{i} = reshape(inputn_train(:, i), hhh, 1, 1);
end
for i = 1:size(inputn_test, 2)
    Test_xNorm{i} = reshape(inputn_test(:, i), hhh, 1, 1);
end

Train_Y = categorical(output_train);
Test_Y = categorical(output_test);

%% 2. 构建并快速训练 CNN-BiLSTM 网络
fprintf('正在快速训练 CNN-BiLSTM 网络提取高维特征 (请稍候)...\n');
numFeatures = size(Train_xNorm{1}, 1);

layers = [ ...
    sequenceInputLayer([numFeatures, 1, 1], 'name', 'input')
    sequenceFoldingLayer('name', 'fold')
    convolution2dLayer([6, 1], 8, 'Stride', [1, 1], 'name', 'conv1')
    batchNormalizationLayer('name', 'batchnorm1')
    reluLayer('name', 'relu1')
    maxPooling2dLayer([2, 1], 'Stride', 2, 'Padding', 'same', 'name', 'maxpool')
    sequenceUnfoldingLayer('name', 'unfold')
    flattenLayer('name', 'flatten')
    bilstmLayer(30, 'OutputMode', 'last', 'name', 'rnn_layer')
    dropoutLayer(0.2, 'name', 'dropout_1')
    fullyConnectedLayer(numClasses, 'name', 'fullconnect') % 提取这一层的特征
    softmaxLayer('Name', 'softmax')
    classificationLayer('name', 'output')
];

lgraph = layerGraph(layers);
lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');

options = trainingOptions('adam', ...
    'MaxEpochs', 150, ...
    'InitialLearnRate', 0.01, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropPeriod', 100, ...
    'LearnRateDropFactor', 0.01, ...
    'ExecutionEnvironment', 'gpu', ...
    'Verbose', 0, ...
    'Plots', 'none');

net = trainNetwork(Train_xNorm, Train_Y, lgraph, options);

%% 3. 提取特征并使用 t-SNE 降维
fprintf('正在使用 t-SNE 算法进行高阶特征降维...\n');
% 提取测试集在全连接层 (fullconnect) 的激活输出
% 这里输出的维度为 [num_test_samples, 10]
deep_features = activations(net, Test_xNorm, 'fullconnect');

% 如果返回是 cell，则转化为矩阵
if iscell(deep_features)
    deep_features = cell2mat(deep_features);
end
% 压缩冗余维度
deep_features = squeeze(deep_features); 
if size(deep_features, 1) == 10 && size(deep_features, 2) == 300
    deep_features = deep_features'; % 转换为 300x10
end

mu = mean(deep_features, 1);
sigma = std(deep_features, 0, 1);
deep_features = (deep_features - mu) ./ (sigma + eps);

% 设置一个固定的随机数种子，保证每次画出来的图长得一样（方便写论文）
rng(42); 

% t-SNE 降维至 2 维
tsne_features = tsne(deep_features, 'Algorithm', 'barneshut', 'NumDimensions', 2, 'Perplexity', 30);

%% 4. 绘制二维散点可视化图
figure('Name', 't-SNE 特征可视化', 'Color', 'w', 'Position', [200, 200, 1000, 600]);

% 定义 10 种类别的图例标签
class_labels = {'正常', '内圈0.007', '滚动体0.007', '外圈0.007', ...
                '内圈0.014', '滚动体0.014', '外圈0.014', ...
                '内圈0.021', '滚动体0.021', '外圈0.021'};

% 定义 10 种具有高区分度的颜色
colors = lines(10); 
% 定义不同的散点形状以进一步增加区分度
markers = {'o', 's', 'd', '^', 'v', '>', '<', 'p', 'h', '*'};

hold on;
for c = 1:numClasses
    idx = (output_test == c);
    scatter(tsne_features(idx, 1), tsne_features(idx, 2), 60, ...
        'Marker', markers{c}, ...
        'MarkerEdgeColor', 'k', ...
        'MarkerFaceColor', colors(c,:), ...
        'LineWidth', 0.5, ...
        'DisplayName', class_labels{c});
end
hold off;

grid on;
ax = gca;
ax.GridAlpha = 0.3;
ax.LineWidth = 1.2;
ax.FontSize = 12;

xlabel('t-SNE 维度 1', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('t-SNE 维度 2', 'FontSize', 14, 'FontWeight', 'bold');
title('CNN-BiLSTM 高层特征的 t-SNE 可视化', 'FontSize', 15, 'FontWeight', 'bold');
legend('Location', 'eastoutside', 'FontSize', 11, 'NumColumns', 1);

fprintf('图 3-9: t-SNE 特征可视化图表已生成完毕！\n');
