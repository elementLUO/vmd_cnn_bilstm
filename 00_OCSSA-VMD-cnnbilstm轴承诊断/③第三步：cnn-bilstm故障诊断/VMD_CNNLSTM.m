%% 初始化
clear
close all
clc
warning off
try
    parallel.gpu.enableCUDAForwardCompatibility(true);
catch
end
% 数据读取
addpath(genpath(pwd));
load vmddata.mat  % 加载处理得到的特征数据
data = vmddata;
% 参数设置
bv = 120;    % 每个状态样本数120个
% 加标签值
hhh = size(data,2);
for i=1:size(data,1)/bv
    data(1+bv*(i-1):bv*i,hhh+1)=i;
end
input=data(:,1:hhh);
output =data(:,end);

jg = bv;   % 间隔
tn = 90;    % 选前tn个样本作为训练集
input_train = []; output_train = [];
input_test = []; output_test = [];
for i = 1:max(data(:,end))
    input_train=[input_train;input(1+jg*(i-1):jg*(i-1)+tn,:)];
    output_train=[output_train;output(1+jg*(i-1):jg*(i-1)+tn,:)];
    input_test=[input_test;input(jg*(i-1)+tn+1:i*jg,:)];
    output_test=[output_test;output(jg*(i-1)+tn+1:i*jg,:)];
end
input_train = input_train';
input_test = input_test';
% 归一化
[inputn_train,inputps]=mapminmax(input_train);
[inputn_test,inputtestps]=mapminmax('apply',input_test,inputps); 
output_train = categorical(output_train);
output_test =  categorical(output_test);

for i = 1:size(input_train,2)
    Train_xNorm{i,:} = reshape(inputn_train(:,i),hhh,1,1);
end

for i = 1:size(input_test,2)
    Test_xNorm{i,:} = reshape(inputn_test(:,i),hhh,1,1);
end

numFeatures = size(input,2);
numHiddens = 120;
numClasses = 10;

layers0 = [ ...
    
    sequenceInputLayer([numFeatures,1,1],'name','input')   % 输入层
    sequenceFoldingLayer('name','fold')         % 序列折叠层
    
    convolution2dLayer([6,1],8,'Stride',[1,1],'name','conv1')  % 卷积层
    batchNormalizationLayer('name','batchnorm1')  % BN层
    reluLayer('name','relu1')       % ReLU层
     
    maxPooling2dLayer([2,1],'Stride',2,'Padding','same','name','maxpool')   % 池化层
    sequenceUnfoldingLayer('name','unfold')       % 序列展开层
    flattenLayer('name','flatten')
    
    lstmLayer(30,'Outputmode','last','name','hidden1') 
    dropoutLayer(0.2,'name','dropout_1')        % Dropout层

    fullyConnectedLayer(numClasses,'name','fullconnect')   % 全连接层
    
    softmaxLayer('Name','softmax')
    classificationLayer('name','output')];

lgraph0 = layerGraph(layers0);
lgraph0 = connectLayers(lgraph0,'fold/miniBatchSize','unfold/miniBatchSize');


%% Set the hyper parameters for unet training
options0 = trainingOptions('adam', ...                 % 优化算法Adam
    'MaxEpochs', 150, ...                            % 最大训练轮数
    'GradientThreshold', 1, ...                       % 梯度阈值
    'InitialLearnRate', 0.001, ...         % 初始学习率
    'LearnRateSchedule', 'piecewise', ...             % 学习率调度
    'LearnRateDropPeriod',100, ...                   % 训练100轮后开始降低学习率
    'LearnRateDropFactor',0.01, ...                    % 学习率降低因子
    'L2Regularization', 0.001, ...         % L2正则化参数
    'ExecutionEnvironment', 'gpu',...                 % 训练环境
    'Verbose', 1, ...                                 % 显示训练过程
    'Plots', 'none');                    % 不显示绘图
% % start training
t0 = tic;  % 开始计时
net = trainNetwork(Train_xNorm,output_train, lgraph0,options0 );
training_time = toc(t0); % 记录时间

%% Accuracy assessment
pred_categorical = classify(net, Test_xNorm);
pred = double(pred_categorical);
output_test_numeric = double(output_test);
accuracy=sum(output_test_numeric==pred)/length(pred);   % 计算准确率

%% 保存消融实验结果
if ~exist('training_time', 'var'), training_time = toc(t0); end

% 强制生成10×10混淆矩阵
if ~exist('confMat', 'var')
    confMat = confusionmat(output_test_numeric, pred, 'Order', 1:numClasses);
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

save_path = 'E:\(故障诊断)VMD-CNN-LSTM在滚动轴承故障诊断\05_Results\xiaorong\result_VMD_CNNLSTM.mat';
if ~exist(fileparts(save_path), 'dir'), mkdir(fileparts(save_path)); end
save(save_path, 'accuracy', 'f1_score', 'confMat', 'precision', 'recall', 'training_time');
fprintf('消融实验数据已保存至: %s\n', save_path);

% 绘图
% 混淆矩阵
figure
confusionchart(output_test_numeric, pred);
title(['VMD-CNN-LSTM测试集准确率 = ',num2str(accuracy*100),' %'])
% 散点图
figure
scatter(1:length(pred),pred,'r^')
hold on
scatter(1:length(pred),output_test_numeric,'b*')
legend('预测值','真实值','NorthWest')
title(['VMD-CNN-lstm的测试集准确率 = ',num2str(accuracy*100),' %'])
xlabel('样本编号')
ylabel('类别')
box on
set(gca,'fontsize',12)
