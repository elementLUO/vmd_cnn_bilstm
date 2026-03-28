function diagnosis_result = perform_diagnosis(test_type, trained_model, vmd_features)
% 故障诊断模块
%
% 输入参数:
%   test_type - 测试数据类型 (支持10个类别或兼容旧的4个类别)
%   trained_model - 训练好的模型
%   vmd_features - VMD特征数据
%
% 输出参数:
%   diagnosis_result - 诊断结果结构体

    fprintf('=== 开始故障诊断 ===\n');
    fprintf('测试数据类型: %s\n', test_type);
    
    % 10类映射（与训练数据一致）
    type_map = containers.Map({'正常', '内圈0.007', '滚动体0.007', '外圈0.007', ...
                              '内圈0.014', '滚动体0.014', '外圈0.014', ...
                              '内圈0.021', '滚动体0.021', '外圈0.021'}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    
    % 兼容旧的4类名称
    if ~isKey(type_map, test_type)
        old_type_map = containers.Map({'正常', '内圈故障', '滚动体故障', '外圈故障'}, {1, 2, 3, 4});
        if isKey(old_type_map, test_type)
            true_class = old_type_map(test_type);
            fprintf('使用兼容模式：%s -> 类别%d\n', test_type, true_class);
        else
            error('未知的测试数据类型: %s', test_type);
        end
    else
        true_class = type_map(test_type);
    end
    
    % 从对应类别中随机选择一个样本进行诊断
    class_indices = find(vmd_features(:, end) == true_class);
    
    if isempty(class_indices)
        error('未找到类别 %d (%s) 的测试样本', true_class, test_type);
    end
    
    % 随机选择一个样本
    test_idx = class_indices(randi(length(class_indices)));
    test_sample = vmd_features(test_idx, 1:end-1);
    
    fprintf('选择样本索引: %d\n', test_idx);
    fprintf('样本特征维度: %d\n', length(test_sample));
    
    % 数据预处理 - 与训练时保持一致
    % 归一化处理
    test_sample_normalized = mapminmax('apply', test_sample', struct('xmin', 0, 'xmax', 1, 'ymin', -1, 'ymax', 1));
    
    % 重塑为网络输入格式
    numFeatures = length(test_sample);
    test_input = {reshape(test_sample_normalized, numFeatures, 1, 1)};
    
    % 使用训练好的模型进行预测
    fprintf('进行模型预测...\n');
    [pred_categorical, scores] = classify(trained_model, test_input);
    
    % 获取预测结果
    pred_class_idx = double(pred_categorical);
    
    % 获取所有类别的概率分数（更新为10个类别）
    if size(scores, 2) >= 10
        probabilities = scores(1:10);  % 取前10个类别的概率
    else
        % 如果概率数量不足，补充为10个
        probabilities = [scores, zeros(1, 10 - length(scores))];
    end
    
    % 确保概率和为1
    probabilities = probabilities / sum(probabilities);
    
    % 10个故障类别映射（与训练数据一致）
    class_names = {'正常', '内圈0.007', '滚动体0.007', '外圈0.007', ...
                  '内圈0.014', '滚动体0.014', '外圈0.014', ...
                  '内圈0.021', '滚动体0.021', '外圈0.021'};
    
    % 确定预测的类别名称
    if pred_class_idx >= 1 && pred_class_idx <= length(class_names)
        predicted_class_name = class_names{pred_class_idx};
        confidence = probabilities(pred_class_idx);
    else
        predicted_class_name = sprintf('未知类别_%d', pred_class_idx);
        confidence = max(probabilities);
    end
    
    % 构建诊断结果
    diagnosis_result = struct();
    diagnosis_result.test_type = test_type;
    diagnosis_result.true_class = true_class;
    diagnosis_result.predicted_class = predicted_class_name;
    diagnosis_result.predicted_class_idx = pred_class_idx;
    diagnosis_result.confidence = confidence;
    diagnosis_result.probabilities = probabilities;
    diagnosis_result.test_sample = test_sample;
    diagnosis_result.test_sample_idx = test_idx;
    diagnosis_result.scores = scores;
    
    % 判断诊断是否正确
    diagnosis_result.is_correct = (pred_class_idx == true_class);
    
    fprintf('诊断完成！\n');
    fprintf('真实类别: %s (标签: %d)\n', test_type, true_class);
    fprintf('预测类别: %s (标签: %d)\n', predicted_class_name, pred_class_idx);
    fprintf('置信度: %.2f%%\n', confidence * 100);
    fprintf('诊断结果: %s\n', diagnosis_result.is_correct ? '正确' : '错误');
    
    % 显示各类别概率
    fprintf('\n各类别概率分布:\n');
    for i = 1:length(class_names)
        fprintf('  %s: %.3f\n', class_names{i}, probabilities(i));
    end
    
    fprintf('=== 故障诊断完成 ===\n');
end