function diagnosis_result = TwoStageDiagnosisModule(test_signal, coarse_classifier, fine_model, vmd_params, inputps, test_file_name, coarse_inputps)
% 两阶段诊断模块 - 工业应用推荐方案
%
% 输入参数:
%   test_signal - 测试信号（原始振动信号）
%   coarse_classifier - 粗分类器（使用统一参数训练，14维特征）
%   fine_model - 精确诊断模型（CNN-BiLSTM，使用优化参数训练）
%   vmd_params - 各类别的优化VMD参数 [alpha, K, best_imf_idx] (10×3矩阵)
%   inputps - 精确模型的归一化参数
%   test_file_name - 测试文件名（可选）
%   coarse_inputps - 粗分类器的归一化参数（可选，14维）

    fprintf('=== 两阶段诊断开始 ===\n');
    
    % 处理可选参数
    if nargin < 6
        test_file_name = '未知文件';
    end
    if nargin < 7
        coarse_inputps = [];
    end
    
    % 保存原始信号用于可视化
    original_signal = test_signal(:);
    
    % 信号预处理：确保信号长度为1797（与训练数据一致）
    target_length = 1797;
    original_length = length(test_signal);
    
    fprintf('[信号预处理] 原始长度: %d, 目标长度: %d\n', original_length, target_length);
    
    if original_length > target_length
        % 截取中间部分
        start_idx = floor((original_length - target_length) / 2) + 1;
        test_signal = test_signal(start_idx:start_idx+target_length-1);
        fprintf('[信号预处理] 截取信号: [%d:%d]\n', start_idx, start_idx+target_length-1);
    elseif original_length < target_length
        % 重复填充
        repeat_times = ceil(target_length / original_length);
        test_signal = repmat(test_signal, repeat_times, 1);
        test_signal = test_signal(1:target_length);
        fprintf('[信号预处理] 重复填充至目标长度\n');
    else
        fprintf('[信号预处理] 长度匹配，无需处理\n');
    end
    
    % 确保是列向量
    test_signal = test_signal(:);
    
    % 10个故障类别名称
    class_names = {'正常', '内圈0.007', '滚动体0.007', '外圈0.007', ...
                  '内圈0.014', '滚动体0.014', '外圈0.014', ...
                  '内圈0.021', '滚动体0.021', '外圈0.021'};
    
    % ========== 阶段1：粗分类（使用统一参数） ==========
    fprintf('\n【阶段1】粗分类（使用统一参数）...\n');
    global_alpha = 2000;  % 统一的惩罚因子
    global_k = 5;         % 统一的模态数
    
    % VMD分解
    [u, ~, ~] = VMD(test_signal, global_alpha, 0, global_k, 0, 1, 1e-6);
    
    % 使用峭度最大准则选择IMF
    kurt_vals = arrayfun(@(k) kurtosis(u(k,:)), 1:global_k);
    [~, best_imf] = max(kurt_vals);
    
    fprintf('  统一参数: α=%d, K=%d, 选择IMF%d (峭度=%.2f)\n', ...
        global_alpha, global_k, best_imf, kurt_vals(best_imf));
    
    % 提取时域特征
    coarse_features = extract_time_domain_features(u(best_imf, :));
    fprintf('[调试] 粗分类特征维度: %d\n', length(coarse_features));
    
    % 检查归一化参数维度
    if ~isempty(coarse_inputps) && isfield(coarse_inputps, 'xmax') && length(coarse_inputps.xmax) == length(coarse_features)
        coarse_features_norm = mapminmax('apply', coarse_features', coarse_inputps);
    elseif isfield(inputps, 'xmax') && length(inputps.xmax) == length(coarse_features)
        coarse_features_norm = mapminmax('apply', coarse_features', inputps);
    else
        % 使用简单的归一化
        coarse_features_norm = (coarse_features - min(coarse_features)) / (max(coarse_features) - min(coarse_features) + eps);
        coarse_features_norm = coarse_features_norm * 2 - 1;
    end
    
    coarse_input = {reshape(coarse_features_norm, length(coarse_features_norm), 1, 1)};
    [~, coarse_scores] = classify(coarse_classifier, coarse_input);
    
    % 获取Top-3候选类别（动态调整）
    max_prob = max(coarse_scores);
    if max_prob > 0.8
        top_k = 1;  % 高置信度，只检查Top-1
        fprintf('  粗分类置信度高(%.2f%%)，只检查Top-1候选\n', max_prob*100);
    elseif max_prob < 0.5
        top_k = 5;  % 低置信度，检查Top-5
        fprintf('  粗分类置信度低(%.2f%%)，检查Top-5候选\n', max_prob*100);
    else
        top_k = 3;  % 中等置信度，检查Top-3
        fprintf('  粗分类置信度中等(%.2f%%)，检查Top-3候选\n', max_prob*100);
    end
    
    [sorted_probs, sorted_indices] = sort(coarse_scores, 'descend');
    top_candidates = sorted_indices(1:top_k);
    top_probs = sorted_probs(1:top_k);
    
    fprintf('  粗分类Top-%d候选:\n', top_k);
    for i = 1:top_k
        fprintf('    %d. %s (概率: %.2f%%)\n', i, class_names{top_candidates(i)}, top_probs(i)*100);
    end
    
    % ========== 阶段2：精确诊断（使用类别特定参数） ==========
    fprintf('\n【阶段2】精确诊断（使用优化参数）...\n');
    fine_predictions = zeros(top_k, 10);
    
    for i = 1:top_k
        class_idx = top_candidates(i);
        alpha = vmd_params(class_idx, 1);
        k = vmd_params(class_idx, 2);
        best_imf_idx = vmd_params(class_idx, 3);
        
        fprintf('  候选%d - %s:\n', i, class_names{class_idx});
        fprintf('    优化参数: α=%d, K=%d, IMF%d\n', alpha, k, best_imf_idx);
        
        % 使用该候选类别的优化参数进行VMD分解
        [u_fine, ~, ~] = VMD(test_signal, alpha, 0, k, 0, 1, 1e-6);
        xdata = u_fine(best_imf_idx, :);
        
        % 从模型输入层自动检测期望特征维度
        try
            input_layer = fine_model.Layers(1);
            model_input_dim = input_layer.InputSize(1);
        catch
            model_input_dim = 9;  % 默认9维
        end
        
        % 提取9维时域特征，再按模型期望截取
        fine_features_9d = extract_time_domain_features_9d(xdata);
        fine_features = fine_features_9d(1:model_input_dim);
        fprintf('[调试] 精确诊断特征维度: %d (模型期望: %d)\n', length(fine_features_9d), model_input_dim);
        
        % 归一化并用精确模型预测
        if isfield(inputps, 'xmax') && length(inputps.xmax) == length(fine_features)
            fprintf('[调试] 使用保存的归一化参数（维度匹配）\n');
            fine_features_norm = mapminmax('apply', fine_features', inputps);
        else
            % 使用简单归一化
            fine_features_norm = (fine_features - min(fine_features)) / (max(fine_features) - min(fine_features) + eps);
            fine_features_norm = fine_features_norm * 2 - 1;
        end
        
        test_input = {reshape(fine_features_norm, length(fine_features_norm), 1, 1)};
        [~, scores] = classify(fine_model, test_input);
        
        fine_predictions(i, :) = scores;
        fprintf('    精确诊断置信度: %.2f%%\n', scores(class_idx)*100);
    end
    
    % ========== 综合决策：加权平均 ==========
    fprintf('\n【综合决策】加权平均...\n');
    weights = top_probs / sum(top_probs);  % 归一化权重
    
    final_probs = zeros(1, 10);
    for i = 1:top_k
        final_probs = final_probs + fine_predictions(i, :) * weights(i);
        fprintf('  候选%d权重: %.3f\n', i, weights(i));
    end
    
    [confidence, pred_class] = max(final_probs);
    
    % ========== 构建诊断结果 ==========
    diagnosis_result = struct();
    diagnosis_result.predicted_class = class_names{pred_class};
    diagnosis_result.predicted_class_idx = pred_class;
    diagnosis_result.confidence = confidence;
    diagnosis_result.probabilities = final_probs;
    diagnosis_result.coarse_top_k = top_candidates;
    diagnosis_result.coarse_probs = top_probs;
    diagnosis_result.fine_predictions = fine_predictions;
    diagnosis_result.weights = weights;
    diagnosis_result.stage1_time = 0;  % 可以添加计时
    diagnosis_result.stage2_time = 0;
    
    % 添加可视化数据
    diagnosis_result.raw_signal = original_signal;
    diagnosis_result.test_file = test_file_name;
    
    % 计算频谱
    try
        Fs = 12000;  % 采样频率（西储大学数据集）
        N = length(original_signal);
        Y = fft(original_signal);
        P2 = abs(Y/N);
        P1 = P2(1:N/2+1);
        P1(2:end-1) = 2*P1(2:end-1);
        f = Fs*(0:(N/2))/N;
        
        diagnosis_result.spectrum_freq = f;
        diagnosis_result.spectrum_amp = P1;
    catch
        diagnosis_result.spectrum_freq = [];
        diagnosis_result.spectrum_amp = [];
    end
    
    % 置信度评估
    if confidence > 0.9
        diagnosis_result.confidence_level = '高';
    elseif confidence > 0.7
        diagnosis_result.confidence_level = '中';
    else
        diagnosis_result.confidence_level = '低';
    end
    
    fprintf('\n=== 两阶段诊断完成 ===\n');
    fprintf('最终诊断结果: %s\n', diagnosis_result.predicted_class);
    fprintf('置信度: %.2f%% (%s)\n', confidence * 100, diagnosis_result.confidence_level);
    fprintf('\n各类别概率分布:\n');
    for i = 1:length(class_names)
        fprintf('  %s: %.3f\n', class_names{i}, final_probs(i));
    end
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

function features = extract_time_domain_features_9d(signal)
% 提取时域特征（9维）- 与tezhengtiqu.m完全一致
    xdata = signal;
    junzhi = mean(xdata);
    fangcha = mean((xdata - junzhi).^2);
    p = max(xdata) - min(xdata);
    k = kurtosis(xdata);
    r = rms(xdata);
    c = p / r;
    v = p / mean(abs(xdata));
    s = r / mean(abs(xdata));
    ma = p / (mean(sqrt(abs(xdata)))^2);  % 裕度因子（第9维）
    features = [junzhi, fangcha, p, k, r, c, v, s, ma];
end
