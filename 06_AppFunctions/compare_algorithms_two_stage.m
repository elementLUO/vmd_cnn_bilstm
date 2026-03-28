function results = compare_algorithms_two_stage()
% 对比不同算法在两阶段诊断中的性能
% 
% 输出：
%   results - 包含各算法性能指标的结构体
%
% 使用方法：
%   results = compare_algorithms_two_stage();

    fprintf('=== 两阶段诊断算法对比实验 ===\n\n');
    
    % 算法列表
    algorithms = {'OCSSA', 'GWO', 'SSA'};
    
    % 初始化结果结构
    results = struct();
    for i = 1:length(algorithms)
        algo = algorithms{i};
        results.(algo) = struct();
        results.(algo).coarse_accuracy = 0;
        results.(algo).top3_hit_rate = 0;
        results.(algo).final_accuracy = 0;
        results.(algo).avg_time = 0;
        results.(algo).confusion_matrix = [];
    end
    
    % 查找项目根目录
    script_dir = fileparts(mfilename('fullpath'));
    project_root = fileparts(script_dir);
    
    % 加载测试数据
    fprintf('步骤1: 加载测试数据...\n');
    data_file = fullfile(project_root, '01_Data', 'data_total_1797.mat');
    if ~exist(data_file, 'file')
        error('未找到数据文件: %s', data_file);
    end
    
    data_struct = load(data_file);
    data = data_struct.data;
    
    % 准备测试集（每类后30个样本）
    num_classes = 10;
    samples_per_class = 30;
    total_samples = num_classes * samples_per_class;
    
    % 预分配数组
    test_data = zeros(total_samples, size(data, 2));
    test_labels = zeros(total_samples, 1);
    
    for i = 1:num_classes
        start_idx = (i-1) * samples_per_class + 1;
        end_idx = i * samples_per_class;
        test_data(start_idx:end_idx, :) = data(91+120*(i-1):120*i, :);
        test_labels(start_idx:end_idx) = i;
    end
    
    fprintf('  ✓ 测试集: %d个样本\n', size(test_data, 1));
    
    % 对每个算法进行测试
    for algo_idx = 1:length(algorithms)
        algo = algorithms{algo_idx};
        fprintf('\n步骤%d: 测试 %s 算法...\n', algo_idx+1, algo);
        
        % 加载该算法的结果
        result_dir = fullfile(project_root, '05_Results', [algo, '_Result'], 'smart');
        
        % 检查必要文件
        vmd_file = fullfile(result_dir, 'vmddata.mat');
        param_file = fullfile(result_dir, 'zuijiazhi.mat');
        coarse_file = fullfile(result_dir, 'coarse_classifier.mat');
        
        if ~exist(vmd_file, 'file')
            fprintf('  ✗ 未找到 vmddata.mat，跳过 %s\n', algo);
            continue;
        end
        
        if ~exist(param_file, 'file')
            fprintf('  ✗ 未找到 zuijiazhi.mat，跳过 %s\n', algo);
            continue;
        end
        
        if ~exist(coarse_file, 'file')
            fprintf('  ⚠ 未找到粗分类器，需要先训练\n');
            fprintf('  请运行: train_coarse_classifier_standalone()\n');
            fprintf('  并选择目录: %s\n', result_dir);
            continue;
        end
        
        % 加载模型和参数
        fprintf('  加载模型和参数...\n');
        coarse_struct = load(coarse_file);
        coarse_classifier = coarse_struct.coarse_classifier;
        inputps = coarse_struct.inputps;
        
        param_struct = load(param_file);
        vmd_params = param_struct.zuijiazhi;
        
        % 检查是否有训练好的精确模型
        fine_model_file = fullfile(result_dir, 'fine_model.mat');
        
        if ~exist(fine_model_file, 'file')
            fprintf('  ⚠ 未找到精确模型: fine_model.mat\n');
            fprintf('  请在GUI中训练并保存模型：\n');
            fprintf('    1. 加载特征: %s\n', result_dir);
            fprintf('    2. 训练模型\n');
            fprintf('    3. 在训练完成后，在命令行运行：\n');
            fprintf('       save(''%s'', ''trained_model'', ''training_info'');\n', fine_model_file);
            continue;
        end
        
        fprintf('  加载精确模型...\n');
        model_struct = load(fine_model_file);
        fine_model = model_struct.trained_model;
        
        fprintf('  ✓ %s 准备完成\n', algo);
        
        % 运行测试集诊断
        fprintf('  开始测试（300个样本）...\n');
        
        correct_coarse = 0;  % 粗分类正确数
        top3_hits = 0;       % TOP-3命中数
        correct_final = 0;   % 最终诊断正确数
        total_time = 0;      % 总诊断时间
        
        predictions = zeros(300, 1);
        
        for sample_idx = 1:size(test_data, 1)
            if mod(sample_idx, 50) == 0
                fprintf('    进度: %d/300\n', sample_idx);
            end
            
            test_signal = test_data(sample_idx, :)';
            true_label = test_labels(sample_idx);
            
            % 计时开始
            tic;
            
            try
                % 调用两阶段诊断（添加超时保护）
                diagnosis_result = TwoStageDiagnosisModule(test_signal, ...
                    coarse_classifier, fine_model, vmd_params, inputps, ...
                    sprintf('测试样本%d', sample_idx));
                
                % 计时结束
                elapsed = toc;
                
                % 检查是否超时（单个样本超过30秒视为异常）
                if elapsed > 30
                    fprintf('    ⚠ 样本%d诊断耗时过长: %.2f秒\n', sample_idx, elapsed);
                end
                
                total_time = total_time + elapsed;
                
                % 记录预测结果
                predictions(sample_idx) = diagnosis_result.predicted_class_idx;
                
                % 统计粗分类准确率（假设粗分类TOP-1）
                if diagnosis_result.coarse_top_k(1) == true_label
                    correct_coarse = correct_coarse + 1;
                end
                
                % 统计TOP-3命中率
                if any(diagnosis_result.coarse_top_k == true_label)
                    top3_hits = top3_hits + 1;
                end
                
                % 统计最终准确率
                if diagnosis_result.predicted_class_idx == true_label
                    correct_final = correct_final + 1;
                end
                
            catch ME
                fprintf('    ✗ 样本%d诊断失败: %s\n', sample_idx, ME.message);
                fprintf('      错误位置: %s (第%d行)\n', ME.stack(1).name, ME.stack(1).line);
                elapsed = toc;
                total_time = total_time + elapsed;
            end
        end
        
        % 计算指标
        results.(algo).coarse_accuracy = correct_coarse / 300 * 100;
        results.(algo).top3_hit_rate = top3_hits / 300 * 100;
        results.(algo).final_accuracy = correct_final / 300 * 100;
        results.(algo).avg_time = total_time / 300;
        
        % 计算混淆矩阵
        results.(algo).confusion_matrix = confusionmat(test_labels, predictions);
        
        fprintf('  ✓ %s 测试完成\n', algo);
        fprintf('    粗分类准确率: %.2f%%\n', results.(algo).coarse_accuracy);
        fprintf('    TOP-3命中率: %.2f%%\n', results.(algo).top3_hit_rate);
        fprintf('    最终准确率: %.2f%%\n', results.(algo).final_accuracy);
        fprintf('    平均诊断时间: %.3f秒\n', results.(algo).avg_time);
    end
    
    % 生成对比表格
    fprintf('\n=== 实验结果对比 ===\n\n');
    fprintf('%-15s | %-12s | %-12s | %-12s | %-12s\n', ...
        '方法', '粗分类准确率', 'TOP-3命中率', '最终准确率', '平均诊断时间');
    fprintf('%s\n', repmat('-', 1, 80));
    
    for i = 1:length(algorithms)
        algo = algorithms{i};
        if results.(algo).final_accuracy > 0
            fprintf('%-15s | %10.2f%% | %10.2f%% | %10.2f%% | %10.3f秒\n', ...
                [algo, '-两阶段'], ...
                results.(algo).coarse_accuracy, ...
                results.(algo).top3_hit_rate, ...
                results.(algo).final_accuracy, ...
                results.(algo).avg_time);
        end
    end
    
    % 保存结果
    save_file = fullfile(project_root, '05_Results', 'algorithm_comparison_results.mat');
    save(save_file, 'results');
    fprintf('\n结果已保存至: %s\n', save_file);
    
    % 绘制对比图
    plot_comparison_results(results, algorithms, project_root);
end


function plot_comparison_results(results, algorithms, project_root)
% 绘制对比结果图表
    
    fprintf('\n绘制对比图表...\n');
    
    % 提取数据
    valid_algos = cell(1, length(algorithms));
    coarse_acc = zeros(1, length(algorithms));
    top3_rate = zeros(1, length(algorithms));
    final_acc = zeros(1, length(algorithms));
    avg_time = zeros(1, length(algorithms));
    
    valid_count = 0;
    for i = 1:length(algorithms)
        algo = algorithms{i};
        if results.(algo).final_accuracy > 0
            valid_count = valid_count + 1;
            valid_algos{valid_count} = algo;
            coarse_acc(valid_count) = results.(algo).coarse_accuracy;
            top3_rate(valid_count) = results.(algo).top3_hit_rate;
            final_acc(valid_count) = results.(algo).final_accuracy;
            avg_time(valid_count) = results.(algo).avg_time;
        end
    end
    
    % 截取有效数据
    valid_algos = valid_algos(1:valid_count);
    coarse_acc = coarse_acc(1:valid_count);
    top3_rate = top3_rate(1:valid_count);
    final_acc = final_acc(1:valid_count);
    avg_time = avg_time(1:valid_count);
    
    if isempty(valid_algos)
        fprintf('没有有效的结果数据，跳过绘图\n');
        return;
    end
    
    % 创建图形
    fig = figure('Position', [100, 100, 1200, 800]);
    
    % 子图1：准确率对比
    subplot(2, 2, 1);
    x = 1:length(valid_algos);
    bar_data = [coarse_acc; top3_rate; final_acc]';
    bar(x, bar_data);
    set(gca, 'XTickLabel', valid_algos);
    ylabel('准确率 (%)');
    title('准确率对比');
    legend('粗分类准确率', 'TOP-3命中率', '最终准确率', 'Location', 'best');
    grid on;
    
    % 子图2：最终准确率柱状图
    subplot(2, 2, 2);
    bar(x, final_acc);
    set(gca, 'XTickLabel', valid_algos);
    ylabel('准确率 (%)');
    title('最终准确率对比');
    ylim([min(final_acc)-5, 100]);
    grid on;
    
    % 在柱子上显示数值
    for i = 1:length(final_acc)
        text(i, final_acc(i)+1, sprintf('%.2f%%', final_acc(i)), ...
            'HorizontalAlignment', 'center', 'FontWeight', 'bold');
    end
    
    % 子图3：诊断时间对比
    subplot(2, 2, 3);
    bar(x, avg_time);
    set(gca, 'XTickLabel', valid_algos);
    ylabel('时间 (秒)');
    title('平均诊断时间对比');
    grid on;
    
    % 子图4：混淆矩阵（只显示第一个算法）
    if ~isempty(valid_algos)
        subplot(2, 2, 4);
        first_algo = valid_algos{1};
        confMat = results.(first_algo).confusion_matrix;
        imagesc(confMat);
        colormap(jet);
        colorbar;
        title(sprintf('%s 混淆矩阵', first_algo));
        xlabel('预测类别');
        ylabel('真实类别');
        
        % 在格子中显示数值
        [rows, cols] = size(confMat);
        for i = 1:rows
            for j = 1:cols
                text(j, i, num2str(confMat(i,j)), ...
                    'HorizontalAlignment', 'center', ...
                    'Color', 'white', 'FontWeight', 'bold');
            end
        end
    end
    
    % 保存图形
    save_path = fullfile(project_root, '05_Results', 'algorithm_comparison.png');
    saveas(fig, save_path);
    fprintf('对比图已保存至: %s\n', save_path);
end
