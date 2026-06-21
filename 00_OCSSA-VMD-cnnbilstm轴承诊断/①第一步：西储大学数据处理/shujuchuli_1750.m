clc;
clear;
addpath(genpath(pwd));

fprintf('=== 开始1750转速数据处理 ===\n');

% 设置数据文件路径
data_path = fullfile('GZZD数据', '12k Drive End Bearing Fault Data');
normal_path = fullfile('GZZD数据', 'Normal Baseline Data');

fprintf('数据路径设置:\n');
fprintf('  故障数据路径: %s\n', data_path);
fprintf('  正常数据路径: %s\n', normal_path);

try
    % DE是驱动端数据 FE是风扇端数据 BA是加速度数据 选择其中一个就行
    fprintf('\n正在加载数据文件...\n');
    
    % 检查并加载正常数据
    normal_file = fullfile(normal_path, '97.mat');
    if exist(normal_file, 'file')
        fprintf('  ✓ 加载正常数据: 97.mat\n');
        load(normal_file);
    else
        error('正常数据文件不存在: %s', normal_file);
    end
    
    % 检查并加载故障数据
    fault_files = {'107.mat', '120.mat', '132.mat', '171.mat', '187.mat', '199.mat', '211.mat', '224.mat', '236.mat'};
    fault_names = {'内圈0.007', '滚动体0.007', '外圈0.007', '内圈0.014', '滚动体0.014', '外圈0.014', '内圈0.021', '滚动体0.021', '外圈0.021'};
    
    for i = 1:length(fault_files)
        fault_file = fullfile(data_path, fault_files{i});
        if exist(fault_file, 'file')
            fprintf('  ✓ 加载故障数据: %s (%s)\n', fault_files{i}, fault_names{i});
            load(fault_file);
        else
            error('故障数据文件不存在: %s', fault_file);
        end
    end
    
    fprintf('数据加载完成！\n\n');
    
    % 检查变量是否存在
    fprintf('检查数据变量...\n');
    required_vars = {'X097_DE_time', 'X107_DE_time', 'X120_DE_time', 'X132_DE_time', 'X171_DE_time', 'X187_DE_time', 'X199_DE_time', 'X211_DE_time', 'X224_DE_time', 'X236_DE_time'};
    
    for i = 1:length(required_vars)
        if exist(required_vars{i}, 'var')
            var_size = size(eval(required_vars{i}));
            fprintf('  ✓ %s: %s\n', required_vars{i}, mat2str(var_size));
        else
            error('缺少必需变量: %s', required_vars{i});
        end
    end
    
    % 数据处理参数
    w = 1000;  % 滑动窗口大小
    s = 2048;  % 每个样本长度
    m = 10;    % 先用少量样本测试
    
    fprintf('\n数据处理参数:\n');
    fprintf('  滑动窗口大小: %d\n', w);
    fprintf('  样本长度: %d\n', s);
    fprintf('  每类样本数: %d (测试用)\n', m);
    
    % 检查数据长度是否足够
    required_length = w*(m-1) + s;
    fprintf('  需要的最小数据长度: %d\n', required_length);
    
    % 开始数据处理
    fprintf('\n开始数据预处理...\n');
    
    % 处理正常状态数据
    fprintf('  处理正常状态数据...\n');
    if length(X097_DE_time) >= required_length
        D0 = [];
        for i = 1:m
            D0 = [D0, X097_DE_time(1+w*(i-1):w*(i-1)+s)];
        end
        D0 = D0';
        fprintf('    ✓ 正常数据处理完成: %d个样本\n', size(D0, 1));
    else
        error('正常数据长度不足: %d < %d', length(X097_DE_time), required_length);
    end
    
    % 处理故障状态数据
    fprintf('  处理故障状态数据...\n');
    all_data = D0;
    
    data_vars = {X107_DE_time, X120_DE_time, X132_DE_time, X171_DE_time, X187_DE_time, X199_DE_time, X211_DE_time, X224_DE_time, X236_DE_time};
    
    for j = 1:length(data_vars)
        current_data = data_vars{j};
        if length(current_data) >= required_length
            D_temp = [];
            for i = 1:m
                D_temp = [D_temp, current_data(1+w*(i-1):w*(i-1)+s)];
            end
            D_temp = D_temp';
            all_data = [all_data; D_temp];
            fprintf('    ✓ %s处理完成: %d个样本\n', fault_names{j}, size(D_temp, 1));
        else
            fprintf('    ⚠ %s数据长度不足，跳过\n', fault_names{j});
        end
    end
    
    data = all_data;
    
    % 显示统计信息
    fprintf('\n数据预处理完成！\n');
    fprintf('  总样本数: %d\n', size(data, 1));
    fprintf('  样本长度: %d\n', size(data, 2));
    fprintf('  数据维度: %d × %d\n', size(data, 1), size(data, 2));
    
    % 保存数据
    fprintf('\n保存数据...\n');
    save('data_total_1750.mat', 'data');
    fprintf('  ✓ 数据已保存至: data_total_1750.mat\n');
    
catch ME
    fprintf('\n✗ 错误发生: %s\n', ME.message);
    if ~isempty(ME.stack)
        fprintf('  错误位置: %s (第%d行)\n', ME.stack(1).name, ME.stack(1).line);
    end
    rethrow(ME);
end

rmpath(genpath(pwd));
fprintf('\n=== 1750转速数据处理完成 ===\n');