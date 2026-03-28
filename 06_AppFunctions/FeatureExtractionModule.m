function [vmd_features, optimization_results] = FeatureExtractionModule(max_iter, pop_size, fitness_func, algorithm_name)
% 特征提取模块 - 支持多算法 (OCSSA, SSA, GWO)
% 
% 输入参数:
%   max_iter - 最大迭代次数
%   pop_size - 种群规模
%   fitness_func - 适应度函数名称
%   algorithm_name - 算法名称 ('OCSSA', 'SSA', 'GWO')

    if nargin < 4
        algorithm_name = 'OCSSA'; % 默认算法
    end

    fprintf('=== 开始 %s-VMD特征提取 ===\n', algorithm_name);
    
    % 检查数据文件 - 使用多路径尝试策略
    script_dir = fileparts(mfilename('fullpath'));
    
    % 尝试多个可能的路径
    possible_roots = {
        fileparts(script_dir);  % 向上一级
        fileparts(fileparts(script_dir));  % 向上两级
        pwd  % 当前工作目录
    };
    
    data_file = '';
    project_root = '';
    
    for i = 1:length(possible_roots)
        test_file = fullfile(possible_roots{i}, '01_Data', 'data_total_1797.mat');
        if exist(test_file, 'file')
            data_file = test_file;
            project_root = possible_roots{i};
            break;
        end
    end
    
    if isempty(data_file) || ~exist(data_file, 'file')
        error('数据文件不存在\n已尝试以下路径:\n%s\n%s\n%s\n请确保 data_total_1797.mat 文件位于 01_Data 文件夹中', ...
            fullfile(possible_roots{1}, '01_Data', 'data_total_1797.mat'), ...
            fullfile(possible_roots{2}, '01_Data', 'data_total_1797.mat'), ...
            fullfile(possible_roots{3}, '01_Data', 'data_total_1797.mat'));
    end
    
    % 加载数据
    fprintf('加载数据: %s\n', data_file);
    data_struct = load(data_file);
    data = data_struct.data;
    fprintf('数据加载完成！维度：%d × %d\n', size(data, 1), size(data, 2));
    
    % 设置适应度函数
    fitness_map = containers.Map({'包络熵', '样本熵', '信息熵', '排列熵', '复合熵'}, {1, 2, 3, 4, 5});
    
    if ~isKey(fitness_map, fitness_func)
        fprintf('警告：未知的适应度函数 %s，使用默认的复合熵\n', fitness_func);
        fitness_func = '复合熵';
    end
    
    xz = fitness_map(fitness_func);
    fobj_functions = {@EnvelopeEntropyCost, @SampleEntropyCost, @infoEntropyCost, @PermutationEntropyCost, @compositeEntropyCost};
    fobj = fobj_functions{xz};
    
    fprintf('使用适应度函数: %s\n', fitness_func);
    
    % 优化参数设置
    D = 2;                    % 优化变量数目
    lb = [100, 3];           % 下限值，分别是alpha,k
    ub = [2500, 10];         % 上限值
    T = max_iter;            % 最大迭代数目
    N = pop_size;            % 种群规模
    
    % 切换工作目录到项目根目录，确保能找到算法文件
    original_dir = pwd;
    cd(project_root);
    
    % 确保算法路径已加载
    addpath(genpath(fullfile(project_root, '02_Algorithms')));
    addpath(genpath(fullfile(project_root, '03_Core_Functions')));
    
    try
        % 初始化变量
        vmddata = [];
        zuijiazhi = zeros(10, 3);  % 10种故障状态
        quxian = zeros(10, T);
        
        fprintf('开始VMD参数优化与特征提取...\n');
        
        for i = 1:10   % 10种故障状态
            fprintf('正在对第%d个故障类型的数据进行VMD优化...\n', i);
            every_data = data(1+120*(i-1):120*i, :);  % 每种状态120个样本
            da = every_data(1, :);  % 从当前状态的数据中选一组数据进行VMD优化
            
            fprintf('  开始 %s 优化（迭代次数：%d）...\n', algorithm_name, T);
            tic;
            
            % 根据算法名称调用对应函数
            switch algorithm_name
                case 'OCSSA'
                    [Best_score, Best_pos, Best_idx, curve] = OCSSA(N, T, lb, ub, D, fobj, da');
                case 'SSA'
                    [Best_score, Best_pos, Best_idx, curve] = SSA_VMD(N, T, lb, ub, D, fobj, da');
                case 'GWO'
                    [Best_score, Best_pos, Best_idx, curve] = GWO(N, T, lb, ub, D, fobj, da');
                otherwise
                    error('不支持的算法: %s', algorithm_name);
            end
            
            elapsed_time = toc;
            
            fprintf('  优化完成！耗时：%.2f秒\n', elapsed_time);
            fprintf('  第%d个故障类型数据的最佳VMD参数是：[%d %d] 最佳IMF分量是：IMF%d\n', ...
                i, fix(Best_pos(1)), fix(Best_pos(2)), Best_idx);
            
            % 将最佳参数回带VMD中，并进行特征提取
            bbh = fix(Best_pos);  % 最佳位置取整
            zuijiazhi(i, :) = [bbh, Best_idx];   % 保存最佳参数
            quxian(i, :) = curve;  % 保存优化曲线
            
            fprintf('  开始特征提取...\n');
            tic;
            new_data = tezhengtiqu(bbh(1), bbh(2), Best_idx, every_data);  % 特征提取
            elapsed_time2 = toc;
            
            vmddata = [vmddata; new_data];  % 累积特征向量
        end
        
        % 保存结果到指定目录 (05_Results/Algorithm_Result)
        save_dir = fullfile(project_root, '05_Results', [algorithm_name, '_Result']);
        if ~exist(save_dir, 'dir')
            mkdir(save_dir);
        end
        
        fprintf('保存结果至: %s\n', save_dir);
        save(fullfile(save_dir, 'vmddata.mat'), 'vmddata');
        save(fullfile(save_dir, 'zuijiazhi.mat'), 'zuijiazhi');
        save(fullfile(save_dir, 'quxian.mat'), 'quxian');
        
        % 构建返回结果
        vmd_features = vmddata;
        
        optimization_results = struct();
        optimization_results.best_alpha = zuijiazhi(1, 1);
        optimization_results.best_k = zuijiazhi(1, 2);
        optimization_results.best_idx = zuijiazhi(1, 3);
        optimization_results.best_fitness = Best_score;
        optimization_results.convergence_curve = quxian(1, :);
        optimization_results.all_parameters = zuijiazhi;
        optimization_results.all_curves = quxian;
        
        cd(original_dir);
        
    catch ME
        cd(original_dir);
        fprintf('特征提取过程出错: %s\n', ME.message);
        rethrow(ME);
    end
end