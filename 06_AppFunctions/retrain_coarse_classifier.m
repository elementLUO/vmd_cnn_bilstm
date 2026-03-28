% 重新训练粗分类器脚本
% 使用9维特征训练，与精确模型保持一致
%
% 使用方法：
% 1. 确保已有处理好的数据文件（1797长度的信号）
% 2. 在MATLAB命令行运行: retrain_coarse_classifier
% 3. 训练完成后会自动保存到特征文件夹

function retrain_coarse_classifier()
    fprintf('\n');
    fprintf('╔══════════════════════════════════════════════════════════╗\n');
    fprintf('║           重新训练粗分类器（9维特征）                      ║\n');
    fprintf('╚══════════════════════════════════════════════════════════╝\n\n');
    
    % 1. 查找数据文件
    fprintf('步骤1: 查找数据文件...\n');
    script_dir = fileparts(mfilename('fullpath'));
    project_dir = fileparts(script_dir);
    
    % 尝试多个可能的路径
    possible_paths = {
        fullfile(project_dir, '①第一步：西储大学数据处理', '1797', 'data.mat'),
        fullfile(project_dir, '05_Results', 'data_1797.mat'),
        fullfile(pwd, 'data.mat')
    };
    
    data_file = '';
    for i = 1:length(possible_paths)
        if exist(possible_paths{i}, 'file')
            data_file = possible_paths{i};
            break;
        end
    end
    
    if isempty(data_file)
        error('未找到数据文件！请确保已完成数据处理步骤。');
    end
    
    fprintf('  ✓ 找到数据文件: %s\n', data_file);
    
    % 2. 加载数据
    fprintf('\n步骤2: 加载数据...\n');
    load(data_file, 'data');
    fprintf('  ✓ 数据大小: %d × %d\n', size(data, 1), size(data, 2));
    
    if size(data, 1) ~= 1200 || size(data, 2) ~= 1797
        error('数据格式不正确！期望 1200×1797，实际 %d×%d', size(data, 1), size(data, 2));
    end
    
    % 3. 训练粗分类器
    fprintf('\n步骤3: 训练粗分类器...\n');
    fprintf('----------------------------------------\n');
    [coarse_classifier, inputps] = TrainCoarseClassifier(data, []);
    fprintf('----------------------------------------\n');
    
    % 4. 保存模型
    fprintf('\n步骤4: 保存粗分类器...\n');
    
    % 查找特征文件夹
    feature_dir = fullfile(project_dir, '②第二步：OCSSA-VMD-特征提取', '1797');
    if ~exist(feature_dir, 'dir')
        feature_dir = fullfile(project_dir, '05_Results');
        if ~exist(feature_dir, 'dir')
            mkdir(feature_dir);
        end
    end
    
    save_file = fullfile(feature_dir, 'coarse_classifier.mat');
    save(save_file, 'coarse_classifier', 'inputps');
    fprintf('  ✓ 已保存到: %s\n', save_file);
    
    % 5. 验证模型
    fprintf('\n步骤5: 验证模型...\n');
    fprintf('  输入层特征维度: %d\n', coarse_classifier.Layers(1).InputSize(1));
    fprintf('  归一化参数维度: %d\n', length(inputps.xmax));
    
    if coarse_classifier.Layers(1).InputSize(1) == 9
        fprintf('  ✓ 模型验证通过！\n');
    else
        warning('模型输入维度不是9，请检查！');
    end
    
    fprintf('\n');
    fprintf('╔══════════════════════════════════════════════════════════╗\n');
    fprintf('║           粗分类器训练完成！                               ║\n');
    fprintf('╚══════════════════════════════════════════════════════════╝\n');
    fprintf('\n使用说明：\n');
    fprintf('1. 粗分类器已保存到: %s\n', feature_dir);
    fprintf('2. 在GUI中点击"加载现有特征"，选择该文件夹\n');
    fprintf('3. 现在可以使用两阶段诊断功能了\n\n');
end
