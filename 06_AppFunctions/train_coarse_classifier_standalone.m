function train_coarse_classifier_standalone()
% 独立训练粗分类器脚本
% 用于在特征提取完成后单独训练粗分类器
% 
% 使用方法：
%   train_coarse_classifier_standalone()

    fprintf('=== 独立训练粗分类器 ===\n\n');
    
    % 1. 查找数据文件
    fprintf('步骤1: 查找数据文件...\n');
    script_dir = fileparts(mfilename('fullpath'));
    
    possible_roots = {
        fileparts(script_dir);
        fileparts(fileparts(script_dir));
        pwd
    };
    
    data_file = '';
    project_root = '';
    
    for i = 1:length(possible_roots)
        test_file = fullfile(possible_roots{i}, '01_Data', 'data_total_1797.mat');
        if exist(test_file, 'file')
            data_file = test_file;
            project_root = possible_roots{i};
            fprintf('  ✓ 找到数据文件: %s\n', data_file);
            break;
        end
    end
    
    if isempty(data_file)
        error('未找到 data_total_1797.mat 文件');
    end
    
    % 2. 选择特征文件目录
    fprintf('\n步骤2: 选择特征文件目录...\n');
    default_dir = fullfile(project_root, '05_Results');
    
    feature_dir = uigetdir(default_dir, '选择包含 vmddata.mat 的文件夹');
    
    if feature_dir == 0
        fprintf('已取消\n');
        return;
    end
    
    vmd_file = fullfile(feature_dir, 'vmddata.mat');
    
    if ~exist(vmd_file, 'file')
        error('所选文件夹中未找到 vmddata.mat');
    end
    
    fprintf('  ✓ 特征文件: %s\n', vmd_file);
    
    % 3. 加载数据
    fprintf('\n步骤3: 加载数据...\n');
    fprintf('  加载原始数据...\n');
    data_struct = load(data_file);
    data = data_struct.data;
    fprintf('  ✓ 原始数据: %d × %d\n', size(data, 1), size(data, 2));
    
    fprintf('  加载VMD特征...\n');
    vmd_struct = load(vmd_file);
    if isfield(vmd_struct, 'vmddata')
        vmd_features = vmd_struct.vmddata;
    else
        field_names = fieldnames(vmd_struct);
        vmd_features = vmd_struct.(field_names{1});
    end
    fprintf('  ✓ VMD特征: %d × %d\n', size(vmd_features, 1), size(vmd_features, 2));
    
    % 4. 训练粗分类器
    fprintf('\n步骤4: 训练粗分类器...\n');
    fprintf('这可能需要5-10分钟，请耐心等待...\n\n');
    
    try
        [coarse_classifier, inputps] = TrainCoarseClassifier(data, vmd_features);
        fprintf('\n✓ 粗分类器训练完成！\n');
    catch ME
        fprintf('\n✗ 训练失败: %s\n', ME.message);
        fprintf('错误堆栈:\n');
        for i = 1:length(ME.stack)
            fprintf('  %s (第%d行)\n', ME.stack(i).name, ME.stack(i).line);
        end
        return;
    end
    
    % 5. 保存粗分类器和归一化参数
    fprintf('\n步骤5: 保存粗分类器和归一化参数...\n');
    coarse_file = fullfile(feature_dir, 'coarse_classifier.mat');
    
    try
        save(coarse_file, 'coarse_classifier', 'inputps');
        fprintf('  ✓ 已保存至: %s\n', coarse_file);
        fprintf('  ✓ 归一化参数维度: %d\n', length(inputps.xmax));
    catch ME
        fprintf('  ✗ 保存失败: %s\n', ME.message);
        return;
    end
    
    % 6. 完成
    fprintf('\n=== 训练完成 ===\n');
    fprintf('粗分类器已保存，可以在GUI中使用两阶段诊断功能。\n');
    fprintf('\n使用方法：\n');
    fprintf('1. 在GUI的"第二步：VMD特征提取"标签页\n');
    fprintf('2. 点击"加载现有特征"\n');
    fprintf('3. 选择刚才的文件夹: %s\n', feature_dir);
    fprintf('4. 系统会自动加载粗分类器\n');
    fprintf('5. 在"故障诊断"标签页选择"两阶段诊断"模式\n');
end
