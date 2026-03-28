% test_save_logic.m
% 用于快速测试结果保存路径是否修复成功
% 该脚本模拟主程序的路径获取和保存逻辑，但不进行耗时的计算

clc; clear;
fprintf('==============================================\n');
fprintf('      开始测试结果保存逻辑 (Test Save Logic)   \n');
fprintf('==============================================\n\n');

% 1. 获取路径 (与主脚本修复后的逻辑一致)
try
    current_dir = fileparts(mfilename('fullpath'));
    project_root = fileparts(current_dir);
    fprintf('当前脚本目录: %s\n', current_dir);
    fprintf('项目根目录:   %s\n', project_root);
catch ME
    fprintf('错误: 无法获取路径 - %s\n', ME.message);
    return;
end

% 定义要测试的算法
algorithms = {'GWO', 'SSA', 'OCSSA'};

all_pass = true;

for i = 1:length(algorithms)
    algo = algorithms{i};
    dir_name = [algo, '_Result'];
    
    % 构造完整绝对路径
    savePath = fullfile(project_root, '05_Results', dir_name);
    
    fprintf('\n------------------------------------------------\n');
    fprintf('正在测试算法: %s\n', algo);
    fprintf('目标保存路径: %s\n', savePath);
    
    % 2. 测试目录创建
    if ~exist(savePath, 'dir')
        try
            mkdir(savePath);
            fprintf('  [状态] 目录不存在，已尝试创建...\n');
        catch ME
            fprintf('  [失败] 无法创建目录: %s\n', ME.message);
            all_pass = false;
            continue;
        end
    end
    
    if exist(savePath, 'dir')
        fprintf('  [成功] 目录确认存在\n');
    else
        fprintf('  [失败] 目录创建后仍无法检测到\n');
        all_pass = false;
        continue;
    end
    
    % 3. 模拟数据保存
    % 创建一些假数据
    vmddata = rand(5,5); 
    zuijiazhi = rand(1,3);
    quxian = rand(1,10);
    
    test_file_name = ['test_save_', algo, '.mat'];
    full_file_path = fullfile(savePath, test_file_name);
    
    fprintf('  [操作] 尝试保存测试文件: %s\n', test_file_name);
    
    try
        save(full_file_path, 'vmddata', 'zuijiazhi', 'quxian');
        if exist(full_file_path, 'file')
            fprintf('  [成功] 文件保存成功！\n');
            % 4. 清理测试文件
            delete(full_file_path);
            fprintf('  [清理] 测试文件已删除\n');
        else
            fprintf('  [失败] save命令未报错，但文件未找到\n');
            all_pass = false;
        end
    catch ME
        fprintf('  [失败] 保存文件时发生错误: %s\n', ME.message);
        all_pass = false;
    end
end

fprintf('\n==============================================\n');
if all_pass
    fprintf('  测试结果: 全部通过！ (ALL PASSED)\n');
    fprintf('  说明: 路径修复有效，可以运行主实验脚本。\n');
else
    fprintf('  测试结果: 存在失败项，请检查上述错误信息。\n');
end
fprintf('==============================================\n');
