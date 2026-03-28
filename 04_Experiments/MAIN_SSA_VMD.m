%%  此程序运行需要很长的时间！！
% vmddata.mat就是最终特征提取的结果！
% 以最小包络熵、最小样本熵、最小信息熵、最小排列熵，排列熵/互信息熵，为目标函数（任选其一），采用SSA算法优化VMD，求取VMD最佳的两个参数
clear
clc
close all
% 确保路径已加载
% 获取当前脚本所在目录
current_dir = fileparts(mfilename('fullpath'));
% 获取项目根目录（上级目录）
project_root = fileparts(current_dir);
% 添加项目根目录及其子目录到路径
addpath(genpath(project_root));
% 强制将02_Algorithms置顶，避免SSA函数冲突（项目中存在多个同名SSA函数）
addpath(fullfile(project_root, '02_Algorithms'));

% 选择目标函数类型
xz = 5;  %xz, 选择1，以最小包络熵为适应度函数，
% 选择2，以最小样本熵为适应度函数，
% 选择3，以最小信息熵为适应度函数，
% 选择4，以最小排列熵为适应度函数，
% 选择5，以复合指标：排列熵/互信息熵为适应度函数。

% 显示选择的目标函数
fprintf('目标函数设置：\n');
if xz == 1  
    fobj=@EnvelopeEntropyCost;          %最小包络熵
    fprintf('  最小包络熵\n');
elseif xz == 2
    fobj=@SampleEntropyCost;            %最小样本熵
    fprintf('  最小样本熵\n');
elseif xz == 3  
    fobj=@infoEntropyCost;              %最小信息熵
    fprintf('  最小信息熵\n');
elseif xz == 4
    fobj=@PermutationEntropyCost;       %最小排列熵
    fprintf('  最小排列熵\n');
elseif xz == 5
    fobj=@compositeEntropyCost;       %复合指标：排列熵/互信息熵
    fprintf('  复合指标：排列熵/互信息熵\n');
end
fprintf('\n');

% 加载数据
fprintf('加载数据...\n');
try
    load data_total_1797.mat   %这里选取转速为1797的10种故障，大家也可以选取其他类型的数据
catch
    warning('data_total_1797.mat 未找到，请确保数据已放入 01_Data 文件夹并运行了 start_project.m');
    return;
end
fprintf('数据加载完成！\n');
fprintf('数据维度：%d × %d\n', size(data, 1), size(data, 2));
fprintf('故障类型数：10\n');
fprintf('每种故障样本数：120\n\n');

% 优化参数设置
D=2;             % 优化变量数目
lb=[100 3];      % 下限值，分别是a,k
ub=[2500 10];        % 上限值
T=15;       % 最大迭代数目
N=20;        % 种群规模

fprintf('优化参数设置 (SSA)：\n');
fprintf('  优化变量数：%d\n', D);
fprintf('  参数范围：[%d %d] ~ [%d %d]\n', lb(1), lb(2), ub(1), ub(2));
fprintf('  最大迭代次数：%d\n', T);
fprintf('  种群规模：%d\n', N);
fprintf('==============================================\n\n');

% 初始化变量
vmddata = [];
fprintf('开始VMD参数优化与特征提取 (SSA)...\n');
fprintf('注：此过程可能需要较长时间，请耐心等待！\n\n');

for i=1:10   %因为有十种故障状态
    fprintf('正在对第%d个故障类型的数据进行VMD优化...\n', i);
    fprintf('  样本范围：%d:%d\n', 1+120*(i-1), 120*i);
    
    every_data = data(1+120*(i-1):120*i,:);  %一种状态是120个样本，每次选120个样本进行VMD优化和特征提取
    da = every_data(1,:);  %从当前状态的数据中任选一组数据进行VMD优化即可。
    
    fprintf('  开始SSA优化（迭代次数：%d）...\n', T);
    tic;
    [SSABest_score, SSABest_pos, Bestidx, SSA_curve] = SSA_VMD(N, T, lb, ub, D, fobj, da');
    
    elapsed_time = toc;
    
    fprintf('  优化完成！耗时：%.2f秒\n', elapsed_time);
    fprintf('  第%d个故障类型数据的最佳VMD参数是：[%d %d] 最佳IMF分量是：IMF%d\n', ...
        i, fix(SSABest_pos(1)), fix(SSABest_pos(2)), Bestidx);  %输出最佳位置
    
    %% 以下为将最佳的a,k，idx回带VMD中，并进行9种时域指标特征提取
    bbh = fix(SSABest_pos);%最佳位置取整
    zuijiazhi(i,:)=[bbh,Bestidx];   %把最佳的惩罚因子，模态分量，最小适应度值对应IMF分量的索引值保存在变量zuijiazhi里    
    quxian(i,:)=SSA_curve;  %把每种状态优化VMD寻优的曲线保存在quxian变量中
    
    fprintf('  开始特征提取...\n');
    tic;
    new_data = tezhengtiqu(bbh(1),bbh(2),Bestidx,every_data);  %将优化得到的两个参数和最小适应度的索引值带回VMD中，提取得到当前状态的特征向量
    elapsed_time2 = toc;
    fprintf('  特征提取完成！耗时：%.2f秒\n', elapsed_time2);
    
    vmddata =  [vmddata;new_data];  %将每个状态提取得到的特征向量都放在在一起
    
    fprintf('  当前特征矩阵维度：%d × %d\n\n', size(vmddata, 1), size(vmddata, 2));
    fprintf('------------------------------------------------\n');
end

fprintf('\n==============================================\n');
fprintf('          处理完成！正在保存结果...            \n');
fprintf('==============================================\n\n');

% 保存结果
savePath = fullfile(project_root, '05_Results', 'SSA_Result');
if ~exist(savePath, 'dir')
    mkdir(savePath);
end

fprintf('保存特征数据...\n');
save(fullfile(savePath, 'vmddata.mat'), 'vmddata');  %将提取的特征向量保存为mat文件
fprintf('  已保存至：%s\n', fullfile(savePath, 'vmddata.mat'));
fprintf('  最终特征矩阵维度：%d × %d\n', size(vmddata, 1), size(vmddata, 2));

fprintf('保存最佳参数...\n');
save(fullfile(savePath, 'zuijiazhi.mat'), 'zuijiazhi');  %第一列为最佳的惩罚因子，第二列为最佳的模态分量，第三列为最小适应度值对应IMF分量的索引值
fprintf('  已保存至：%s\n', fullfile(savePath, 'zuijiazhi.mat'));
fprintf('  最佳参数矩阵维度：%d × %d\n', size(zuijiazhi, 1), size(zuijiazhi, 2));

fprintf('保存优化曲线...\n');
save(fullfile(savePath, 'quxian.mat'), 'quxian');  %每一行为一个状态的VMD优化收敛曲线
fprintf('  已保存至：%s\n', fullfile(savePath, 'quxian.mat'));
fprintf('  优化曲线矩阵维度：%d × %d\n', size(quxian, 1), size(quxian, 2));

fprintf('\n==============================================\n');
fprintf('          SSA-VMD 特征提取完成！              \n');
fprintf('==============================================\n');
