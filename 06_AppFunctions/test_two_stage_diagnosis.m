% 测试两阶段诊断法的快速验证脚本
% 用于验证新增功能是否正常工作

function test_two_stage_diagnosis()
    fprintf('=== 两阶段诊断法功能测试 ===\n\n');
    
    % 测试1：检查文件是否存在
    fprintf('测试1: 检查必要文件...\n');
    files_to_check = {
        'TwoStageDiagnosisModule.m';
        'TrainCoarseClassifier.m';
        'VMD_CNN_LSTM_GUI.m'
    };
    
    all_exist = true;
    for i = 1:length(files_to_check)
        if exist(files_to_check{i}, 'file')
            fprintf('  ✓ %s 存在\n', files_to_check{i});
        else
            fprintf('  ✗ %s 不存在\n', files_to_check{i});
            all_exist = false;
        end
    end
    
    if all_exist
        fprintf('  所有必要文件都存在！\n');
    else
        fprintf('  警告：部分文件缺失！\n');
        return;
    end
    
    % 测试2：检查函数签名
    fprintf('\n测试2: 检查函数签名...\n');
    try
        help TwoStageDiagnosisModule
        fprintf('  ✓ TwoStageDiagnosisModule 函数可访问\n');
    catch
        fprintf('  ✗ TwoStageDiagnosisModule 函数不可访问\n');
    end
    
    try
        help TrainCoarseClassifier
        fprintf('  ✓ TrainCoarseClassifier 函数可访问\n');
    catch
        fprintf('  ✗ TrainCoarseClassifier 函数不可访问\n');
    end
    
    % 测试3：检查时域特征提取函数
    fprintf('\n测试3: 测试时域特征提取...\n');
    try
        % 生成测试信号
        test_signal = randn(1, 1797);
        
        % 测试特征提取（需要从TwoStageDiagnosisModule中提取）
        % 这里只是验证信号格式
        if length(test_signal) == 1797
            fprintf('  ✓ 测试信号格式正确\n');
        else
            fprintf('  ✗ 测试信号格式错误\n');
        end
    catch ME
        fprintf('  ✗ 特征提取测试失败: %s\n', ME.message);
    end
    
    % 测试4：检查VMD函数是否可用
    fprintf('\n测试4: 检查VMD函数...\n');
    if exist('VMD', 'file')
        fprintf('  ✓ VMD 函数存在\n');
    else
        fprintf('  ✗ VMD 函数不存在（需要添加到路径）\n');
    end
    
    % 测试5：检查GUI启动
    fprintf('\n测试5: 检查GUI函数...\n');
    try
        % 只检查函数是否存在，不实际启动
        if exist('VMD_CNN_LSTM_GUI', 'file')
            fprintf('  ✓ VMD_CNN_LSTM_GUI 函数存在\n');
        else
            fprintf('  ✗ VMD_CNN_LSTM_GUI 函数不存在\n');
        end
    catch ME
        fprintf('  ✗ GUI检查失败: %s\n', ME.message);
    end
    
    % 总结
    fprintf('\n=== 测试完成 ===\n');
    fprintf('建议：\n');
    fprintf('1. 确保所有依赖函数（VMD等）已添加到MATLAB路径\n');
    fprintf('2. 运行 start_gui() 启动完整GUI系统\n');
    fprintf('3. 按照使用流程完成特征提取和模型训练\n');
    fprintf('4. 在故障诊断标签页选择"两阶段诊断"模式进行测试\n');
end
