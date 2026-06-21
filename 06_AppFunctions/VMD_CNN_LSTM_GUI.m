     function VMD_CNN_LSTM_GUI()
% VMD-CNN-LSTM故障诊断系统 - 主GUI界面
% 基于原始三步骤流程的完整GUI实现

    % 检查MATLAB版本兼容性
    matlab_ver = version('-release');
    year = str2double(matlab_ver(1:4));
    
    if year < 2016
        error('此GUI需要MATLAB R2016a或更高版本，当前版本: %s', matlab_ver);
    end

    try
        parallel.gpu.enableCUDAForwardCompatibility(true);
    catch
    end

    try
        fig = uifigure('Name', 'VMD-CNN-LSTM故障诊断系统', ...
                       'Position', [100, 100, 1200, 800], ...
                       'Resize', 'off');
    catch ME
        if contains(ME.message, 'uifigure')
            error('GUI创建失败，请检查MATLAB版本是否支持uifigure函数');
        else
            rethrow(ME);
        end
    end
    
    % 全局数据结构
    app_data = struct();
    app_data.processed_data = [];
    app_data.vmd_features = [];
    app_data.trained_model = [];
    app_data.training_info = [];
    app_data.log_file = '';
    app_data.optimization_curves = [];  % 存储优化曲线
    app_data.optimization_params = [];  % 存储优化参数
    app_data.coarse_classifier = [];    % 粗分类器（用于两阶段诊断）
    app_data.inputps = [];              % 精确模型归一化参数
    app_data.coarse_inputps = [];       % 粗分类器归一化参数（14维）
    
    % 创建界面布局
    create_layout();
    
    % 初始化系统
    initialize_system();
    
    %% ========== 界面创建函数 ==========
    function create_layout()
        uilabel(fig, 'Text', 'VMD-CNN-LSTM轴承故障诊断系统', ...
               'Position', [400, 750, 400, 30], ...
               'FontSize', 18, 'FontWeight', 'bold', ...
               'HorizontalAlignment', 'center');
        
        tab_group = uitabgroup(fig, 'Position', [20, 50, 1160, 680]);
        
        tab1 = uitab(tab_group, 'Title', '第一步：数据处理');
        create_data_processing_tab(tab1);
        
        tab2 = uitab(tab_group, 'Title', '第二步：VMD特征提取');
        create_feature_extraction_tab(tab2);
        
        tab3 = uitab(tab_group, 'Title', '第三步：CNN-BiLSTM训练');
        create_training_tab(tab3);
        
        tab4 = uitab(tab_group, 'Title', '故障诊断');
        create_diagnosis_tab(tab4);

        tab5 = uitab(tab_group, 'Title', '算法对比分析');
        create_compare_tab(tab5);
        
        app_data.status_label = uilabel(fig, 'Text', '系统就绪', ...
                                       'Position', [20, 20, 800, 25], ...
                                       'FontColor', [0, 0.6, 0]);
        app_data.progress_bar = [];
    end

    function create_data_processing_tab(parent)
        param_panel = uipanel(parent, 'Title', '数据处理参数', 'Position', [20, 500, 300, 150]);
        
        uilabel(param_panel, 'Text', '样本长度:', 'Position', [10, 100, 80, 22]);
        app_data.sample_length_field = uieditfield(param_panel, 'numeric', ...
            'Position', [100, 100, 80, 22], 'Value', 1797);
        
        uilabel(param_panel, 'Text', '每类样本数:', 'Position', [10, 70, 80, 22]);
        app_data.sample_count_field = uieditfield(param_panel, 'numeric', ...
            'Position', [100, 70, 80, 22], 'Value', 120);
        
        uilabel(param_panel, 'Text', '数据文件:', 'Position', [10, 40, 80, 22]);
        app_data.data_file_field = uieditfield(param_panel, 'text', ...
            'Position', [100, 40, 150, 22], 'Value', 'data_total_1797.mat');
        
        uibutton(param_panel, 'Text', '开始数据处理', ...
            'Position', [10, 10, 120, 25], 'ButtonPushedFcn', @process_data_callback);
        
        result_panel = uipanel(parent, 'Title', '处理结果', 'Position', [340, 300, 800, 350]);
        app_data.data_result_text = uitextarea(result_panel, ...
            'Position', [10, 10, 780, 320], 'Editable', 'off');
        
        viz_panel = uipanel(parent, 'Title', '数据可视化', 'Position', [20, 50, 1120, 240]);
        app_data.data_axes = uiaxes(viz_panel, 'Position', [20, 20, 1080, 200]);
        title(app_data.data_axes, '原始数据样本');
    end

    function create_feature_extraction_tab(parent)
        algo_panel = uipanel(parent, 'Title', 'VMD参数配置', 'Position', [20, 450, 300, 190]);
        
        % 策略选择
        uilabel(algo_panel, 'Text', '配置模式:', 'Position', [10, 130, 80, 22]);
        app_data.strategy_dropdown = uidropdown(algo_panel, ...
            'Items', {'智能优化 (Smart)', '预设参数 (Preset)', '手动输入 (Manual)'}, ...
            'Value', '智能优化 (Smart)', ...
            'Position', [100, 130, 130, 22], ...
            'ValueChangedFcn', @strategy_changed_callback);

        % 算法选择
        uilabel(algo_panel, 'Text', '选择算法:', 'Position', [10, 100, 80, 22]);
        app_data.algo_dropdown = uidropdown(algo_panel, ...
            'Items', {'OCSSA', 'SSA', 'GWO'}, ...
            'Value', 'OCSSA', ...
            'Position', [100, 100, 100, 22], ...
            'ValueChangedFcn', @algo_changed_callback);
            
        % 优化参数 (迭代/种群) - 默认显示
        app_data.iter_label = uilabel(algo_panel, 'Text', '最大迭代:', 'Position', [10, 70, 100, 22]);
        app_data.max_iter_field = uieditfield(algo_panel, 'numeric', ...
            'Position', [100, 70, 60, 22], 'Value', 15);
        
        app_data.pop_label = uilabel(algo_panel, 'Text', '种群规模:', 'Position', [10, 40, 80, 22]);
        app_data.pop_size_field = uieditfield(algo_panel, 'numeric', ...
            'Position', [100, 40, 60, 22], 'Value', 20);

        % 固定参数 (Alpha/K) - 默认隐藏
        app_data.alpha_label = uilabel(algo_panel, 'Text', 'Alpha值:', 'Position', [10, 70, 100, 22], 'Visible', 'off');
        app_data.alpha_field = uieditfield(algo_panel, 'numeric', ...
            'Position', [100, 70, 60, 22], 'Value', 2350, 'Visible', 'off');
            
        app_data.k_label = uilabel(algo_panel, 'Text', 'K值:', 'Position', [10, 40, 80, 22], 'Visible', 'off');
        app_data.k_field = uieditfield(algo_panel, 'numeric', ...
            'Position', [100, 40, 60, 22], 'Value', 10, 'Visible', 'off');
        
        uilabel(algo_panel, 'Text', '适应度函数:', 'Position', [10, 10, 80, 22]);
        app_data.fitness_dropdown = uidropdown(algo_panel, ...
            'Items', {'包络熵', '样本熵', '信息熵', '排列熵', '复合熵'}, ...
            'Value', '复合熵', 'Position', [100, 10, 100, 22]);
        
        uibutton(algo_panel, 'Text', '开始提取', ...
            'Position', [210, 10, 80, 80], 'ButtonPushedFcn', @extract_features_callback);
        
        existing_panel = uipanel(parent, 'Title', '现有特征文件', 'Position', [340, 450, 300, 150]);
        uibutton(existing_panel, 'Text', '检查特征文件', ...
            'Position', [10, 100, 120, 25], 'ButtonPushedFcn', @check_existing_features);
        uibutton(existing_panel, 'Text', '加载现有特征', ...
            'Position', [140, 100, 120, 25], 'ButtonPushedFcn', @load_existing_features);
        app_data.existing_status_text = uitextarea(existing_panel, ...
            'Position', [10, 10, 250, 80], 'Editable', 'off');
        
        vmd_panel = uipanel(parent, 'Title', 'VMD优化结果', 'Position', [660, 450, 300, 150]);
        app_data.vmd_result_text = uitextarea(vmd_panel, ...
            'Position', [10, 10, 280, 130], 'Editable', 'off');
        
        feature_viz_panel = uipanel(parent, 'Title', '特征可视化', 'Position', [20, 50, 1120, 390]);
        app_data.vmd_axes1 = uiaxes(feature_viz_panel, 'Position', [20, 200, 540, 150]);
        title(app_data.vmd_axes1, 'VMD分解结果');
        app_data.vmd_axes2 = uiaxes(feature_viz_panel, 'Position', [580, 200, 540, 150]);
        title(app_data.vmd_axes2, '优化收敛曲线');
        app_data.feature_axes = uiaxes(feature_viz_panel, 'Position', [20, 20, 1100, 160]);
        title(app_data.feature_axes, '提取的特征');
    end

    function create_training_tab(parent)
        train_panel = uipanel(parent, 'Title', '训练参数', 'Position', [20, 500, 300, 150]);
        
        uilabel(train_panel, 'Text', '训练轮数:', 'Position', [10, 100, 80, 22]);
        app_data.epochs_field = uieditfield(train_panel, 'numeric', ...
            'Position', [100, 100, 80, 22], 'Value', 150);
        
        uilabel(train_panel, 'Text', '初始学习率:', 'Position', [10, 70, 80, 22]);
        app_data.learning_rate_field = uieditfield(train_panel, 'numeric', ...
            'Position', [100, 70, 80, 22], 'Value', 0.01);
        
        uilabel(train_panel, 'Text', 'BiLSTM单元:', 'Position', [10, 40, 80, 22]);
        app_data.lstm_units_field = uieditfield(train_panel, 'numeric', ...
            'Position', [100, 40, 80, 22], 'Value', 120);
        
        uibutton(train_panel, 'Text', '开始训练', ...
            'Position', [10, 10, 120, 25], 'ButtonPushedFcn', @train_model_callback);
        
        network_panel = uipanel(parent, 'Title', '网络结构', 'Position', [340, 500, 400, 150]);
        app_data.network_text = uitextarea(network_panel, ...
            'Position', [10, 10, 380, 130], 'Editable', 'off', ...
            'Value', {'VMD-CNN-BiLSTM网络结构:', ...
                     '1. 序列输入层', '2. 序列折叠层', ...
                     '3. 卷积层 (6×1, 8个滤波器)', '4. 批归一化层', ...
                     '5. ReLU激活层', '6. 最大池化层 (2×1)', ...
                     '7. 序列展开层', '8. 展平层', ...
                     '9. BiLSTM层 (120个隐藏单元)', '10. Dropout层 (0.2)', ...
                     '11. 全连接层', '12. Softmax层', '13. 分类输出层'});
        
        result_panel = uipanel(parent, 'Title', '训练结果', 'Position', [20, 50, 1120, 440]);
        app_data.loss_axes = uiaxes(result_panel, 'Position', [20, 240, 540, 180]);
        title(app_data.loss_axes, '损失曲线');
        app_data.acc_axes = uiaxes(result_panel, 'Position', [580, 240, 540, 180]);
        title(app_data.acc_axes, '准确率曲线');
        app_data.confusion_axes = uiaxes(result_panel, 'Position', [20, 20, 540, 200]);
        title(app_data.confusion_axes, '混淆矩阵');
        app_data.training_info_text = uitextarea(result_panel, ...
            'Position', [580, 20, 540, 200], 'Editable', 'off');
    end

    function create_diagnosis_tab(parent)
        control_panel = uipanel(parent, 'Title', '诊断控制', 'Position', [20, 500, 300, 200]);
        
        uilabel(control_panel, 'Text', '诊断模式:', 'Position', [10, 160, 80, 22]);
        app_data.diagnosis_mode_dropdown = uidropdown(control_panel, ...
            'Position', [100, 160, 120, 22], ...
            'Items', {'标准诊断', '两阶段诊断'}, ...
            'Value', '两阶段诊断');
        
        uilabel(control_panel, 'Text', '测试数据:', 'Position', [10, 120, 80, 22]);
        uibutton(control_panel, 'Text', '选择测试数据', ...
            'Position', [100, 120, 120, 25], 'ButtonPushedFcn', @select_test_data_callback);
        
        app_data.test_data_info = uilabel(control_panel, 'Text', '未选择', ...
            'Position', [10, 95, 210, 20], 'FontColor', [0.6, 0.6, 0.6]);
        
        uibutton(control_panel, 'Text', '开始诊断', ...
            'Position', [10, 60, 120, 25], 'ButtonPushedFcn', @diagnose_callback);
        uibutton(control_panel, 'Text', '保存结果', ...
            'Position', [10, 30, 120, 25], 'ButtonPushedFcn', @save_results_callback);
        
        app_data.diagnosis_status = uilabel(control_panel, 'Text', '', ...
            'Position', [10, 5, 280, 20], 'FontColor', [0, 0.6, 0]);
        
        diagnosis_panel = uipanel(parent, 'Title', '诊断结果', 'Position', [340, 490, 800, 210]);
        app_data.diagnosis_text = uitextarea(diagnosis_panel, ...
            'Position', [10, 10, 780, 190], 'Editable', 'off');
        
        signal_panel = uipanel(parent, 'Title', '信号分析', 'Position', [20, 50, 1120, 440]);
        app_data.signal_axes = uiaxes(signal_panel, 'Position', [20, 240, 540, 180]);
        title(app_data.signal_axes, '测试信号');
        app_data.spectrum_axes = uiaxes(signal_panel, 'Position', [580, 240, 540, 180]);
        title(app_data.spectrum_axes, '频谱分析');
        app_data.prob_axes = uiaxes(signal_panel, 'Position', [20, 20, 1100, 200]);
        title(app_data.prob_axes, '故障类型概率');
    end

    function create_compare_tab(parent)
        control_panel = uipanel(parent, 'Title', '对比控制', 'Position', [20, 600, 1120, 80]);
        uibutton(control_panel, 'Text', '加载所有结果并对比', ...
            'Position', [20, 10, 150, 40], ...
            'ButtonPushedFcn', @compare_algorithms_callback);
            
        viz_panel = uipanel(parent, 'Title', '对比可视化', 'Position', [20, 20, 1120, 560]);
        
        % 适应度收敛曲线对比 (左上)
        app_data.compare_axes1 = uiaxes(viz_panel, 'Position', [20, 300, 530, 240]);
        title(app_data.compare_axes1, '适应度收敛曲线对比');
        xlabel(app_data.compare_axes1, '迭代次数');
        ylabel(app_data.compare_axes1, '适应度值');

        % 寻优结果对比（右上）
        app_data.compare_axes2 = uiaxes(viz_panel, 'Position', [570, 300, 530, 240]);
        title(app_data.compare_axes2, '最佳适应度对比');
        xlabel(app_data.compare_axes2, '算法');
        ylabel(app_data.compare_axes2, '最佳适应度');

        % 准确率曲线对比 (下方长方形)
        app_data.compare_axes3 = uiaxes(viz_panel, 'Position', [20, 20, 1080, 240]);
        title(app_data.compare_axes3, '训练准确率对比');
        xlabel(app_data.compare_axes3, '迭代次数');
        ylabel(app_data.compare_axes3, '准确率 (%)');
    end

    function initialize_system()
        update_status('系统初始化中...');
        
        % 路径已由 start_gui 通过 genpath 添加，无需在此重复添加硬编码路径
        % 避免因目录结构变更导致的 "路径不存在" 警告
        
        timestamp = datestr(now, 'yyyymmdd_HHMMSS');
        if ~exist('logs', 'dir')
            mkdir('logs');
        end
        app_data.log_file = sprintf('logs/VMD_CNN_LSTM_Log_%s.txt', timestamp);
        
        write_log('=== VMD-CNN-LSTM故障诊断系统启动 ===');
        check_existing_features();
        update_status('系统就绪');
    end

    function compare_algorithms_callback(~, ~)
        try
            update_status('正在加载对比数据...');
            
            % 获取脚本所在目录的父目录（项目根目录）
            script_dir = fileparts(mfilename('fullpath'));
            project_dir = fileparts(script_dir); % ...\06_AppFunctions -> 项目根目录
            
            fprintf('\n=== [对比分析调试] ===\n');
            fprintf('[调试] script_dir = %s\n', script_dir);
            fprintf('[调试] project_dir = %s\n', project_dir);
            
            % 直接使用project_dir作为根目录
            results_root = fullfile(project_dir, '05_Results');
            
            fprintf('[调试] results_root = %s\n', results_root);
            fprintf('[调试] results_root存在? %d\n', exist(results_root, 'dir'));
            
            algos = {'GWO', 'SSA', 'OCSSA'};
            modes = {'smart', 'smart', 'smart'}; % 默认对比智能优化模式
            
            colors = {'r', 'g', 'b'};
            
            % 清空坐标轴
            cla(app_data.compare_axes1);
            cla(app_data.compare_axes2);
            cla(app_data.compare_axes3);
            hold(app_data.compare_axes1, 'on');
            hold(app_data.compare_axes3, 'on');
            
            best_fitness_values = [];
            valid_algos = {};
            
            for i = 1:length(algos)
                algo = algos{i};
                mode = modes{i};
                
                % 构建结果路径: 05_Results/算法_Result/模式
                res_dir = fullfile(results_root, [algo, '_Result'], mode);
                quxian_file = fullfile(res_dir, 'quxian.mat');
                acc_file = fullfile(res_dir, 'zhunquelv.mat');
                
                fprintf('\n[调试] 算法 %s:\n', algo);
                fprintf('  res_dir = %s\n', res_dir);
                fprintf('  res_dir存在? %d\n', exist(res_dir, 'dir'));
                fprintf('  quxian_file = %s\n', quxian_file);
                fprintf('  quxian_file存在? %d\n', exist(quxian_file, 'file'));
                fprintf('  acc_file = %s\n', acc_file);
                fprintf('  acc_file存在? %d\n', exist(acc_file, 'file'));
                
                % 1. 加载并绘制适应度收敛曲线
                if exist(quxian_file, 'file')
                    fprintf('  [成功] 加载quxian.mat\n');
                    curve_struct = load(quxian_file);
                    if isfield(curve_struct, 'quxian')
                        quxian = curve_struct.quxian;
                    else
                        fns = fieldnames(curve_struct);
                        quxian = curve_struct.(fns{1});
                    end
                    
                    if ~isempty(quxian)
                        % 取所有类别收敛曲线的均值作为代表曲线
                        mean_curve = mean(quxian, 1);
                        plot(app_data.compare_axes1, 1:length(mean_curve), mean_curve, 'Color', colors{i}, 'LineWidth', 1.5, 'DisplayName', algo);
                        
                        % 收集最佳适应度数据 (取所有类别末端值的均值，反映算法整体优化能力)
                        best_fitness = mean(quxian(:, end));
                        best_fitness_values(end+1) = best_fitness;
                        valid_algos{end+1} = algo;
                    end
                else
                    fprintf('  [失败] 未找到quxian.mat\n');
                end
                
                % 2. 加载并绘制准确率曲线
                if exist(acc_file, 'file')
                    fprintf('  [成功] 加载zhunquelv.mat\n');
                    acc_struct = load(acc_file);
                    if isfield(acc_struct, 'zhunquelv')
                        acc_curve = acc_struct.zhunquelv;
                        % 移动平均平滑，窗口30，消除mini-batch噪声
                        win = min(30, floor(length(acc_curve)/10));
                        if win > 1
                            acc_smooth = movmean(acc_curve, win);
                        else
                            acc_smooth = acc_curve;
                        end
                        plot(app_data.compare_axes3, acc_smooth, 'Color', colors{i}, 'LineWidth', 1.5, 'DisplayName', algo);
                    end
                else
                    fprintf('  [失败] 未找到zhunquelv.mat\n');
                end
            end
                 
            if isempty(valid_algos)
                uialert(fig, '未找到任何算法的运行结果，请先运行各算法的特征提取实验。', '提示');
                % return; % 不要直接返回，可能只有部分结果
            end
            
            % 设置图例和网格
            axis(app_data.compare_axes1, 'auto');
            xlim(app_data.compare_axes1, [1, inf]); % x轴从1开始
            legend(app_data.compare_axes1, 'Location', 'best');
            hold(app_data.compare_axes1, 'off');
            grid(app_data.compare_axes1, 'on');
            
            axis(app_data.compare_axes3, 'auto'); % 确保坐标轴自动缩放
            legend(app_data.compare_axes3, 'Location', 'southeast');
            hold(app_data.compare_axes3, 'off');
            grid(app_data.compare_axes3, 'on');
            
            % 3. 绘制最佳适应度柱状图
            if ~isempty(valid_algos)
                b = bar(app_data.compare_axes2, best_fitness_values);
                b.FaceColor = 'flat';
                % 设置不同颜色
                for k = 1:length(valid_algos)
                    color_idx = find(strcmp(algos, valid_algos{k}));
                    if ~isempty(color_idx)
                        if strcmp(colors{color_idx}, 'r')
                             b.CData(k,:) = [0.85 0.33 0.10];
                        elseif strcmp(colors{color_idx}, 'g')
                             b.CData(k,:) = [0.47 0.67 0.19];
                        elseif strcmp(colors{color_idx}, 'b')
                             b.CData(k,:) = [0.00 0.45 0.74];
                        end
                    end
                end
                set(app_data.compare_axes2, 'XTickLabel', valid_algos);
                grid(app_data.compare_axes2, 'on');
                % Y轴范围：以最小值为基准，放大差异（学术图常用做法）
                y_min = min(best_fitness_values);
                y_max = max(best_fitness_values);
                y_range = y_max - y_min;
                if y_range < 1e-4, y_range = 0.005; end
                % 底部留白放大差异，顶部留空放数值标注
                app_data.compare_axes2.YLim = [y_min - y_range * 3, y_max + y_range * 5];
                % 数值标注放在柱顶，格式保留6位有效数字
                for k = 1:length(best_fitness_values)
                    text(app_data.compare_axes2, k, best_fitness_values(k) + y_range * 0.8, ...
                        sprintf('%.6f', best_fitness_values(k)), ...
                        'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
                        'FontSize', 9, 'FontWeight', 'bold', 'Color', 'k');
                end
                ylabel(app_data.compare_axes2, '最佳适应度值');
                title(app_data.compare_axes2, '最佳适应度对比');
            end
            
            update_status('对比分析完成');
            
        catch ME
            uialert(fig, ME.message, '对比分析出错');
        end
    end

    %% ========== 回调函数 ==========
    function process_data_callback(~, ~)
        try
            update_status('正在处理数据...');
            show_progress('数据处理中...');
            
            sample_length = app_data.sample_length_field.Value;
            write_log(sprintf('开始数据处理: 样本长度=%d', sample_length));
            
            original_dir = pwd;
            
            script_dir = fileparts(mfilename('fullpath'));
            project_base = fileparts(script_dir);
            workspace_base = fileparts(project_base);
            
            data_file_from_ui = '';
            if isfield(app_data, 'data_file_field') && ~isempty(app_data.data_file_field) && ~isempty(app_data.data_file_field.Value)
                data_file_from_ui = strtrim(app_data.data_file_field.Value);
            end
            if isempty(data_file_from_ui)
                data_file_from_ui = sprintf('data_total_%d.mat', sample_length);
            end
            
            candidate_data_files = {
                fullfile(project_base, '01_Data', data_file_from_ui), ...
                fullfile(workspace_base, '01_Data', data_file_from_ui), ...
                fullfile(project_base, data_file_from_ui), ...
                fullfile(workspace_base, data_file_from_ui), ...
                fullfile(project_base, '00_OCSSA-VMD-cnnbilstm轴承诊断', '①第一步：西储大学数据处理', data_file_from_ui), ...
                fullfile(original_dir, data_file_from_ui)
            };
            
            existing_data_file = '';
            for i = 1:numel(candidate_data_files)
                if exist(candidate_data_files{i}, 'file')
                    existing_data_file = candidate_data_files{i};
                    break;
                end
            end
            
            if ~isempty(existing_data_file)
                data_struct = load(existing_data_file);
                if isfield(data_struct, 'data')
                    app_data.processed_data = data_struct.data;
                else
                    fns = fieldnames(data_struct);
                    app_data.processed_data = data_struct.(fns{1});
                end
                
                result_text = {
                    '✓ 数据加载完成！'; ...
                    sprintf('转速: %d RPM', sample_length); ...
                    sprintf('数据文件: %s', existing_data_file); ...
                    sprintf('总样本数: %d', size(app_data.processed_data, 1)); ...
                    sprintf('样本长度: %d', size(app_data.processed_data, 2)); ...
                    ''; '可进行下一步特征提取'
                };
                app_data.data_result_text.Value = result_text;
                plot_data_samples();
                write_log(sprintf('数据加载完成: %s', existing_data_file));
            else
                script_dir_candidates = {
                    fullfile(project_base, '00_OCSSA-VMD-cnnbilstm轴承诊断', '①第一步：西储大学数据处理'), ...
                    fullfile(project_base, '①第一步：西储大学数据处理'), ...
                    fullfile(original_dir, '①第一步：西储大学数据处理')
                };
                
                data_script_dir = '';
                for i = 1:numel(script_dir_candidates)
                    if exist(script_dir_candidates{i}, 'dir')
                        data_script_dir = script_dir_candidates{i};
                        break;
                    end
                end
                
                if isempty(data_script_dir)
                    error('未找到数据处理脚本目录');
                end
                
                try
                    cd(data_script_dir);
                    script_name = sprintf('shujuchuli_%d', sample_length);
                    if exist([script_name, '.m'], 'file')
                        run([script_name, '.m']);
                    else
                        error('数据处理脚本不存在');
                    end
                    
                    generated_data_file = sprintf('data_total_%d.mat', sample_length);
                    generated_candidate_files = {
                        fullfile(data_script_dir, generated_data_file), ...
                        fullfile(project_base, '01_Data', generated_data_file), ...
                        fullfile(original_dir, generated_data_file)
                    };
                    
                    generated_existing = '';
                    for i = 1:numel(generated_candidate_files)
                        if exist(generated_candidate_files{i}, 'file')
                            generated_existing = generated_candidate_files{i};
                            break;
                        end
                    end
                    
                    if isempty(generated_existing)
                        error('数据文件未生成');
                    end
                    
                    data_struct = load(generated_existing);
                    if isfield(data_struct, 'data')
                        app_data.processed_data = data_struct.data;
                    else
                        fns = fieldnames(data_struct);
                        app_data.processed_data = data_struct.(fns{1});
                    end
                    
                    result_text = {
                        '✓ 数据处理完成！'; ...
                        sprintf('转速: %d RPM', sample_length); ...
                        sprintf('数据文件: %s', generated_existing); ...
                        sprintf('总样本数: %d', size(app_data.processed_data, 1)); ...
                        sprintf('样本长度: %d', size(app_data.processed_data, 2)); ...
                        ''; '可进行下一步特征提取'
                    };
                    app_data.data_result_text.Value = result_text;
                    plot_data_samples();
                    write_log(sprintf('数据处理完成: %s', generated_existing));
                catch ME
                    cd(original_dir);
                    rethrow(ME);
                end
                
                cd(original_dir);
            end
            
            hide_progress();
            update_status('数据处理完成');
        catch ME
            hide_progress();
            update_status(sprintf('数据处理失败: %s', ME.message));
            uialert(fig, ME.message, '数据处理错误');
        end
    end

    function check_existing_features(~, ~)
        % 获取脚本所在目录的父目录（项目根目录）
        script_dir = fileparts(mfilename('fullpath'));
        project_dir = fileparts(script_dir);  % 上一级目录
        feature_dir = fullfile(project_dir, '②第二步：OCSSA-VMD-特征提取', '1797');
        files_to_check = {'vmddata.mat', 'zuijiazhi.mat', 'quxian.mat'};
        
        status_text = {'=== 现有特征文件检查 ==='};
        for i = 1:length(files_to_check)
            file_path = fullfile(feature_dir, files_to_check{i});
            if exist(file_path, 'file')
                file_info = dir(file_path);
                status_text{end+1} = sprintf('✓ %s (%.1f KB)', files_to_check{i}, file_info.bytes/1024);
            else
                status_text{end+1} = sprintf('✗ %s (不存在)', files_to_check{i});
            end
        end
        
        if isfield(app_data, 'existing_status_text') && ~isempty(app_data.existing_status_text)
            app_data.existing_status_text.Value = status_text;
        end
    end

    function load_existing_features(~, ~)
        try
            update_status('正在选择特征文件夹...');
            
            % 获取脚本所在目录的父目录作为默认起始路径
            script_dir = fileparts(mfilename('fullpath'));
            project_base = fileparts(script_dir); % ...\414-OCSSA-VMD-cnnbilstm轴承诊断
            
            % 计算最外层根目录
            root_workspace_dir = fileparts(fileparts(project_base));
            
            % 智能查找 05_Results 目录作为默认路径
            % 优先查找最外层根目录下的 05_Results
            possible_roots = {
                fullfile(root_workspace_dir, '05_Results'),
                fullfile(project_base, '05_Results'), % 标准结构
                fullfile(fileparts(project_base), '05_Results'), % 上一级
                fullfile(pwd, '05_Results') % 当前目录
            };
            
            default_dir = '';
            for k = 1:length(possible_roots)
                if exist(possible_roots{k}, 'dir')
                    default_dir = possible_roots{k};
                    break;
                end
            end
            
            % 如果没找到 05_Results，则回退到旧的默认路径
            if isempty(default_dir)
                default_dir = fullfile(project_base, '②第二步：OCSSA-VMD-特征提取');
            end
            
            % 弹出文件夹选择对话框
            feature_dir = uigetdir(default_dir, '选择包含特征文件的文件夹');
            
            if feature_dir == 0
                update_status('已取消选择');
                return;
            end
            
            vmd_file = fullfile(feature_dir, 'vmddata.mat');
            param_file = fullfile(feature_dir, 'zuijiazhi.mat');
            curve_file = fullfile(feature_dir, 'quxian.mat');
            
            fprintf('\n[加载特征文件]\n');
            fprintf('  选择的目录: %s\n', feature_dir);
            
            if exist(vmd_file, 'file') && exist(param_file, 'file')
                % 加载特征数据
                fprintf('  加载 vmddata.mat...\n');
                vmd_struct = load(vmd_file);
                
                fprintf('  加载 zuijiazhi.mat...\n');
                param_struct = load(param_file);
                
                % 检查变量名
                if isfield(vmd_struct, 'vmddata')
                    app_data.vmd_features = vmd_struct.vmddata;
                else
                    % 尝试获取第一个变量
                    field_names = fieldnames(vmd_struct);
                    app_data.vmd_features = vmd_struct.(field_names{1});
                    fprintf('  注意: 使用变量名 %s 作为特征数据\n', field_names{1});
                end
                
                if isfield(param_struct, 'zuijiazhi')
                    app_data.optimization_params = param_struct.zuijiazhi;
                else
                    field_names = fieldnames(param_struct);
                    app_data.optimization_params = param_struct.(field_names{1});
                end
                
                % 打印数据信息
                fprintf('\n  [数据信息]\n');
                fprintf('  特征矩阵大小: %d x %d\n', size(app_data.vmd_features, 1), size(app_data.vmd_features, 2));
                fprintf('  标签列唯一值: %s\n', mat2str(unique(app_data.vmd_features(:, end))'));
                
                % 统计每个类别的样本数
                unique_labels = unique(app_data.vmd_features(:, end));
                fprintf('  各类别样本数:\n');
                for k = 1:length(unique_labels)
                    count = sum(app_data.vmd_features(:, end) == unique_labels(k));
                    fprintf('    类别 %d: %d 个样本\n', unique_labels(k), count);
                end
                
                % 加载优化曲线（如果存在）
                if exist(curve_file, 'file')
                    fprintf('  加载 quxian.mat...\n');
                    curve_struct = load(curve_file);
                    if isfield(curve_struct, 'quxian')
                        app_data.optimization_curves = curve_struct.quxian;
                    else
                        field_names = fieldnames(curve_struct);
                        app_data.optimization_curves = curve_struct.(field_names{1});
                    end
                end
                
                % 获取文件夹名称用于显示
                [~, folder_name] = fileparts(feature_dir);
                
                % 显示加载结果
                result_text = {
                    '=== 已加载特征文件 ===';
                    sprintf('来源文件夹: %s', folder_name);
                    sprintf('特征文件: vmddata.mat');
                    sprintf('参数文件: zuijiazhi.mat');
                    sprintf('特征维度: %d', size(app_data.vmd_features, 2) - 1);
                    sprintf('总样本数: %d', size(app_data.vmd_features, 1));
                    sprintf('故障类型数: %d', length(unique(app_data.vmd_features(:, end))));
                    '';
                    '最优VMD参数（第一类）:';
                    sprintf('  α值: %d', app_data.optimization_params(1, 1));
                    sprintf('  K值: %d', app_data.optimization_params(1, 2));
                    sprintf('  最佳IMF: %d', app_data.optimization_params(1, 3));
                    '';
                    '✓ 可直接进行模型训练！'
                };
                
                % 尝试加载粗分类器
                coarse_classifier_file = fullfile(feature_dir, 'coarse_classifier.mat');
                if exist(coarse_classifier_file, 'file')
                    fprintf('  加载 coarse_classifier.mat...\n');
                    try
                        coarse_struct = load(coarse_classifier_file);
                        if isfield(coarse_struct, 'coarse_classifier')
                            app_data.coarse_classifier = coarse_struct.coarse_classifier;
                            fprintf('  ✓ 粗分类器加载成功\n');
                            result_text{end+1} = '✓ 粗分类器: 已加载';
                            
                            % 加载归一化参数（粗分类器专用，不覆盖精确模型的inputps）
                            if isfield(coarse_struct, 'inputps')
                                app_data.coarse_inputps = coarse_struct.inputps;
                                fprintf('  ✓ 粗分类器归一化参数加载成功 (维度: %d)\n', length(coarse_struct.inputps.xmax));
                            else
                                fprintf('  注意: 未找到归一化参数，将使用简单归一化\n');
                            end
                        end
                    catch ME
                        fprintf('  警告: 粗分类器加载失败: %s\n', ME.message);
                        app_data.coarse_classifier = [];
                        result_text{end+1} = '⚠ 粗分类器: 加载失败';
                    end
                else
                    fprintf('  注意: 未找到粗分类器文件\n');
                    app_data.coarse_classifier = [];
                    result_text{end+1} = '⚠ 粗分类器: 未找到';
                end
                
                % 尝试加载精确模型的归一化参数（fine_model.mat）
                fine_model_file = fullfile(feature_dir, 'fine_model.mat');
                if exist(fine_model_file, 'file')
                    try
                        fine_struct = load(fine_model_file);
                        if isfield(fine_struct, 'inputps')
                            app_data.inputps = fine_struct.inputps;
                            fprintf('  ✓ 精确模型归一化参数加载成功 (维度: %d)\n', length(fine_struct.inputps.xmax));
                            result_text{end+1} = sprintf('✓ 精确模型归一化参数: %d维', length(fine_struct.inputps.xmax));
                        end
                        if isfield(fine_struct, 'trained_model')
                            app_data.trained_model = fine_struct.trained_model;
                            fprintf('  ✓ 精确模型加载成功\n');
                            result_text{end+1} = '✓ 精确模型: 已加载';
                        end
                    catch ME2
                        fprintf('  注意: 精确模型加载失败: %s\n', ME2.message);
                    end
                end
                
                app_data.vmd_result_text.Value = result_text;
                
                % 绘制优化曲线和特征分布
                plot_loaded_curves();
                plot_feature_distribution();
                
                fprintf('\n  ✓ 特征文件加载完成!\n\n');
                update_status(sprintf('已加载: %s', folder_name));
                write_log(sprintf('已成功加载特征文件，来源: %s', feature_dir));
            else
                fprintf('  ✗ 未找到特征文件!\n');
                missing_files = {};
                if ~exist(vmd_file, 'file')
                    missing_files{end+1} = 'vmddata.mat';
                end
                if ~exist(param_file, 'file')
                    missing_files{end+1} = 'zuijiazhi.mat';
                end
                uialert(fig, sprintf('所选文件夹缺少必要文件:\n%s', strjoin(missing_files, '\n')), '文件不完整');
                update_status('特征文件不完整');
            end
        catch ME
            fprintf('  ✗ 加载失败: %s\n', ME.message);
            update_status(sprintf('加载特征文件失败: %s', ME.message));
            uialert(fig, ME.message, '加载错误');
        end
    end

    function strategy_changed_callback(~, ~)
        strategy = app_data.strategy_dropdown.Value;
        
        if strcmp(strategy, '智能优化 (Smart)')
            % Show Optimization params
            app_data.iter_label.Visible = 'on';
            app_data.max_iter_field.Visible = 'on';
            app_data.pop_label.Visible = 'on';
            app_data.pop_size_field.Visible = 'on';
            
            % Hide Fixed params
            app_data.alpha_label.Visible = 'off';
            app_data.alpha_field.Visible = 'off';
            app_data.k_label.Visible = 'off';
            app_data.k_field.Visible = 'off';
            
        else % Preset or Manual
            % Hide Optimization params
            app_data.iter_label.Visible = 'off';
            app_data.max_iter_field.Visible = 'off';
            app_data.pop_label.Visible = 'off';
            app_data.pop_size_field.Visible = 'off';
            
            % Show Fixed params
            app_data.alpha_label.Visible = 'on';
            app_data.alpha_field.Visible = 'on';
            app_data.k_label.Visible = 'on';
            app_data.k_field.Visible = 'on';
            
            % Trigger algo change to update values if in Preset mode
            algo_changed_callback();
        end
    end

    function algo_changed_callback(~, ~)
        strategy = app_data.strategy_dropdown.Value;
        algo = app_data.algo_dropdown.Value;
        
        if strcmp(strategy, '预设参数 (Preset)')
            % Set representative values based on algo
            switch algo
                case 'OCSSA'
                    app_data.alpha_field.Value = 2350;
                    app_data.k_field.Value = 10;
                case 'GWO'
                    app_data.alpha_field.Value = 2300;
                    app_data.k_field.Value = 10;
                case 'SSA'
                    app_data.alpha_field.Value = 2200;
                    app_data.k_field.Value = 10;
            end
            % Disable editing in Preset mode? Maybe better to keep editable so user sees value.
        elseif strcmp(strategy, '手动输入 (Manual)')
            % Do nothing, let user edit
        end
    end

    function extract_features_callback(~, ~)
        try
            % 立即输出到命令行
            fprintf('\n');
            fprintf('╔══════════════════════════════════════════════════════════╗\n');
            fprintf('║           OCSSA-VMD 特征提取已启动                        ║\n');
            fprintf('╚══════════════════════════════════════════════════════════╝\n');
            fprintf('时间: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
            drawnow;  % 强制刷新输出
            
            update_status('正在进行OCSSA-VMD特征提取（请查看命令行窗口）...');
            drawnow;  % 强制刷新GUI
            
            max_iter = app_data.max_iter_field.Value;
            pop_size = app_data.pop_size_field.Value;
            fitness_func = app_data.fitness_dropdown.Value;
            strategy = app_data.strategy_dropdown.Value;
            
            manual_alpha = [];
            manual_k = [];
            mode = 'smart';
            
            if strcmp(strategy, '智能优化 (Smart)')
                mode = 'smart';
                fprintf('\n[参数设置] 模式: 智能优化\n');
                fprintf('  最大迭代次数: %d\n', max_iter);
                fprintf('  种群规模: %d\n', pop_size);
                write_log(sprintf('模式: 智能优化, 迭代=%d, 种群=%d', max_iter, pop_size));
            elseif strcmp(strategy, '预设参数 (Preset)')
                mode = 'preset';
                manual_alpha = app_data.alpha_field.Value;
                manual_k = app_data.k_field.Value;
                fprintf('\n[参数设置] 模式: 预设参数\n');
                fprintf('  Alpha: %d\n', manual_alpha);
                fprintf('  K: %d\n', manual_k);
                write_log(sprintf('模式: 预设参数, Alpha=%d, K=%d', manual_alpha, manual_k));
            else % 手动输入 (Manual)
                mode = 'manual';
                manual_alpha = app_data.alpha_field.Value;
                manual_k = app_data.k_field.Value;
                fprintf('\n[参数设置] 模式: 手动输入\n');
                fprintf('  Alpha: %d\n', manual_alpha);
                fprintf('  K: %d\n', manual_k);
                write_log(sprintf('模式: 手动输入, Alpha=%d, K=%d', manual_alpha, manual_k));
            end
            
            fprintf('  适应度函数: %s\n', fitness_func);
            fprintf('\n正在加载数据并处理，请稍候...\n');
            drawnow;
            
            % 获取当前算法名称
            algo_name = app_data.algo_dropdown.Value;
            
            [vmd_features, optimization_results] = perform_feature_extraction_internal(max_iter, pop_size, fitness_func, mode, manual_alpha, manual_k, algo_name);
            
            app_data.vmd_features = vmd_features;
            app_data.optimization_curves = optimization_results.all_curves;
            app_data.optimization_params = optimization_results.all_parameters;
            
            % 训练粗分类器（用于两阶段诊断）
            fprintf('\n训练粗分类器（用于两阶段诊断）...\n');
            try
                % 加载原始数据 - 使用多种路径尝试
                script_dir = fileparts(mfilename('fullpath'));
                fprintf('[调试] script_dir = %s\n', script_dir);
                
                % 尝试多个可能的路径
                possible_roots = {
                    fileparts(script_dir);  % 向上一级 (414...)
                    fileparts(fileparts(script_dir));  % 向上两级
                    pwd  % 当前工作目录
                };
                
                data_file = '';
                project_root = '';
                
                for i = 1:length(possible_roots)
                    test_file = fullfile(possible_roots{i}, '01_Data', 'data_total_1797.mat');
                    fprintf('[调试] 尝试路径 %d: %s\n', i, test_file);
                    if exist(test_file, 'file')
                        data_file = test_file;
                        project_root = possible_roots{i};
                        fprintf('[调试] ✓ 找到数据文件！\n');
                        break;
                    end
                end
                
                if ~isempty(data_file) && exist(data_file, 'file')
                    fprintf('正在加载原始数据: %s\n', data_file);
                    data_struct = load(data_file);
                    data = data_struct.data;
                    fprintf('数据加载成功，开始训练粗分类器...\n');
                    [app_data.coarse_classifier, coarse_inputps] = TrainCoarseClassifier(data, vmd_features);
                    fprintf('粗分类器训练完成！\n');
                    
                    % 保存粗分类器和归一化参数到结果目录（按模式分类）
                    algo_name = app_data.algo_dropdown.Value;
                    save_dir = fullfile(project_root, '05_Results', [algo_name, '_Result'], mode);
                    if ~exist(save_dir, 'dir')
                        mkdir(save_dir);
                    end
                    coarse_classifier_file = fullfile(save_dir, 'coarse_classifier.mat');
                    coarse_classifier = app_data.coarse_classifier;
                    inputps = coarse_inputps;  % 保存粗分类器的归一化参数
                    save(coarse_classifier_file, 'coarse_classifier', 'inputps');  % 直接覆盖，同时保存归一化参数
                    fprintf('粗分类器和归一化参数已保存至: %s\n', coarse_classifier_file);
                    app_data.coarse_inputps = coarse_inputps;  % 单独保存粗分类器归一化参数
                else
                    fprintf('警告: 未找到原始数据文件，跳过粗分类器训练\n');
                    app_data.coarse_classifier = [];
                end
            catch ME
                fprintf('警告: 粗分类器训练失败: %s\n', ME.message);
                app_data.coarse_classifier = [];
            end
            
            % 构建结果文本
            coarse_status = '未训练';
            if ~isempty(app_data.coarse_classifier)
                coarse_status = '已训练';
            end
            
            result_text = {
                '=== VMD参数优化完成 ===';
                sprintf('最优α值: %d', optimization_results.best_alpha);
                sprintf('最优K值: %d', optimization_results.best_k);
                sprintf('最佳IMF索引: %d', optimization_results.best_idx);
                '';
                sprintf('特征维度: %d', size(vmd_features, 2) - 1);
                sprintf('总样本数: %d', size(vmd_features, 1));
                '';
                '✓ 精确模型特征提取完成！';
                sprintf('✓ 粗分类器: %s', coarse_status);
                '✓ 可进行模型训练！'
            };
            app_data.vmd_result_text.Value = result_text;
            
            plot_loaded_curves();
            plot_feature_distribution();
            
            fprintf('\n╔══════════════════════════════════════════════════════════╗\n');
            fprintf('║           特征提取完成！                                   ║\n');
            fprintf('╚══════════════════════════════════════════════════════════╝\n\n');
            
            update_status('特征提取完成');
        catch ME
            fprintf('\n[错误] 特征提取失败: %s\n', ME.message);
            update_status(sprintf('特征提取失败: %s', ME.message));
            uialert(fig, ME.message, '特征提取错误');
        end
    end

    function train_model_callback(~, ~)
        try
            % 检查特征数据
            if isempty(app_data.vmd_features)
                uialert(fig, '请先完成特征提取或加载现有特征！', '提示');
                return;
            end
            
            % 调试信息：显示当前特征数据状态
            fprintf('\n[调试] 特征数据检查:\n');
            fprintf('  特征矩阵大小: %d x %d\n', size(app_data.vmd_features, 1), size(app_data.vmd_features, 2));
            fprintf('  标签列（最后一列）唯一值: %s\n', mat2str(unique(app_data.vmd_features(:, end))'));
            
            update_status('正在训练CNN-BiLSTM模型（请查看命令行窗口）...');
            drawnow;  % 强制刷新GUI
            
            epochs = app_data.epochs_field.Value;
            learning_rate = app_data.learning_rate_field.Value;
            lstm_units = app_data.lstm_units_field.Value;
            
            write_log(sprintf('参数: 轮数=%d, 学习率=%.3f, LSTM单元=%d', epochs, learning_rate, lstm_units));
            
            % 获取当前算法名称
            algorithm_name = app_data.algo_dropdown.Value;
            
            % 获取当前模式（smart/manual）
            if isfield(app_data, 'mode_group') && ~isempty(app_data.mode_group.SelectedObject)
                if strcmp(app_data.mode_group.SelectedObject.Text, '智能模式')
                    mode = 'smart';
                else
                    mode = 'manual';
                end
            else
                mode = 'smart';  % 默认智能模式
            end
            
            % 直接在这里执行训练，使用app_data.vmd_features
            [trained_model, training_info, inputps] = perform_model_training_internal(epochs, learning_rate, lstm_units, app_data.vmd_features, algorithm_name, mode);
            
            app_data.trained_model = trained_model;
            app_data.training_info = training_info;
            app_data.inputps = inputps;
            
            % 自动保存精确模型到对应算法目录
            try
                script_dir = fileparts(mfilename('fullpath'));
                project_root = fileparts(script_dir);
                
                save_dir = fullfile(project_root, '05_Results', [algorithm_name, '_Result'], mode);
                
                if exist(save_dir, 'dir')
                    save_file = fullfile(save_dir, 'fine_model.mat');
                    save(save_file, 'trained_model', 'training_info', 'inputps');
                    fprintf('\n✓ 精确模型已自动保存至: %s\n', save_file);
                    write_log(sprintf('精确模型已保存至: %s', save_file));
                else
                    fprintf('\n⚠ 警告: 保存目录不存在: %s\n', save_dir);
                    write_log(sprintf('警告: 无法保存模型，目录不存在: %s', save_dir));
                end
            catch save_err
                fprintf('\n⚠ 警告: 自动保存模型失败: %s\n', save_err.message);
                write_log(sprintf('警告: 自动保存模型失败: %s', save_err.message));
            end
            
            result_text = {
                '=== 模型训练完成 ===';
                sprintf('训练时间: %.2f秒', training_info.training_time);
                sprintf('测试准确率: %.2f%%', training_info.accuracy * 100);
                sprintf('训练样本数: %d', training_info.train_samples);
                sprintf('测试样本数: %d', training_info.test_samples);
                '';
                '性能指标:';
                sprintf('平均精确率: %.4f', training_info.avg_precision);
                sprintf('平均召回率: %.4f', training_info.avg_recall);
                sprintf('平均F1分数: %.4f', training_info.avg_f1);
                ''; '✓ 可进行故障诊断！';
                '✓ 模型已自动保存！'
            };
            app_data.training_info_text.Value = result_text;
            
            plot_training_results(training_info);
            
            update_status('模型训练完成并已保存');
            write_log('模型训练完成并已保存');
        catch ME
            update_status(sprintf('模型训练失败: %s', ME.message));
            write_log(sprintf('模型训练错误: %s', ME.message));
            uialert(fig, ME.message, '模型训练错误');
        end
    end

    function select_test_data_callback(~, ~)
        fprintf('\n=== [调试] 开始选择测试数据 ===\n');
        try
            update_status('正在选择测试数据...');
            
            % 获取脚本所在目录的父目录作为默认起始路径
            fprintf('[调试] 步骤1: 获取默认路径\n');
            script_dir = fileparts(mfilename('fullpath'));
            fprintf('[调试] script_dir = %s\n', script_dir);
            project_dir = fileparts(script_dir);
            fprintf('[调试] project_dir = %s\n', project_dir);
            
            % 优先使用最外层根目录的 01_Data/GZZD数据
            root_dir = fileparts(fileparts(project_dir));
            default_dir = fullfile(root_dir, '01_Data', 'GZZD数据');
            
            % 如果不存在，尝试项目内的路径
            if ~exist(default_dir, 'dir')
                default_dir = fullfile(project_dir, '01_Data', 'GZZD数据');
            end
            
            % 如果还不存在，尝试旧路径（向后兼容）
            if ~exist(default_dir, 'dir')
                default_dir = fullfile(project_dir, '①第一步：西储大学数据处理', 'GZZD数据');
            end
            
            fprintf('[调试] default_dir = %s\n', default_dir);
            
            % 弹出文件夹选择对话框
            fprintf('[调试] 步骤2: 弹出文件夹选择对话框\n');
            test_data_dir = uigetdir(default_dir, '选择包含测试数据的文件夹');
            fprintf('[调试] 用户选择的路径: %s\n', char(test_data_dir));
            
            if test_data_dir == 0
                fprintf('[调试] 用户取消了选择\n');
                update_status('已取消选择');
                return;
            end
            
            % 查找测试数据文件
            fprintf('[调试] 步骤3: 扫描.mat文件\n');
            search_pattern = fullfile(test_data_dir, '*.mat');
            fprintf('[调试] 搜索模式: %s\n', search_pattern);
            
            test_files = dir(search_pattern);
            fprintf('[调试] dir()函数执行完成\n');
            fprintf('[调试] 返回的结构体类型: %s\n', class(test_files));
            fprintf('[调试] 结构体大小: %d\n', length(test_files));
            
            if ~isempty(test_files)
                fprintf('[调试] 结构体字段名: %s\n', strjoin(fieldnames(test_files), ', '));
                for i = 1:min(3, length(test_files))  % 只显示前3个
                    fprintf('[调试] 文件%d结构体内容:\n', i);
                    disp(test_files(i));
                end
            end
            
            if isempty(test_files)
                fprintf('[调试] 未找到.mat文件\n');
                uialert(fig, '所选文件夹中未找到.mat测试数据文件！', '文件不存在');
                update_status('未找到测试数据');
                return;
            end
            
            % 保存测试数据路径信息
            fprintf('[调试] 步骤4: 保存数据到app_data\n');
            app_data.test_data_dir = test_data_dir;
            app_data.test_files = test_files;
            fprintf('[调试] 数据保存完成\n');
            
            % 获取文件夹名称用于显示
            [~, folder_name] = fileparts(test_data_dir);
            fprintf('[调试] 文件夹名称: %s\n', folder_name);
            
            % 更新显示信息（检查字段是否存在）
            fprintf('[调试] 步骤5: 更新UI显示\n');
            if isfield(app_data, 'test_data_info')
                fprintf('[调试] test_data_info字段存在\n');
                if isvalid(app_data.test_data_info)
                    fprintf('[调试] test_data_info组件有效\n');
                    app_data.test_data_info.Text = sprintf('已选择: %s (%d个文件)', folder_name, length(test_files));
                    app_data.test_data_info.FontColor = [0, 0.6, 0];  % 绿色表示成功
                    fprintf('[调试] UI更新完成\n');
                else
                    fprintf('[调试] test_data_info组件无效\n');
                end
            else
                fprintf('[调试] test_data_info字段不存在\n');
            end
            
            fprintf('\n[测试数据选择]\n');
            fprintf('  选择的目录: %s\n', test_data_dir);
            fprintf('  找到 %d 个.mat文件:\n', length(test_files));
            for i = 1:length(test_files)
                fprintf('    %d. %s\n', i, test_files(i).name);
            end
            
            update_status(sprintf('已选择测试数据: %s', folder_name));
            write_log(sprintf('已选择测试数据文件夹: %s', test_data_dir));
            fprintf('[调试] 选择测试数据完成\n');
            
        catch ME
            fprintf('[调试] 捕获到错误:\n');
            fprintf('  错误消息: %s\n', ME.message);
            fprintf('  错误标识: %s\n', ME.identifier);
            if ~isempty(ME.stack)
                fprintf('  错误位置: %s (第%d行)\n', ME.stack(1).name, ME.stack(1).line);
                fprintf('  完整堆栈:\n');
                for i = 1:length(ME.stack)
                    fprintf('    %d. %s (第%d行)\n', i, ME.stack(i).name, ME.stack(i).line);
                end
            end
            fprintf('  ✗ 选择失败: %s\n', ME.message);
            update_status(sprintf('选择测试数据失败: %s', ME.message));
            uialert(fig, ME.message, '选择错误');
        end
        fprintf('=== [调试] 选择测试数据结束 ===\n\n');
    end

    function diagnose_callback(~, ~)
        fprintf('\n=== [调试] 开始故障诊断 ===\n');
        try
            fprintf('[调试] 步骤1: 检查训练模型\n');
            if isempty(app_data.trained_model)
                fprintf('[调试] 训练模型为空\n');
                uialert(fig, '请先完成模型训练！', '提示');
                return;
            end
            fprintf('[调试] 训练模型存在\n');
            
            fprintf('[调试] 步骤2: 检查测试数据目录\n');
            if ~isfield(app_data, 'test_data_dir') || isempty(app_data.test_data_dir)
                fprintf('[调试] 测试数据目录不存在或为空\n');
                uialert(fig, '请先选择测试数据文件夹！', '提示');
                return;
            end
            fprintf('[调试] 测试数据目录: %s\n', app_data.test_data_dir);
            
            fprintf('[调试] 步骤3: 检查测试文件信息\n');
            if ~isfield(app_data, 'test_files')
                fprintf('[调试] test_files字段不存在\n');
                uialert(fig, '测试文件信息丢失，请重新选择测试数据文件夹！', '提示');
                return;
            end
            if isempty(app_data.test_files)
                fprintf('[调试] test_files为空\n');
                uialert(fig, '测试文件信息丢失，请重新选择测试数据文件夹！', '提示');
                return;
            end
            fprintf('[调试] test_files存在，类型: %s，长度: %d\n', class(app_data.test_files), length(app_data.test_files));
            
            update_status('正在进行故障诊断...');
            
            % 安全地获取文件名列表
            fprintf('[调试] 步骤4: 获取文件名列表\n');
            try
                fprintf('[调试] 检查test_files结构\n');
                fprintf('[调试] isstruct(app_data.test_files) = %d\n', isstruct(app_data.test_files));
                
                if isstruct(app_data.test_files)
                    fprintf('[调试] test_files是结构体\n');
                    field_names = fieldnames(app_data.test_files);
                    fprintf('[调试] 结构体字段: %s\n', strjoin(field_names, ', '));
                    
                    if isfield(app_data.test_files, 'name')
                        fprintf('[调试] name字段存在\n');
                        file_names = {app_data.test_files.name};
                        fprintf('[调试] 成功获取文件名列表，数量: %d\n', length(file_names));
                        for i = 1:min(3, length(file_names))
                            fprintf('[调试] 文件%d: %s\n', i, file_names{i});
                        end
                    else
                        fprintf('[调试] name字段不存在！\n');
                        error('测试文件结构格式错误：缺少name字段');
                    end
                else
                    fprintf('[调试] test_files不是结构体！\n');
                    error('测试文件结构格式错误：不是结构体');
                end
            catch ME_inner
                fprintf('[调试] 获取文件名失败: %s\n', ME_inner.message);
                fprintf('[调试] 尝试重新扫描文件夹\n');
                % 重新扫描文件夹
                test_files = dir(fullfile(app_data.test_data_dir, '*.mat'));
                if isempty(test_files)
                    fprintf('[调试] 重新扫描后仍未找到文件\n');
                    uialert(fig, '测试数据文件夹中没有找到.mat文件！', '错误');
                    return;
                end
                fprintf('[调试] 重新扫描成功，找到%d个文件\n', length(test_files));
                app_data.test_files = test_files;
                file_names = {test_files.name};
            end
            
            % 让用户选择具体的测试文件
            fprintf('[调试] 步骤5: 弹出文件选择对话框\n');
            [selection, ok] = listdlg('PromptString', '选择要诊断的测试文件:', ...
                                     'SelectionMode', 'single', ...
                                     'ListString', file_names, ...
                                     'ListSize', [300, 200]);
            
            fprintf('[调试] 对话框返回: selection=%s, ok=%d\n', mat2str(selection), ok);
            
            if ~ok
                fprintf('[调试] 用户取消了文件选择\n');
                update_status('已取消诊断');
                return;
            end
            
            fprintf('[调试] 步骤6: 处理选中的文件\n');
            selected_file = app_data.test_files(selection).name;
            test_file_path = fullfile(app_data.test_data_dir, selected_file);
            fprintf('[调试] 选中文件: %s\n', selected_file);
            fprintf('[调试] 完整路径: %s\n', test_file_path);
            
            fprintf('\n[故障诊断]\n');
            fprintf('  测试文件: %s\n', selected_file);
            
            % 加载测试数据
            fprintf('[调试] 步骤7: 加载测试数据\n');
            test_data_struct = load(test_file_path);
            fprintf('[调试] 文件加载成功\n');
            field_names = fieldnames(test_data_struct);
            fprintf('[调试] 数据字段: %s\n', strjoin(field_names, ', '));
            
            selected_field = '';
            for i = 1:length(field_names)
                if contains(field_names{i}, '_DE_time') || contains(field_names{i}, 'DE_time')
                    selected_field = field_names{i};
                    break;
                end
            end
            if isempty(selected_field)
                for i = 1:length(field_names)
                    if contains(field_names{i}, '_FE_time') || contains(field_names{i}, 'FE_time')
                        selected_field = field_names{i};
                        break;
                    end
                end
            end
            if isempty(selected_field)
                for i = 1:length(field_names)
                    val = test_data_struct.(field_names{i});
                    if isnumeric(val) && isvector(val)
                        selected_field = field_names{i};
                        break;
                    end
                end
            end
            if isempty(selected_field)
                selected_field = field_names{1};
            end
            
            fprintf('[调试] 选用数据字段: %s\n', selected_field);
            test_data = test_data_struct.(selected_field);
            test_data = test_data(:);
            fprintf('[调试] 测试数据大小: %s\n', mat2str(size(test_data)));
            
            % 执行诊断
            fprintf('[调试] 步骤8: 执行诊断\n');
            
            % 尝试获取或计算归一化参数
            inputps = [];
            if isfield(app_data, 'inputps') && ~isempty(app_data.inputps)
                inputps = app_data.inputps;
                fprintf('[调试] 使用已保存的归一化参数\n');
            elseif isfield(app_data, 'vmd_features') && ~isempty(app_data.vmd_features)
                 % 使用特征数据计算 (假设最后一列是标签)
                 try
                     num_cols = size(app_data.vmd_features, 2);
                     if num_cols >= 2
                        feat_cols = 1:(num_cols-1); % 默认为除了最后一列的所有列
                        if length(feat_cols) > 9
                            feat_cols = 1:9; % 限制为前9个特征 (如果列数异常多)
                        end
                        
                        fprintf('[调试] 未找到归一化参数，正在从特征数据重新计算 (使用列 %s)...\n', mat2str(feat_cols));
                        [~, inputps] = mapminmax(app_data.vmd_features(:, feat_cols)');
                        app_data.inputps = inputps;
                        fprintf('[调试] 已从现有特征数据重新计算归一化参数\n');
                     end
                 catch
                     fprintf('[调试] 计算归一化参数失败\n');
                 end
            else
                fprintf('[调试] [警告] 无法获取归一化参数！(未训练且无特征数据)\n');
                % 尝试加载默认特征文件
                try
                    script_dir = fileparts(mfilename('fullpath'));
                    project_dir = fileparts(script_dir);
                    feature_file = fullfile(project_dir, '②第二步：OCSSA-VMD-特征提取', '1797', 'vmddata.mat');
                    if exist(feature_file, 'file')
                        fprintf('[调试] 尝试加载默认特征文件: %s\n', feature_file);
                        tmp = load(feature_file);
                        if isfield(tmp, 'vmddata') && size(tmp.vmddata, 2) >= 2
                             num_cols = size(tmp.vmddata, 2);
                             feat_cols = 1:(num_cols-1);
                             if length(feat_cols) > 9
                                feat_cols = 1:9;
                             end
                            [~, inputps] = mapminmax(tmp.vmddata(:, feat_cols)');
                            app_data.inputps = inputps;
                            fprintf('[调试] 从默认文件加载并计算参数成功 (维度: %d)\n', length(feat_cols));
                        end
                    end
                catch
                end
            end
            
            % 获取诊断模式
            diagnosis_mode = app_data.diagnosis_mode_dropdown.Value;
            fprintf('[调试] 诊断模式: %s\n', diagnosis_mode);
            
            % 根据模式执行诊断
            if strcmp(diagnosis_mode, '两阶段诊断')
                fprintf('[调试] 使用两阶段诊断法\n');
                
                % 检查必要的组件
                if isempty(app_data.coarse_classifier)
                    fprintf('[警告] 粗分类器未训练，回退到标准诊断\n');
                    app_data.diagnosis_status.Text = '警告: 粗分类器未训练，使用标准诊断';
                    diagnosis_result = perform_diagnosis_with_file(selected_file, test_data, app_data.trained_model, inputps);
                elseif isempty(app_data.optimization_params)
                    fprintf('[警告] VMD优化参数未找到，回退到标准诊断\n');
                    app_data.diagnosis_status.Text = '警告: 缺少VMD参数，使用标准诊断';
                    diagnosis_result = perform_diagnosis_with_file(selected_file, test_data, app_data.trained_model, inputps);
                else
                    % 执行两阶段诊断
                    fprintf('[调试] 开始两阶段诊断...\n');
                    coarse_inputps = [];
                    if isfield(app_data, 'coarse_inputps')
                        coarse_inputps = app_data.coarse_inputps;
                    end
                    diagnosis_result = TwoStageDiagnosisModule(test_data, ...
                        app_data.coarse_classifier, ...
                        app_data.trained_model, ...
                        app_data.optimization_params, ...
                        inputps, ...
                        selected_file, ...
                        coarse_inputps);
                    app_data.diagnosis_status.Text = '两阶段诊断完成';
                end
            else
                fprintf('[调试] 使用标准诊断法\n');
                diagnosis_result = perform_diagnosis_with_file(selected_file, test_data, app_data.trained_model, inputps);
                app_data.diagnosis_status.Text = '标准诊断完成';
            end
            
            fprintf('[调试] 诊断完成\n');
            
            % 构建结果文本
            if strcmp(diagnosis_mode, '两阶段诊断') && isfield(diagnosis_result, 'coarse_top_k')
                % 两阶段诊断的详细结果
                result_text = {
                    '=== 两阶段故障诊断结果 ===';
                    sprintf('测试文件: %s', selected_file);
                    '';
                    '【阶段1】粗分类结果:';
                    sprintf('  Top-%d候选:', length(diagnosis_result.coarse_top_k));
                };
                
                class_names = {'正常', '内圈0.007', '滚动体0.007', '外圈0.007', ...
                              '内圈0.014', '滚动体0.014', '外圈0.014', ...
                              '内圈0.021', '滚动体0.021', '外圈0.021'};
                
                for i = 1:length(diagnosis_result.coarse_top_k)
                    idx = diagnosis_result.coarse_top_k(i);
                    result_text{end+1} = sprintf('    %d. %s (%.2f%%)', i, class_names{idx}, diagnosis_result.coarse_probs(i)*100);
                end
                
                result_text{end+1} = '';
                result_text{end+1} = '【阶段2】精确诊断结果:';
                result_text{end+1} = sprintf('  最终诊断: %s', diagnosis_result.predicted_class);
                result_text{end+1} = sprintf('  置信度: %.2f%% (%s)', diagnosis_result.confidence * 100, diagnosis_result.confidence_level);
                result_text{end+1} = '';
                result_text{end+1} = '各类别概率:';
                
                for i = 1:length(class_names)
                    result_text{end+1} = sprintf('  %s: %.3f', class_names{i}, diagnosis_result.probabilities(i));
                end
            else
                % 标准诊断结果
                result_text = {
                    '=== 故障诊断结果 ===';
                    sprintf('测试文件: %s', selected_file);
                    sprintf('诊断结果: %s', diagnosis_result.predicted_class);
                    sprintf('置信度: %.2f%%', diagnosis_result.confidence * 100);
                    '';
                    '各类别概率:';
                    sprintf('正常: %.3f', diagnosis_result.probabilities(1));
                    sprintf('内圈0.007: %.3f', diagnosis_result.probabilities(2));
                    sprintf('滚动体0.007: %.3f', diagnosis_result.probabilities(3));
                    sprintf('外圈0.007: %.3f', diagnosis_result.probabilities(4));
                    sprintf('内圈0.014: %.3f', diagnosis_result.probabilities(5));
                    sprintf('滚动体0.014: %.3f', diagnosis_result.probabilities(6));
                    sprintf('外圈0.014: %.3f', diagnosis_result.probabilities(7));
                    sprintf('内圈0.021: %.3f', diagnosis_result.probabilities(8));
                    sprintf('滚动体0.021: %.3f', diagnosis_result.probabilities(9));
                    sprintf('外圈0.021: %.3f', diagnosis_result.probabilities(10))
                };
            end
            
            % 安全地更新诊断文本
            fprintf('[调试] 步骤9: 更新UI显示\n');
            if isfield(app_data, 'diagnosis_text') && isvalid(app_data.diagnosis_text)
                app_data.diagnosis_text.Value = result_text;
                fprintf('[调试] 诊断文本更新成功\n');
            else
                fprintf('[调试] 诊断文本组件无效\n');
            end
            
            plot_diagnosis_results(diagnosis_result);
            update_status('故障诊断完成');
            fprintf('[调试] 故障诊断流程完成\n');
            
        catch ME
            fprintf('[调试] 捕获到错误:\n');
            fprintf('  错误消息: %s\n', ME.message);
            fprintf('  错误标识: %s\n', ME.identifier);
            if ~isempty(ME.stack)
                fprintf('  错误位置: %s (第%d行)\n', ME.stack(1).name, ME.stack(1).line);
                fprintf('  完整堆栈:\n');
                for i = 1:length(ME.stack)
                    fprintf('    %d. %s (第%d行)\n', i, ME.stack(i).name, ME.stack(i).line);
                end
            end
            fprintf('诊断错误详情: %s\n', ME.message);
            update_status(sprintf('故障诊断失败: %s', ME.message));
            uialert(fig, ME.message, '故障诊断错误');
        end
    end

    function save_results_callback(~, ~)
        try
            update_status('正在保存所有结果...');
            timestamp = datestr(now, 'yyyymmdd_HHMMSS');
            result_file = sprintf('VMD_CNN_LSTM_Results_%s.txt', timestamp);
            
            fid = fopen(result_file, 'w');
            if fid ~= -1
                fprintf(fid, '=== VMD-CNN-LSTM故障诊断系统结果 ===\n');
                fprintf(fid, '生成时间: %s\n\n', datestr(now));
                
                if ~isempty(app_data.training_info)
                    fprintf(fid, '模型训练结果:\n');
                    fprintf(fid, '  测试准确率: %.2f%%\n', app_data.training_info.accuracy * 100);
                    fprintf(fid, '  平均F1分数: %.4f\n', app_data.training_info.avg_f1);
                end
                fclose(fid);
                
                update_status(sprintf('结果已保存到: %s', result_file));
                uialert(fig, sprintf('结果已保存到:\n%s', result_file), '保存完成');
            end
        catch ME
            update_status(sprintf('保存失败: %s', ME.message));
            uialert(fig, ME.message, '保存错误');
        end
    end

    %% ========== 可视化函数 ==========
    function plot_data_samples()
        if ~isempty(app_data.processed_data)
            cla(app_data.data_axes);
            sample_data = app_data.processed_data(1:min(5, size(app_data.processed_data, 1)), 1:min(1000, end));
            plot(app_data.data_axes, sample_data');
            title(app_data.data_axes, '数据样本');
            xlabel(app_data.data_axes, '采样点');
            ylabel(app_data.data_axes, '幅值');
        end
    end

    function plot_loaded_curves()
        % 绘制优化曲线
        if ~isempty(app_data.optimization_curves)
            cla(app_data.vmd_axes2);
            % 绘制第一类的优化曲线
            plot(app_data.vmd_axes2, app_data.optimization_curves(1, :), 'b-', 'LineWidth', 2);
            title(app_data.vmd_axes2, '优化收敛曲线（第一类故障）');
            xlabel(app_data.vmd_axes2, '迭代次数');
            ylabel(app_data.vmd_axes2, '适应度值');
            grid(app_data.vmd_axes2, 'on');
        end
        
        % 绘制VMD参数分布
        if ~isempty(app_data.optimization_params)
            cla(app_data.vmd_axes1);
            params = app_data.optimization_params;
            bar(app_data.vmd_axes1, [params(:,1)/100, params(:,2)]);
            title(app_data.vmd_axes1, 'VMD最优参数分布');
            xlabel(app_data.vmd_axes1, '故障类型');
            ylabel(app_data.vmd_axes1, '参数值');
            legend(app_data.vmd_axes1, {'α/100', 'K'}, 'Location', 'best');
            grid(app_data.vmd_axes1, 'on');
        end
    end

    function plot_feature_distribution()
        if ~isempty(app_data.vmd_features)
            cla(app_data.feature_axes);
            unique_labels = unique(app_data.vmd_features(:, end));
            colors = lines(length(unique_labels));
            
            hold(app_data.feature_axes, 'on');
            legend_entries = {};
            for i = 1:length(unique_labels)
                label = unique_labels(i);
                idx = app_data.vmd_features(:, end) == label;
                features = app_data.vmd_features(idx, 1:min(2, end-1));
                if size(features, 2) >= 2
                    scatter(app_data.feature_axes, features(:, 1), features(:, 2), 30, colors(i, :), 'filled');
                    legend_entries{end+1} = sprintf('类别%d', label);
                end
            end
            hold(app_data.feature_axes, 'off');
            
            title(app_data.feature_axes, '特征分布（前两维）');
            xlabel(app_data.feature_axes, '特征1');
            ylabel(app_data.feature_axes, '特征2');
            if ~isempty(legend_entries)
                legend(app_data.feature_axes, legend_entries, 'Location', 'best');
            end
            grid(app_data.feature_axes, 'on');
        end
    end

    function plot_training_results(training_info)
        % 绘制损失曲线
        cla(app_data.loss_axes);
        if isfield(training_info, 'TrainingLoss') && ~isempty(training_info.TrainingLoss)
            loss_data = training_info.TrainingLoss;
            % 移除NaN值
            valid_idx = ~isnan(loss_data);
            iterations = 1:length(loss_data);
            plot(app_data.loss_axes, iterations(valid_idx), loss_data(valid_idx), 'b-', 'LineWidth', 1.5);
            hold(app_data.loss_axes, 'on');
            % 如果有验证损失
            if isfield(training_info, 'ValidationLoss') && ~isempty(training_info.ValidationLoss)
                val_loss = training_info.ValidationLoss;
                valid_val_idx = ~isnan(val_loss);
                plot(app_data.loss_axes, iterations(valid_val_idx), val_loss(valid_val_idx), 'r--', 'LineWidth', 1.5);
                legend(app_data.loss_axes, '训练损失', '验证损失', 'Location', 'northeast');
            end
            hold(app_data.loss_axes, 'off');
        end
        title(app_data.loss_axes, '损失曲线');
        xlabel(app_data.loss_axes, '迭代次数');
        ylabel(app_data.loss_axes, '损失值');
        grid(app_data.loss_axes, 'on');
        
        % 绘制准确率曲线
        cla(app_data.acc_axes);
        if isfield(training_info, 'TrainingAccuracy') && ~isempty(training_info.TrainingAccuracy)
            acc_data = training_info.TrainingAccuracy;
            valid_idx = ~isnan(acc_data);
            iterations = 1:length(acc_data);
            plot(app_data.acc_axes, iterations(valid_idx), acc_data(valid_idx), 'b-', 'LineWidth', 1.5);
            hold(app_data.acc_axes, 'on');
            % 如果有验证准确率
            if isfield(training_info, 'ValidationAccuracy') && ~isempty(training_info.ValidationAccuracy)
                val_acc = training_info.ValidationAccuracy;
                valid_val_idx = ~isnan(val_acc);
                plot(app_data.acc_axes, iterations(valid_val_idx), val_acc(valid_val_idx), 'r--', 'LineWidth', 1.5);
                legend(app_data.acc_axes, '训练准确率', '验证准确率', 'Location', 'southeast');
            end
            hold(app_data.acc_axes, 'off');
        end
        title(app_data.acc_axes, '准确率曲线');
        xlabel(app_data.acc_axes, '迭代次数');
        ylabel(app_data.acc_axes, '准确率 (%)');
        grid(app_data.acc_axes, 'on');
        
        % 绘制混淆矩阵
        cla(app_data.confusion_axes);
        confMat = training_info.confusion_matrix;
        imagesc(app_data.confusion_axes, confMat);
        % 创建蓝色渐变colormap (白色到深蓝)
        n = 64;
        blues = [linspace(1, 0.1, n)', linspace(1, 0.3, n)', linspace(1, 0.8, n)'];
        colormap(app_data.confusion_axes, blues);
        colorbar(app_data.confusion_axes);
        title(app_data.confusion_axes, sprintf('混淆矩阵 (准确率: %.2f%%)', training_info.accuracy * 100));
        xlabel(app_data.confusion_axes, '预测标签');
        ylabel(app_data.confusion_axes, '真实标签');
        
        % 根据背景色自动选择文字颜色
        maxVal = max(confMat(:));
        for i = 1:size(confMat, 1)
            for j = 1:size(confMat, 2)
                if confMat(i, j) > maxVal * 0.5
                    txtColor = 'white';
                else
                    txtColor = 'black';
                end
                text(app_data.confusion_axes, j, i, num2str(confMat(i, j)), ...
                    'HorizontalAlignment', 'center', 'Color', txtColor, 'FontWeight', 'bold');
            end
        end
    end

    function plot_diagnosis_results(diagnosis_result)
        cla(app_data.prob_axes);
        % 10个故障类别（与训练数据一致）
        class_names = {'正常', '内圈0.007', '滚动体0.007', '外圈0.007', ...
                      '内圈0.014', '滚动体0.014', '外圈0.014', ...
                      '内圈0.021', '滚动体0.021', '外圈0.021'};
        
        % 确保概率数组长度匹配
        if length(diagnosis_result.probabilities) < 10
            probs_extended = zeros(1, 10);
            probs_extended(1:length(diagnosis_result.probabilities)) = diagnosis_result.probabilities;
            diagnosis_result.probabilities = probs_extended;
        end
        
        bar(app_data.prob_axes, diagnosis_result.probabilities);
        set(app_data.prob_axes, 'XTickLabel', class_names, 'XTickLabelRotation', 45);
        title(app_data.prob_axes, sprintf('诊断结果: %s (置信度: %.2f%%)', ...
            diagnosis_result.predicted_class, diagnosis_result.confidence * 100));
        ylabel(app_data.prob_axes, '概率');
        grid(app_data.prob_axes, 'on');
        
        % 绘制信号波形 (优先绘制原始信号，如果没有则绘制特征)
        cla(app_data.signal_axes);
        if isfield(diagnosis_result, 'raw_signal') && ~isempty(diagnosis_result.raw_signal)
            plot(app_data.signal_axes, diagnosis_result.raw_signal);
            title(app_data.signal_axes, sprintf('测试信号时域波形 - %s', diagnosis_result.test_file));
            xlabel(app_data.signal_axes, '采样点');
            ylabel(app_data.signal_axes, '幅值');
        elseif isfield(diagnosis_result, 'test_sample')
            plot(app_data.signal_axes, diagnosis_result.test_sample, '-o');
            title(app_data.signal_axes, sprintf('提取的特征向量 - %s', diagnosis_result.test_file));
            xlabel(app_data.signal_axes, '特征索引');
            ylabel(app_data.signal_axes, '特征值');
        end
        grid(app_data.signal_axes, 'on');
        axis(app_data.signal_axes, 'tight');
        
        % 绘制频谱分析
        cla(app_data.spectrum_axes);
        if isfield(diagnosis_result, 'spectrum_amp') && ~isempty(diagnosis_result.spectrum_amp)
            plot(app_data.spectrum_axes, diagnosis_result.spectrum_freq, diagnosis_result.spectrum_amp);
            title(app_data.spectrum_axes, '信号频谱分析');
            xlabel(app_data.spectrum_axes, '频率 (Hz)');
            ylabel(app_data.spectrum_axes, '幅值');
            grid(app_data.spectrum_axes, 'on');
            axis(app_data.spectrum_axes, 'tight');
        else
            title(app_data.spectrum_axes, '频谱分析 (无原始信号)');
            text(app_data.spectrum_axes, 0.5, 0.5, '无法显示频谱：输入数据为特征向量', ...
                'HorizontalAlignment', 'center', 'Units', 'normalized');
        end
    end

    %% ========== 辅助函数 ==========
    function update_status(message)
        app_data.status_label.Text = message;
        drawnow;
    end

    function show_progress(message)
        try
            if isempty(app_data.progress_bar) || ~isvalid(app_data.progress_bar)
                app_data.progress_bar = uiprogressdlg(fig, 'Title', '处理进度', 'Indeterminate', 'on');
            end
            app_data.progress_bar.Message = message;
            drawnow;
        catch
            update_status(message);
        end
    end

    function hide_progress()
        try
            if ~isempty(app_data.progress_bar) && isvalid(app_data.progress_bar)
                close(app_data.progress_bar);
                app_data.progress_bar = [];
            end
        catch
            app_data.progress_bar = [];
        end
    end

    function write_log(message)
        timestamp = datestr(now, 'yyyy-mm-dd HH:MM:SS');
        log_entry = sprintf('[%s] %s\n', timestamp, message);
        fid = fopen(app_data.log_file, 'a');
        if fid ~= -1
            fprintf(fid, log_entry);
            fclose(fid);
        end
        fprintf(log_entry);
    end

    %% ========== 核心算法实现函数 ==========
    function [vmd_features, optimization_results] = perform_feature_extraction_internal(max_iter, pop_size, fitness_func, mode, manual_alpha, manual_k, algo_name)
        if nargin < 4, mode = 'smart'; end
        if nargin < 5, manual_alpha = 2000; end
        if nargin < 6, manual_k = 10; end
        if nargin < 7, algo_name = 'OCSSA'; end

        fprintf('\n');
        fprintf('============================================================\n');
        if strcmp(mode, 'smart')
            fprintf('           %s-VMD 特征提取开始 (智能优化模式)\n', algo_name);
        else
            fprintf('           %s-VMD 特征提取开始 (快速模式: %s)\n', algo_name, mode);
        end
        fprintf('============================================================\n');
        
        % 获取脚本所在目录的父目录（项目根目录）
        script_dir = fileparts(mfilename('fullpath'));
        project_dir = fileparts(script_dir); % ...\414-OCSSA-VMD-cnnbilstm轴承诊断
        
        % 使用多路径尝试策略查找数据文件
        possible_roots = {
            project_dir;  % 向上一级
            fileparts(project_dir);  % 向上两级
            pwd  % 当前工作目录
        };
        
        data_file = '';
        results_root_dir = '';
        
        fprintf('[路径查找] 开始查找数据文件...\n');
        for i = 1:length(possible_roots)
            test_file = fullfile(possible_roots{i}, '01_Data', 'data_total_1797.mat');
            fprintf('[路径查找] 尝试 %d: %s\n', i, test_file);
            if exist(test_file, 'file')
                data_file = test_file;
                results_root_dir = possible_roots{i};
                fprintf('[路径查找] ✓ 找到数据文件！\n');
                break;
            end
        end
        
        if isempty(data_file)
            error('数据文件不存在\n已尝试以下路径:\n%s\n%s\n%s\n请确保 data_total_1797.mat 文件位于 01_Data 文件夹中', ...
                fullfile(possible_roots{1}, '01_Data', 'data_total_1797.mat'), ...
                fullfile(possible_roots{2}, '01_Data', 'data_total_1797.mat'), ...
                fullfile(possible_roots{3}, '01_Data', 'data_total_1797.mat'));
        end
        
        % 结果输出目录 (修改为 05_Results/算法名_Result/模式)
        base_output_dir = fullfile(results_root_dir, '05_Results', [algo_name, '_Result']);
        output_dir = fullfile(base_output_dir, mode);
        
        if ~exist(output_dir, 'dir')
            mkdir(output_dir);
            fprintf('创建结果目录: %s\n', output_dir);
        end
        
        % 加载数据文件
        fprintf('[数据加载] 加载文件: %s\n', data_file);
        data_struct = load(data_file);
        data = data_struct.data;
        if mod(size(data, 2), 2) == 1
            data = data(:, 1:end-1);
        end
        
        fprintf('\n[参数设置]\n');
        fprintf('  数据维度: %d x %d\n', size(data, 1), size(data, 2));
        fprintf('  输出目录: %s\n', output_dir);
        if strcmp(mode, 'smart')
            fprintf('  最大迭代次数: %d\n', max_iter);
            fprintf('  种群规模: %d\n', pop_size);
        else
            manual_alpha = round(manual_alpha);
            manual_k = round(manual_k);

            fprintf('  模式: %s\n', mode);
            fprintf('  Alpha: %d\n', manual_alpha);
            fprintf('  K: %d\n', manual_k);
        end
        fprintf('  适应度函数: %s\n', fitness_func);
        
        fitness_map = containers.Map({'包络熵', '样本熵', '信息熵', '排列熵', '复合熵'}, {1, 2, 3, 4, 5});
        xz = fitness_map(fitness_func);
        fobj_functions = {@EnvelopeEntropyCost, @SampleEntropyCost, @infoEntropyCost, @PermutationEntropyCost, @compositeEntropyCost};
        fobj = fobj_functions{xz};
        
        D_dim = 2; lb = [100, 3]; ub = [2500, 10];
        T = max_iter; N = pop_size;
        
        original_dir = pwd;
        % 添加数据文件所在目录到路径，以确保可以调用相关函数
        source_dir = fileparts(data_file);  % 获取数据文件所在目录
        addpath(source_dir);
        
        try
            vmddata = [];
            zuijiazhi = zeros(10, 3);
            quxian = zeros(10, T);
            
            total_classes = 10;
            total_start_time = tic;
            
            fprintf('\n[特征提取进度] 共 %d 个故障类型\n', total_classes);
            fprintf('------------------------------------------------------------\n');
            
            for i = 1:total_classes
                class_start_time = tic;
                
                % 显示进度
                progress_pct = (i-1) / total_classes * 100;
                fprintf('\n>> 故障类型 %d/%d (%.0f%%)\n', i, total_classes, progress_pct);
                
                every_data = data(1+120*(i-1):120*i, :);
                da = every_data(1, :);
                
                if strcmp(mode, 'smart')
                    fprintf('   - %s优化中 (迭代%d次)...\n', algo_name, T);
                    switch algo_name
                        case 'SSA'
                            [OCSSABest_score, OCSSABest_pos, Bestidx, OCSSA_curve] = SSA_VMD(N, T, lb, ub, D_dim, fobj, da');
                        case 'GWO'
                            [OCSSABest_score, OCSSABest_pos, Bestidx, OCSSA_curve] = GWO(N, T, lb, ub, D_dim, fobj, da');
                        otherwise % OCSSA
                            [OCSSABest_score, OCSSABest_pos, Bestidx, OCSSA_curve] = OCSSA(N, T, lb, ub, D_dim, fobj, da');
                    end
                    
                    bbh = fix(OCSSABest_pos);
                    zuijiazhi(i, :) = [bbh, Bestidx];
                    quxian(i, :) = OCSSA_curve;
                    
                    fprintf('   - 最优参数: alpha=%d, K=%d, IMF=%d\n', bbh(1), bbh(2), Bestidx);
                else
                    fprintf('   - 使用固定参数...\n');
                    % 快速模式：跳过优化，直接计算指定参数下的最佳IMF
                    % 使用适应度函数计算当前参数下的最佳IMF索引
                    if strcmp(fitness_func, '复合熵')
                        [OCSSABest_score, Bestidx] = fobj([manual_alpha, manual_k], da');
                    else
                        [OCSSABest_score, Bestidx] = fobj([manual_alpha, manual_k], da);
                    end

                    Bestidx = round(Bestidx);
                    if Bestidx < 1
                        Bestidx = 1;
                    elseif Bestidx > manual_k
                        Bestidx = manual_k;
                    end
                    
                    bbh = [manual_alpha, manual_k];
                    zuijiazhi(i, :) = [bbh, Bestidx];
                    % 曲线用常数填充，表示没有优化过程
                    quxian(i, :) = OCSSABest_score * ones(1, T);
                    
                    fprintf('   - 固定参数: alpha=%d, K=%d, 最佳IMF=%d\n', bbh(1), bbh(2), Bestidx);
                end
                
                fprintf('   - 提取特征中...\n');
                
                new_data = tezhengtiqu(bbh(1), bbh(2), Bestidx, every_data);
                
                % 维度检查与拼接
                if isempty(vmddata)
                    vmddata = new_data;
                else
                    if size(new_data, 2) == size(vmddata, 2)
                        vmddata = [vmddata; new_data];
                    else
                        warning('特征维度不一致: vmddata有%d列, new_data有%d列. 尝试截断或填充.', size(vmddata, 2), size(new_data, 2));
                        min_cols = min(size(vmddata, 2), size(new_data, 2));
                        vmddata = [vmddata(:, 1:min_cols); new_data(:, 1:min_cols)];
                    end
                end
                
                class_time = toc(class_start_time);
                elapsed_total = toc(total_start_time);
                avg_time = elapsed_total / i;
                remaining_time = avg_time * (total_classes - i);
                
                fprintf('   - 完成! 耗时: %.1f秒, 预计剩余: %.0f秒\n', class_time, remaining_time);
            end
            
            total_time = toc(total_start_time);
            
            fprintf('\n------------------------------------------------------------\n');
            vmd_features = vmddata;
            optimization_results = struct();
            optimization_results.best_alpha = zuijiazhi(1, 1);
            optimization_results.best_k = zuijiazhi(1, 2);
            optimization_results.best_idx = zuijiazhi(1, 3);
            optimization_results.best_fitness = OCSSABest_score;
            optimization_results.convergence_curve = quxian(1, :);
            optimization_results.all_curves = quxian;
            optimization_results.all_parameters = zuijiazhi;
            
            fprintf('\n============================================================\n');
            fprintf('  特征提取完成!\n');
            fprintf('  总耗时: %.1f秒 (%.1f分钟)\n', total_time, total_time/60);
            fprintf('  特征矩阵: %d x %d\n', size(vmddata, 1), size(vmddata, 2));
            fprintf('============================================================\n\n');
            
            % 保存结果到 output_dir
            if strcmp(mode, 'manual')
                filename_suffix = sprintf('_%d_%d', manual_alpha, manual_k);
                save_path_vmd = fullfile(output_dir, ['vmddata' filename_suffix '.mat']);
                save_path_param = fullfile(output_dir, ['zuijiazhi' filename_suffix '.mat']);
                save_path_curve = fullfile(output_dir, ['quxian' filename_suffix '.mat']);
                
                % 结果显示
                fprintf('  模式: manual (Alpha=%d, K=%d)\n', manual_alpha, manual_k);
            else
                save_path_vmd = fullfile(output_dir, 'vmddata.mat');
                save_path_param = fullfile(output_dir, 'zuijiazhi.mat');
                save_path_curve = fullfile(output_dir, 'quxian.mat');
            end
            
            save(save_path_vmd, 'vmddata');
            fprintf('  数据文件已保存至: %s\n', save_path_vmd);
            save(save_path_param, 'zuijiazhi');
            fprintf('  参数文件已保存至: %s\n', save_path_param);
            save(save_path_curve, 'quxian');
            fprintf('  曲线文件已保存至: %s\n', save_path_curve);

            cd(original_dir);
        catch ME
            cd(original_dir);
            rethrow(ME);
        end
    end

    function [trained_model, training_info, inputps] = perform_model_training_internal(epochs, learning_rate, lstm_units, vmd_data, algorithm_name, mode)
        if nargin < 5
            algorithm_name = 'Unknown';
        end
        if nargin < 6
            mode = 'smart';  % 默认智能模式
        end
        fprintf('=== 开始CNN-BiLSTM模型训练 (%s) ===\n', algorithm_name);
        
        % 优先从磁盘加载vmddata.mat
        % 查找顺序：1) 05_Results对应算法目录（各算法自己的特征）2) 内存数据
        script_dir = fileparts(mfilename('fullpath'));
        possible_roots = {fileparts(script_dir); fileparts(fileparts(script_dir)); pwd};
        disk_vmd_file = '';
        
        % 优先级1：05_Results对应算法目录（各算法用自己优化的特征训练）
        for pi = 1:length(possible_roots)
            candidate = fullfile(possible_roots{pi}, '05_Results', [algorithm_name, '_Result'], mode, 'vmddata.mat');
            if exist(candidate, 'file')
                disk_vmd_file = candidate;
                fprintf('  [数据来源] 使用算法 %s 的特征数据: %s\n', algorithm_name, disk_vmd_file);
                break;
            end
        end
        
        if ~isempty(disk_vmd_file)
            disk_struct = load(disk_vmd_file);
            data = disk_struct.vmddata;
        else
            fprintf('  [数据来源] 使用内存中的特征数据\n');
            data = vmd_data;
        end
        
        fprintf('\n[数据检查]\n');
        fprintf('  原始数据大小: %d x %d\n', size(data, 1), size(data, 2));
        fprintf('  原始数据均值: %.4f\n', mean(data(:)));
        fprintf('  原始数据方差: %.4f\n', var(data(:)));
        
        % 标准参数（与原始VMD_CNNBILSTM.m一致）
        bv = 120;           % 每种状态120个样本
        num_classes = 10;   % 10个故障类别
        expected_samples = bv * num_classes;  % 1200个样本
        
        total_samples = size(data, 1);
        total_cols = size(data, 2);
        fprintf('  实际数据: %d样本 x %d列\n', total_samples, total_cols);
        
        % 确定特征列数：磁盘数据优先，自动检测，不依赖内存vmd_data
        % vmddata.mat 保存时不含标签列，所以 total_cols 就是特征数
        expected_features = total_cols;
        
        fprintf('  期望数据: %d样本 x %d特征\n', expected_samples, expected_features);
        
        % 检查并修正数据
        if total_samples ~= expected_samples
            fprintf('\n  [警告] 样本数不匹配！截断/填充到 %d 个样本\n', expected_samples);
            if total_samples > expected_samples
                data = data(1:expected_samples, :);
            else
                error('样本数不足，需要 %d 个样本，实际只有 %d 个', expected_samples, total_samples);
            end
        end
        
        % 确定特征列数（移除可能存在的标签列，标签列值为整数1-10且重复120次）
        if total_cols > expected_features
            fprintf('  [注意] 检测到额外列，只使用前 %d 列作为特征\n', expected_features);
            data = data(:, 1:expected_features);
        end
        
        % 现在data应该是1200x8，需要添加正确的标签
        fprintf('\n[添加标签]\n');
        hhh = size(data, 2);  % 应该是8
        for i = 1:num_classes
            start_row = 1 + bv * (i - 1);
            end_row = bv * i;
            data(start_row:end_row, hhh + 1) = i;
            fprintf('  类别 %d: 行 %d-%d\n', i, start_row, end_row);
        end
        
        input = data(:, 1:end-1);  % 1200x8
        output = data(:, end);      % 1200x1 (标签1-10)
        
        fprintf('\n【数据分析】\n');
        fprintf('  ├─ 总样本数：%d\n', size(data, 1));
        fprintf('  ├─ 类别数：%d\n', num_classes);
        fprintf('  ├─ 每类样本数：%d\n', bv);
        fprintf('  ├─ 特征维度：%d\n', size(input, 2));
        fprintf('  └─ 类别标签：%s\n', mat2str(unique(output)'));
        
        % 使用与原始代码相同的划分方式：每类前90个训练，后30个测试
        jg = bv;   % 每种120个样本
        tn = 90;   % 选前90个样本作为训练（与原始代码一致）
        
        input_train = []; output_train = [];
        input_test = []; output_test = [];
        
        fprintf('\n【数据划分】（与原始代码一致：90训练/30测试）\n');
        
        for i = 1:num_classes
            start_idx = 1 + jg * (i - 1);
            train_end = jg * (i - 1) + tn;
            test_start = train_end + 1;
            test_end = i * jg;
            
            input_train = [input_train; input(start_idx:train_end, :)];
            output_train = [output_train; output(start_idx:train_end, :)];
            input_test = [input_test; input(test_start:test_end, :)];
            output_test = [output_test; output(test_start:test_end, :)];
            
            fprintf('  ├─ 类别%d: 训练%d, 测试%d\n', i, tn, jg - tn);
        end
        
        fprintf('  └─ 总计：训练%d，测试%d\n', size(input_train, 1), size(input_test, 1));
        
        % 数据归一化
        fprintf('\n【数据预处理】\n');
        fprintf('  ├─ 数据归一化...\n');
        
        input_train = input_train';
        input_test = input_test';
        [inputn_train, inputps] = mapminmax(input_train);
        inputn_test = mapminmax('apply', input_test, inputps);
        output_train_categorical = categorical(output_train);
        output_test_categorical = categorical(output_test);
        
        fprintf('  └─ 数据重塑...\n');
        
        numFeatures = size(input, 2);
        
        % 使用cell数组存储重塑后的数据
        Train_xNorm = cell(size(input_train, 2), 1);
        Test_xNorm = cell(size(input_test, 2), 1);
        
        for i = 1:size(input_train, 2)
            Train_xNorm{i} = reshape(inputn_train(:, i), numFeatures, 1, 1);
        end
        
        for i = 1:size(input_test, 2)
            Test_xNorm{i} = reshape(inputn_test(:, i), numFeatures, 1, 1);
        end
        
        fprintf('  训练数据: %d 个样本\n', length(Train_xNorm));
        fprintf('  测试数据: %d 个样本\n', length(Test_xNorm));
        
        numClasses = num_classes;
        
        fprintf('\n【网络结构】\n');
        fprintf('  ├─ 输入层: %d x 1 x 1\n', numFeatures);
        fprintf('  ├─ 卷积层: 6x1, 8个滤波器\n');
        fprintf('  ├─ BiLSTM层: %d个隐藏单元\n', lstm_units);
        fprintf('  └─ 输出层: %d个类别\n', numClasses);
        
        layers = [ ...
            sequenceInputLayer([numFeatures, 1, 1], 'name', 'input')
            sequenceFoldingLayer('name', 'fold')
            convolution2dLayer([6, 1], 8, 'Stride', [1, 1], 'name', 'conv1')
            batchNormalizationLayer('name', 'batchnorm1')
            reluLayer('name', 'relu1')
            maxPooling2dLayer([2, 1], 'Stride', 2, 'Padding', 'same', 'name', 'maxpool')
            sequenceUnfoldingLayer('name', 'unfold')
            flattenLayer('name', 'flatten')
            bilstmLayer(lstm_units, 'Outputmode', 'last', 'name', 'hidden1')
            dropoutLayer(0.2, 'name', 'dropout_1')
            fullyConnectedLayer(numClasses, 'name', 'fullconnect')
            softmaxLayer('Name', 'softmax')
            classificationLayer('name', 'output')];

        lgraph = layerGraph(layers);
        lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');
        
        fprintf('\n【训练参数】\n');
        fprintf('  ├─ 优化器: Adam\n');
        fprintf('  ├─ 最大轮数: %d\n', epochs);
        fprintf('  ├─ 初始学习率: %.4f\n', learning_rate);
        fprintf('  ├─ 学习率下降周期: 100\n');
        fprintf('  └─ L2正则化: 0.001\n');
        
        % 注意：不使用 'Plots', 'training-progress'，因为会与uifigure冲突导致卡死
        % 使用 Verbose 输出到命令行
        options = trainingOptions('adam', ...
            'MaxEpochs', epochs, ...
            'GradientThreshold', 1, ...
            'InitialLearnRate', learning_rate, ...
            'LearnRateSchedule', 'piecewise', ...
            'LearnRateDropPeriod', 100, ...
            'LearnRateDropFactor', 0.01, ...
            'L2Regularization', 0.001, ...
            'ExecutionEnvironment', 'gpu', ...
            'Verbose', 1, ...
            'VerboseFrequency', 10, ...
            'Plots', 'none', ...
            'ValidationData', {Test_xNorm, output_test_categorical}, ...
            'ValidationFrequency', 30);
        
        fprintf('\n【开始训练】（进度显示在命令行窗口）\n');
        fprintf('============================================================\n');
        drawnow;  % 强制刷新输出
        
        tic;
        % 获取训练历史信息（第二个输出参数）
        [trained_model, train_info] = trainNetwork(Train_xNorm, output_train_categorical, lgraph, options);
        training_time = toc;
        
        fprintf('============================================================\n');
        fprintf('训练完成! 耗时: %.2f秒 (%.2f分钟)\n', training_time, training_time/60);
        
        fprintf('\n【模型评估】\n');
        
        pred_categorical = classify(trained_model, Test_xNorm);
        pred = double(pred_categorical);
        output_test_numeric = double(output_test_categorical);
        accuracy = sum(output_test_numeric == pred) / length(pred);
        
        confMat = confusionmat(output_test_numeric, pred);
        precision = diag(confMat) ./ sum(confMat, 1)';
        recall = diag(confMat) ./ sum(confMat, 2);
        f1_score = 2 * (precision .* recall) ./ (precision + recall);
        
        precision(isnan(precision)) = 0;
        recall(isnan(recall)) = 0;
        f1_score(isnan(f1_score)) = 0;
        
        training_info = struct();
        training_info.training_time = training_time;
        training_info.accuracy = accuracy;
        training_info.train_samples = size(input_train, 2);
        training_info.test_samples = size(input_test, 2);
        training_info.confusion_matrix = confMat;
        training_info.avg_precision = mean(precision, 'omitnan');
        training_info.avg_recall = mean(recall, 'omitnan');
        training_info.avg_f1 = mean(f1_score, 'omitnan');
        
        % 添加训练历史数据（用于绘制曲线）
        training_info.TrainingLoss = train_info.TrainingLoss;
        training_info.TrainingAccuracy = train_info.TrainingAccuracy;
        if isfield(train_info, 'ValidationLoss')
            training_info.ValidationLoss = train_info.ValidationLoss;
            training_info.ValidationAccuracy = train_info.ValidationAccuracy;
        end
        
        fprintf('\n============================================================\n');
        fprintf('                    训练结果汇总\n');
        fprintf('============================================================\n');
        fprintf('  训练时间: %.2f秒 (%.2f分钟)\n', training_time, training_time/60);
        fprintf('  训练样本: %d\n', training_info.train_samples);
        fprintf('  测试样本: %d\n', training_info.test_samples);
        fprintf('  测试准确率: %.2f%%\n', accuracy * 100);
        fprintf('  平均精确率: %.4f\n', training_info.avg_precision);
        fprintf('  平均召回率: %.4f\n', training_info.avg_recall);
        fprintf('  平均F1分数: %.4f\n', training_info.avg_f1);
        fprintf('============================================================\n\n');
        
        % 保存准确率曲线到对应的算法结果文件夹（按模式分类）
        if ~strcmp(algorithm_name, 'Unknown')
             % 智能查找结果根目录
             script_dir = fileparts(mfilename('fullpath'));
             project_base = fileparts(script_dir);
             
             % 尝试多个可能的位置查找 05_Results
             possible_roots = {
                fullfile(project_base, '05_Results'), % 标准结构
                fullfile(fileparts(project_base), '05_Results'), % 上一级
                fullfile(pwd, '05_Results') % 当前目录
             };
             
             results_root = '';
             for k = 1:length(possible_roots)
                if exist(possible_roots{k}, 'dir')
                    results_root = possible_roots{k};
                    break;
                end
             end
             
             if ~isempty(results_root)
                 % 保存到对应模式的子目录（smart/manual）
                 algo_result_dir = fullfile(results_root, [algorithm_name, '_Result'], mode);
                 if ~exist(algo_result_dir, 'dir')
                     mkdir(algo_result_dir);
                 end
                 
                 acc_save_file = fullfile(algo_result_dir, 'zhunquelv.mat');
                 
                 % 准备要保存的数据
                 if isfield(training_info, 'TrainingAccuracy')
                     zhunquelv = training_info.TrainingAccuracy;
                     save(acc_save_file, 'zhunquelv');
                     fprintf('  准确率曲线已保存到: %s\n', acc_save_file);
                 else
                     fprintf('  [警告] 无法保存准确率曲线: 训练信息中缺少Accuracy数据\n');
                 end
             else
                 fprintf('  [警告] 无法保存准确率曲线: 未找到05_Results目录\n');
             end
        end
    end

    function diagnosis_result = perform_diagnosis_internal(test_type, trained_model, vmd_features)
        fprintf('=== 开始故障诊断 ===\n');
        
        % 更新为10类映射（与训练数据一致）
        type_map = containers.Map({'正常', '内圈0.007', '滚动体0.007', '外圈0.007', ...
                                  '内圈0.014', '滚动体0.014', '外圈0.014', ...
                                  '内圈0.021', '滚动体0.021', '外圈0.021'}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        
        if isKey(type_map, test_type)
            true_class = type_map(test_type);
        else
            % 兼容旧的4类名称
            old_type_map = containers.Map({'正常', '内圈故障', '滚动体故障', '外圈故障'}, {1, 2, 3, 4});
            if isKey(old_type_map, test_type)
                true_class = old_type_map(test_type);
            else
                error('未知的测试类型: %s', test_type);
            end
        end
        
        class_indices = find(vmd_features(:, end) == true_class);
        
        if isempty(class_indices)
            error('未找到类别 %d (%s) 的测试样本', true_class, test_type);
        end
        
        test_idx = class_indices(randi(length(class_indices)));
        test_sample = vmd_features(test_idx, 1:end-1);
        
        numFeatures = length(test_sample);
        test_sample_normalized = mapminmax('apply', test_sample', struct('xmin', 0, 'xmax', 1, 'ymin', -1, 'ymax', 1));
        test_input = {reshape(test_sample_normalized, numFeatures, 1, 1)};
        
        [pred_categorical, scores] = classify(trained_model, test_input);
        pred_class_idx = double(pred_categorical);
        
        if size(scores, 2) >= 10
            probabilities = scores(1:10);
        else
            probabilities = [scores, zeros(1, 10 - length(scores))];
        end
        probabilities = probabilities / sum(probabilities);
        
        % 10个故障类别映射（与训练数据一致）
        class_names = {'正常', '内圈0.007', '滚动体0.007', '外圈0.007', ...
                      '内圈0.014', '滚动体0.014', '外圈0.014', ...
                      '内圈0.021', '滚动体0.021', '外圈0.021'};
        
        if pred_class_idx >= 1 && pred_class_idx <= length(class_names)
            predicted_class_name = class_names{pred_class_idx};
            confidence = probabilities(pred_class_idx);
        else
            predicted_class_name = sprintf('未知类别_%d', pred_class_idx);
            confidence = max(probabilities);
        end
        
        diagnosis_result = struct();
        diagnosis_result.test_type = test_type;
        diagnosis_result.predicted_class = predicted_class_name;
        diagnosis_result.confidence = confidence;
        diagnosis_result.probabilities = probabilities;
        diagnosis_result.test_sample = test_sample;
        diagnosis_result.is_correct = (pred_class_idx == true_class);
        
        fprintf('诊断完成！预测: %s, 置信度: %.2f%%\n', predicted_class_name, confidence * 100);
    end

    function diagnosis_result = perform_diagnosis_with_file(file_name, test_data, trained_model, inputps)
        if nargin < 4
            inputps = [];
        end
        fprintf('=== 开始文件故障诊断 ===\n');
        fprintf('  文件名: %s\n', file_name);
        
        % 检查数据格式
        fprintf('  原始数据大小: %s\n', mat2str(size(test_data)));
        
        % 如果是原始振动信号（一维数据），需要先提取特征
        if size(test_data, 2) == 1 && size(test_data, 1) > 100
            fprintf('  检测到原始振动信号，开始VMD分解及特征提取...\n');
            
            % 信号预处理：统一长度为1797（与训练数据一致）
            target_length = 1797;
            original_length = length(test_data);
            
            fprintf('  原始信号长度: %d, 目标长度: %d\n', original_length, target_length);
            
            if original_length > target_length
                % 截取中间部分
                start_idx = floor((original_length - target_length) / 2) + 1;
                signal_segment = test_data(start_idx:start_idx+target_length-1);
                fprintf('  截取信号段: [%d:%d]\n', start_idx, start_idx+target_length-1);
            elseif original_length < target_length
                % 重复填充
                repeat_times = ceil(target_length / original_length);
                signal_segment = repmat(test_data, repeat_times, 1);
                signal_segment = signal_segment(1:target_length);
                fprintf('  重复填充至目标长度\n');
            else
                signal_segment = test_data;
                fprintf('  长度匹配，无需处理\n');
            end
            
            fprintf('  处理后信号长度: %d\n', length(signal_segment));
            
            % VMD参数设置 (使用默认经验值，因为无法针对单样本进行OCSSA优化)
            alpha = 2000;
            tau = 0;
            K = 5;
            DC = 0;
            init = 1;
            tol = 1e-6;
            
            try
                % 尝试调用VMD
                [u, ~, ~] = VMD(signal_segment, alpha, tau, K, DC, init, tol);
                
                % 选择最佳IMF (使用峭度最大准则)
                kurt_values = zeros(1, K);
                for k=1:K
                    kurt_values(k) = kurtosis(u(k, :));
                end
                [~, best_idx] = max(kurt_values);
                xdata = u(best_idx, :);
                
                fprintf('  VMD分解完成: alpha=%d, K=%d, 最佳IMF=%d (峭度=%.2f)\n', alpha, K, best_idx, kurt_values(best_idx));
                
                % 提取与训练时一致的 features (参考 tezhengtiqu.m)
                % 顺序: 均值, 方差, 峰峰值, 峭度, RMS, 峰值因子, 脉冲因子, 波形因子, 裕度因子
                junzhi = mean(xdata);
                fangcha = mean((xdata-junzhi).^2);
                p = max(xdata)-min(xdata); % 峰峰值
                k_val = kurtosis(xdata);
                r = rms(xdata);
                c = p/r;    % 峰值因子 (注意: tezhengtiqu中使用的是峰峰值/RMS)
                v = p/mean(abs(xdata)); % 脉冲因子
                s = r/mean(abs(xdata)); % 波形因子
                ma = p/mean(sqrt(abs(xdata)))^2; % 裕度因子
                
                features = [junzhi, fangcha, p, k_val, r, c, v, s, ma];
                
            catch ME
                fprintf('  [警告] VMD分解失败 (%s)，回退到原始信号特征提取\n', ME.message);
                % 回退逻辑：尝试使用原始信号计算相同定义的特征
                xdata = signal_segment;
                junzhi = mean(xdata);
                fangcha = mean((xdata-junzhi).^2);
                p = max(xdata)-min(xdata);
                k_val = kurtosis(xdata);
                r = rms(xdata);
                c = p/r;
                v = p/mean(abs(xdata));
                s = r/mean(abs(xdata));
                ma = p/mean(sqrt(abs(xdata)))^2;
                features = [junzhi, fangcha, p, k_val, r, c, v, s, ma];
            end

            fprintf('  提取的特征: %s\n', mat2str(features));
            
            % 计算频谱 (用于显示)
        Fs = 12000; % 默认采样率12kHz
        L = length(signal_segment);
        Y = fft(signal_segment);
        P2 = abs(Y/L);
        P1 = P2(1:floor(L/2)+1);
        P1(2:end-1) = 2*P1(2:end-1);
        f = Fs*(0:(floor(L/2)))/L;
        
        spectrum_freq = f;
        spectrum_amp = P1;
        raw_signal_data = signal_segment;
            
    elseif size(test_data, 2) >= 9
            % 如果是特征数据，直接使用前9个特征
            if size(test_data, 1) > 1
                test_idx = randi(size(test_data, 1));
                features = test_data(test_idx, 1:9);
                fprintf('  从 %d 个样本中选择第 %d 个样本\n', size(test_data, 1), test_idx);
            else
                features = test_data(1, 1:9);
            end
            fprintf('  使用现有特征，维度: %d\n', length(features));
        else
            error('数据格式不支持：需要原始振动信号或9维特征数据');
        end
        
        fprintf('  最终特征维度: %d\n', length(features));
        
        % 数据标准化
        if ~isempty(inputps)
            fprintf('  使用训练集参数进行归一化\n');
            
            % 检查维度匹配
            expected_dim = length(inputps.xmax);
            actual_dim = length(features);
            
            fprintf('  [调试] 归一化参数期望维度: %d, 实际特征维度: %d\n', expected_dim, actual_dim);
            
            features_col = features';
            if actual_dim > expected_dim
                fprintf('  [警告] 特征维度 (%d) 大于 归一化参数维度 (%d)，截取前 %d 个特征\n', actual_dim, expected_dim, expected_dim);
                features_col = features_col(1:expected_dim);
            elseif actual_dim < expected_dim
                fprintf('  [错误] 特征维度 (%d) 小于 归一化参数维度 (%d)，尝试补零\n', actual_dim, expected_dim);
                features_col = [features_col; zeros(expected_dim - actual_dim, 1)];
            end
            
            % mapminmax按列处理（每行一个特征）
            features_normalized = mapminmax('apply', features_col, inputps);
        else
            fprintf('  [警告] 缺少归一化参数，使用临时归一化（可能导致准确率极低）\n');
            features_normalized = (features - min(features)) / (max(features) - min(features) + eps);
            features_normalized = features_normalized * 2 - 1;
        end
        
        % 重塑为网络输入格式
        test_input = {reshape(features_normalized, length(features_normalized), 1, 1)};
        
        % 模型预测
        try
            [pred_categorical, scores] = classify(trained_model, test_input);
            pred_class_idx = double(pred_categorical);
            
            % 处理概率分布
            if size(scores, 2) >= 10
                probabilities = scores(1:10);
            else
                probabilities = [scores, zeros(1, 10 - length(scores))];
            end
            probabilities = probabilities / sum(probabilities);
            
            % 10个故障类别映射（与训练数据一致）
            class_names = {'正常', '内圈0.007', '滚动体0.007', '外圈0.007', ...
                          '内圈0.014', '滚动体0.014', '外圈0.014', ...
                          '内圈0.021', '滚动体0.021', '外圈0.021'};
            
            if pred_class_idx >= 1 && pred_class_idx <= length(class_names)
                predicted_class_name = class_names{pred_class_idx};
                confidence = probabilities(pred_class_idx);
            else
                predicted_class_name = sprintf('未知类别_%d', pred_class_idx);
                confidence = max(probabilities);
            end
            
            % 构建诊断结果
        if ~exist('diagnosis_result', 'var')
            diagnosis_result = struct();
        end
        
        diagnosis_result.test_file = file_name;
        diagnosis_result.predicted_class = predicted_class_name;
        diagnosis_result.confidence = confidence;
        diagnosis_result.probabilities = probabilities;
        diagnosis_result.test_sample = features;
        
        % 添加信号和频谱数据 (如果存在)
        if exist('raw_signal_data', 'var')
            diagnosis_result.raw_signal = raw_signal_data;
            diagnosis_result.spectrum_freq = spectrum_freq;
            diagnosis_result.spectrum_amp = spectrum_amp;
        else
            diagnosis_result.raw_signal = [];
            diagnosis_result.spectrum_freq = [];
            diagnosis_result.spectrum_amp = [];
        end
        
        fprintf('  诊断完成！预测: %s, 置信度: %.2f%%\n', predicted_class_name, confidence * 100);
            fprintf('  各类别概率: [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n', probabilities);
            
        catch ME
            fprintf('  模型预测失败: %s\n', ME.message);
            % 返回默认结果
            diagnosis_result = struct();
            diagnosis_result.test_file = file_name;
            diagnosis_result.predicted_class = '预测失败';
            diagnosis_result.confidence = 0;
            diagnosis_result.probabilities = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
            diagnosis_result.test_sample = features;
        end
    end
    
    % 时域特征提取函数 (已更新为与 tezhengtiqu.m 保持一致)
    function features = extract_time_domain_features(signal)
        % 提取9个特征，与训练数据保持一致
        xdata = signal;
        
        junzhi = mean(xdata);
        fangcha = mean((xdata-junzhi).^2); % 方差
        p = max(xdata)-min(xdata);         % 峰峰值
        k_val = kurtosis(xdata);           % 峭度
        r = rms(xdata);                    % 有效值
        
        % 避免除零
        mean_abs = mean(abs(xdata));
        if mean_abs == 0, mean_abs = eps; end
        
        mean_sqrt_abs = mean(sqrt(abs(xdata)));
        if mean_sqrt_abs == 0, mean_sqrt_abs = eps; end
        
        if r == 0, r = eps; end

        c = p/r;                           % 峰值因子 (使用峰峰值)
        v = p/mean_abs;                    % 脉冲因子 (使用峰峰值)
        s = r/mean_abs;                    % 波形因子
        ma = p/(mean_sqrt_abs^2);          % 裕度因子
        
        features = [junzhi, fangcha, p, k_val, r, c, v, s, ma];
    end

end  % 主函数结束
