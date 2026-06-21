clc; clear; close all;

script_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);

fs = 12000;
samples_per_class = 120;
sample_in_class = 1;

mat_candidates = {
    fullfile(project_root, '01_Data', 'data_total_1797.mat')
    fullfile(project_root, '00_OCSSA-VMD-cnnbilstm轴承诊断', '①第一步：西储大学数据处理', 'data_total_1797.mat')
    fullfile(project_root, '00_OCSSA-VMD-cnnbilstm轴承诊断', '③第三步：cnn-bilstm故障诊断', 'data_total_1797.mat')
    fullfile(project_root, 'data_total_1797.mat')
};

data_file = '';
for i = 1:numel(mat_candidates)
    if exist(mat_candidates{i}, 'file')
        data_file = mat_candidates{i};
        break;
    end
end

if isempty(data_file)
    error('未找到 data_total_1797.mat');
end

s = load(data_file);
if isfield(s, 'data')
    data = s.data;
else
    fns = fieldnames(s);
    data = s.(fns{1});
end

if size(data, 2) < 2048
    error('数据列数不足2048，当前为 %d', size(data, 2));
end

class_ids = [1, 2, 3, 4];
titles = {'正常', '内圈故障 0.007\"', '滚动体故障 0.007\"', '外圈故障 0.007\"'};

t = (0:2047) / fs;

fig = figure('Color', 'w', 'Name', '典型故障状态时域波形对比', 'Position', [100, 100, 1100, 700]);

colors = [
    0.00, 0.45, 0.74
    0.85, 0.33, 0.10
    0.47, 0.67, 0.19
    0.49, 0.18, 0.56
];

for k = 1:4
    c = class_ids(k);
    row_idx = (c - 1) * samples_per_class + sample_in_class;
    if row_idx > size(data, 1)
        error('索引越界：类别 %d 的第 %d 个样本不存在', c, sample_in_class);
    end
    x = data(row_idx, 1:2048);
    ax = subplot(2, 2, k);
    plot(t, x, 'Color', colors(k, :), 'LineWidth', 1.0);
    grid on;
    ax.GridAlpha = 0.25;
    xlabel('时间 / s');
    ylabel('幅值');
    title(titles{k});
    set(ax, 'FontName', 'SimSun', 'FontSize', 10, 'LineWidth', 1.0);
end

if exist('sgtitle', 'file')
    sgtitle('典型故障状态原始振动信号时域波形对比（1797 r/min，驱动端，12 kHz）', 'FontName', 'SimSun', 'FontSize', 12);
end

out_dir = fullfile(project_root, '05_Results', 'figures');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

out_file_png = fullfile(out_dir, 'Fig3-1_time_waveforms_2x2.png');
if exist('exportgraphics', 'file')
    exportgraphics(fig, out_file_png, 'Resolution', 600);
else
    print(fig, out_file_png, '-dpng', '-r600');
end
