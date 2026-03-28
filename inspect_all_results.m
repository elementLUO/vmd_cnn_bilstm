% Inspect all results (VMD Data and Optimization Parameters)
clear; clc;

% Base path
base_path = fileparts(mfilename('fullpath'));
results_path = fullfile(base_path, '05_Results');

fprintf('======================================================\n');
fprintf('             SYSTEM DIAGNOSTIC REPORT                 \n');
fprintf('======================================================\n\n');

%% 1. Inspect VMD Feature Data (OCSSA)
vmd_path = fullfile(results_path, 'OCSSA_Result', 'smart','vmddata.mat');
inspect_vmd_data('OCSSA', vmd_path);

%% 2. Inspect Optimization Parameters (OCSSA, GWO, SSA)
ocssa_param_path = fullfile(results_path, 'OCSSA_Result', 'smart','zuijiazhi.mat');
gwo_param_path = fullfile(results_path, 'GWO_Result', 'smart','zuijiazhi.mat');
ssa_param_path = fullfile(results_path, 'SSA_Result', 'smart','zuijiazhi.mat');

inspect_optimization_params('OCSSA', ocssa_param_path);
inspect_optimization_params('GWO', gwo_param_path);
inspect_optimization_params('SSA', ssa_param_path);

fprintf('======================================================\n');
fprintf('                  END OF REPORT                       \n');
fprintf('======================================================\n');


%% Local Functions

function inspect_vmd_data(name, file_path)
    fprintf('--- Checking VMD Feature Data for %s ---\n', name);
    if exist(file_path, 'file')
        data_struct = load(file_path);
        if isfield(data_struct, 'vmddata')
            vmddata = data_struct.vmddata;
            [rows, cols] = size(vmddata);
            fprintf('  [OK] File found: %s\n', file_path);
            fprintf('  Dimensions: %d samples x %d features\n', rows, cols);
            
            if cols == 8
                fprintf('  [WARNING] Feature count is 8 (Old format, missing margin factor).\n');
            elseif cols == 9
                fprintf('  [SUCCESS] Feature count is 9 (New format, includes margin factor).\n');
            else
                fprintf('  [?] Unknown feature count: %d\n', cols);
            end
        else
            fprintf('  [ERROR] Variable "vmddata" not found in file.\n');
        end
    else
        fprintf('  [ERROR] File not found: %s\n', file_path);
    end
    fprintf('\n');
end

function inspect_optimization_params(name, file_path)
    fprintf('--- Checking Optimization Parameters for %s ---\n', name);
    if exist(file_path, 'file')
        data = load(file_path);
        if isfield(data, 'zuijiazhi')
            params = data.zuijiazhi;
            [rows, ~] = size(params);
            fprintf('  [OK] File found: %s\n', file_path);
            fprintf('  Optimization results for each fault type:\n');
            for i = 1:rows
                fprintf('    Type %2d: Alpha = %4d, K = %2d, BestIMF = %d\n', ...
                    i, params(i, 1), params(i, 2), params(i, 3));
            end
        else
            fprintf('  [ERROR] Variable "zuijiazhi" not found in file.\n');
        end
    else
        fprintf('  [ERROR] File not found: %s\n', file_path);
    end
    fprintf('\n');
end
