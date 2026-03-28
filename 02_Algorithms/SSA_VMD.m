function [fMin, bestX, bestidx, Convergence_curve] = SSA_VMD(pop, M, c, d, dim, fobj, da)
% Sparrow Search Algorithm (SSA) - Renamed to SSA_VMD to avoid conflict
% pop: Population size
% M: Max iterations
% c: Lower bound (scalar or vector)
% d: Upper bound (scalar or vector)
% dim: Dimension
% fobj: Objective function handle
% da: Data signal

    P_percent = 0.2;    % Producers population size 20%
    pNum = round(pop * P_percent);    % The population size of the producers   
    lb = c .* ones(1, dim);    % Lower limit/bounds/     a vector
    ub = d .* ones(1, dim);    % Upper limit/bounds/     a vector
    
    % Initialization
    x = zeros(pop, dim);
    for i = 1:pop
        x(i, :) = lb + (ub - lb) .* rand(1, dim);
    end

    fit = zeros(pop, 1);
    idx = zeros(pop, 1);
    
    % Evaluate initial population
    parfor i = 1:pop
        [fit(i), idx(i)] = fobj(x(i, :), da);
    end
    
    pFit = fit;
    pX = x;
    pIdx = idx;   % 保存每个个体历史最优对应的IMF索引
    [fMin, bestI] = min(fit);      % fMin denotes the global optimum fitness value
    bestX = x(bestI, :);             % bestX denotes the global optimum position corresponding to fMin
    bestidx = idx(bestI);
    
    Convergence_curve = zeros(1, M);
    
    % Loop
    for t = 1:M
        [~, sortIndex] = sort(pFit); % Sort fitness
        
        [fmax, B] = max(pFit);
        worst = x(B, :);
        
        r2 = rand(1);
        
        % Producers update
        for i = 1:pNum
            if r2 < 0.8
                x(sortIndex(i), :) = pX(sortIndex(i), :) * exp(-i / (rand(1) * M));
            else
                x(sortIndex(i), :) = pX(sortIndex(i), :) + randn(1) * ones(1, dim);
            end
            
            % Boundary check
            x(sortIndex(i), :) = max(x(sortIndex(i), :), lb);
            x(sortIndex(i), :) = min(x(sortIndex(i), :), ub);
        end
        
        % Scroungers update
        for i = (pNum + 1):pop
            if i > pop / 2
                x(sortIndex(i), :) = bestX + randn(1, dim) .* abs(pX(sortIndex(i), :) - bestX);
            else
                A = floor(rand(1, dim) * 2) * 2 - 1;
                AA = A' * inv(A * A');
                x(sortIndex(i), :) = bestX + abs(pX(sortIndex(i), :) - bestX) * AA * ones(1, dim);
            end
            
            % Boundary check
            x(sortIndex(i), :) = max(x(sortIndex(i), :), lb);
            x(sortIndex(i), :) = min(x(sortIndex(i), :), ub);
        end
        
        % Vigilantes (Scouts) update (Usually 10-20% of population)
        cNum = round(pop * 0.2); 
        sortIndex2 = randperm(pop, cNum);
        
        for j = 1:cNum
            i = sortIndex2(j);
            if pFit(i) > fMin
                x(i, :) = bestX + randn(1, dim) .* abs(pX(i, :) - bestX);
            elseif pFit(i) == fMin
                k = 2 * rand(1) - 1;
                x(i, :) = pX(i, :) + k * (abs(pX(i, :) - worst)) / (pFit(i) - fmax + 1e-50);
            end
            
            % Boundary check
            x(i, :) = max(x(i, :), lb);
            x(i, :) = min(x(i, :), ub);
        end
        
        % Parallel Fitness Calculation
        parfor i = 1:pop
            [fit(i), idx(i)] = fobj(x(i, :), da);
        end
        
        % Update global best
        for i = 1:pop
            if fit(i) < pFit(i)
                pFit(i) = fit(i);
                pX(i, :) = x(i, :);
                pIdx(i) = idx(i);   % 同步保存历史最优对应的IMF索引
            end
            if pFit(i) < fMin
                fMin = pFit(i);
                bestX = pX(i, :);
                bestidx = pIdx(i);  % 使用历史最优位置对应的IMF索引，而非当前位置
            end
        end
        
        Convergence_curve(t) = fMin;
    end
end
