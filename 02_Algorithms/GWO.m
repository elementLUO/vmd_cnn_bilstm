function [fMin, bestX, bestidx, Convergence_curve] = GWO(pop, M, c, d, dim, fobj, da)
% Grey Wolf Optimizer (GWO)
% pop: Population size
% M: Max iterations
% c: Lower bound
% d: Upper bound
% dim: Dimension
% fobj: Objective function handle
% da: Data signal

    lb = c .* ones(1, dim);
    ub = d .* ones(1, dim);

    % Initialize alpha, beta, and delta_pos
    Alpha_pos = zeros(1, dim);
    Alpha_score = inf;
    Alpha_idx = 0;

    Beta_pos = zeros(1, dim);
    Beta_score = inf;
    Beta_idx = 0;

    Delta_pos = zeros(1, dim);
    Delta_score = inf;
    Delta_idx = 0;

    % Initialize the positions of search agents
    Positions = zeros(pop, dim);
    for i = 1:pop
        Positions(i, :) = lb + (ub - lb) .* rand(1, dim);
    end

    Convergence_curve = zeros(1, M);

    l = 0; % Loop counter

    % Main loop
    while l < M
        % Return back the search agents that go beyond the boundaries of the search space
        Positions = max(Positions, repmat(lb, pop, 1));
        Positions = min(Positions, repmat(ub, pop, 1));

        % Calculate objective function for each search agent using Parallel Computing
        current_fitness = zeros(pop, 1);
        current_idx = zeros(pop, 1);
        
        parfor i = 1:pop
            [current_fitness(i), current_idx(i)] = fobj(Positions(i, :), da);
        end

        % Update Alpha, Beta, and Delta
        for i = 1:pop
            fitness = current_fitness(i);
            idx_val = current_idx(i);
            
            if fitness < Alpha_score
                Delta_score = Beta_score;
                Delta_pos = Beta_pos;
                Delta_idx = Beta_idx;
                Beta_score = Alpha_score;
                Beta_pos = Alpha_pos;
                Beta_idx = Alpha_idx;
                Alpha_score = fitness;
                Alpha_pos = Positions(i, :);
                Alpha_idx = idx_val;
            elseif fitness < Beta_score
                Delta_score = Beta_score;
                Delta_pos = Beta_pos;
                Delta_idx = Beta_idx;
                Beta_score = fitness;
                Beta_pos = Positions(i, :);
                Beta_idx = idx_val;
            elseif fitness < Delta_score
                Delta_score = fitness;
                Delta_pos = Positions(i, :);
                Delta_idx = idx_val;
            end
        end

        a = 2 - l * ((2) / M); % a decreases linearly from 2 to 0

        % Update the position of search agents including omegas
        for i = 1:size(Positions, 1)
            for j = 1:size(Positions, 2)
                r1 = rand(); % r1 is a random number in [0,1]
                r2 = rand(); % r2 is a random number in [0,1]

                A1 = 2 * a * r1 - a; % Equation (3.3)
                C1 = 2 * r2; % Equation (3.4)

                D_alpha = abs(C1 * Alpha_pos(j) - Positions(i, j)); % Equation (3.5)-part 1
                X1 = Alpha_pos(j) - A1 * D_alpha; % Equation (3.6)-part 1

                r1 = rand();
                r2 = rand();

                A2 = 2 * a * r1 - a; % Equation (3.3)
                C2 = 2 * r2; % Equation (3.4)

                D_beta = abs(C2 * Beta_pos(j) - Positions(i, j)); % Equation (3.5)-part 2
                X2 = Beta_pos(j) - A2 * D_beta; % Equation (3.6)-part 2

                r1 = rand();
                r2 = rand();

                A3 = 2 * a * r1 - a; % Equation (3.3)
                C3 = 2 * r2; % Equation (3.4)

                D_delta = abs(C3 * Delta_pos(j) - Positions(i, j)); % Equation (3.5)-part 3
                X3 = Delta_pos(j) - A3 * D_delta; % Equation (3.5)-part 3

                Positions(i, j) = (X1 + X2 + X3) / 3; % Equation (3.7)
            end
        end

        l = l + 1;
        Convergence_curve(l) = Alpha_score;
    end
    
    fMin = Alpha_score;
    bestX = Alpha_pos;
    bestidx = Alpha_idx;
end
