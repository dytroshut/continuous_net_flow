%% baseline_random_network_lwr_greenshields_tiny.m
%
% Tiny LWR / CTM baseline for comparison with FD-constrained OT.
%
% This version uses the curved Greenshields fundamental diagram:
%
%   Q(rho) = v0*rho*(1-rho/rho_hat).
%
% The demand and supply functions are induced by this concave flux:
%
%   D(rho) = Q(rho),   rho <= rho_c,
%          = q_max,    rho >  rho_c,
%
%   S(rho) = q_max,    rho <= rho_c,
%          = Q(rho),   rho >  rho_c.
%
% The parameters are chosen to make the FD constraint visibly active:
% lower free-flow speed and lower jam density.
%
% Important:
%   Non-selected dead ends are closed, so no mass is lost.

clear; clc; close all;

%% ------------------------------------------------------------------------
%  Random seed
%% ------------------------------------------------------------------------

rng(7);

%% ------------------------------------------------------------------------
%  Network and traffic parameters
%% ------------------------------------------------------------------------

gridN = 4;
cells_per_edge = 1;

L = 1.0;
perturb_std = 0.025;

% Curved Greenshields FD parameters.
v0 = 0.30;          % free-flow speed
rho_hat = 0.45;     % jam density

rho_c = rho_hat / 2;
q_max = greenshields_flux(rho_c, v0, rho_hat);

CFL = 0.45;

% Lower capacity and speed require a longer simulation horizon.
Tmax = 80.0;
road_mass_tol = 1e-5;

num_sinks_desired = 3;

%% ------------------------------------------------------------------------
%  Build random directed Manhattan network
%% ------------------------------------------------------------------------

net = build_random_directed_manhattan_network(gridN, L, perturb_std, cells_per_edge);

E = net.E;
M = net.M;
Ncells = E * M;

[exit_nodes, sink_edges, sink_id_of_node] = ...
    find_reduced_boundary_sink_nodes_and_edges(net, num_sinks_desired);

Nsink = length(exit_nodes);

dx_min = min(net.cell_length(:));
dt = CFL * dx_min / v0;
Ntmax = ceil(Tmax / dt);
dt = Tmax / Ntmax;

fprintf('Tiny random directed Manhattan network with Greenshields FD\n');
fprintf('gridN = %d\n', gridN);
fprintf('road edges = %d\n', E);
fprintf('cells per road edge = %d\n', M);
fprintf('desired sink nodes = %d\n', num_sinks_desired);
fprintf('actual sink nodes = %d\n', Nsink);
fprintf('road cells = %d\n', Ncells);
fprintf('Tmax = %.4f, Ntmax = %d, dt = %.4e\n', Tmax, Ntmax, dt);
fprintf('v0 = %.4f, rho_c = %.4f, rho_hat = %.4f, q_max = %.4f\n', ...
    v0, rho_c, rho_hat, q_max);

%% ------------------------------------------------------------------------
%  Initial road density: concentrated near one corner, total mass one
%% ------------------------------------------------------------------------

xcell = net.edge_cell_x;
ycell = net.edge_cell_y;

source_center = [0.10, 0.10];

% Concentrated source, but normalized with hard cap below.
sigma_source = 0.12;

rho0_shape = exp(-((xcell - source_center(1)).^2 + ...
                   (ycell - source_center(2)).^2) / (2*sigma_source^2));

% Normalize to total mass one while enforcing rho0 <= 0.95*rho_hat.
rho0 = normalize_density_with_cap(rho0_shape, net, 0.95*rho_hat, 1.0);

sink_mass0 = zeros(Nsink, 1);

% Visualization scale only.
rho_color_max = 0.90 * rho_hat;

fprintf('Initial road mass = %.12f\n', network_road_mass(rho0, net));
fprintf('Initial sink mass = %.12f\n', sum(sink_mass0));
fprintf('Initial total mass = %.12f\n', network_road_mass(rho0, net) + sum(sink_mass0));
fprintf('Initial max road density = %.6e\n', max(rho0, [], 'all'));
fprintf('Initial max density / rho_hat = %.6f\n', max(rho0, [], 'all') / rho_hat);
fprintf('Plot color scale rho_color_max = %.6e\n', rho_color_max);

%% ------------------------------------------------------------------------
%  Run LWR / CTM with reduced absorbing sinks
%% ------------------------------------------------------------------------

rho = rho0;
sink_mass = sink_mass0;

save_count = 101;
save_every = max(1, floor(Ntmax / (save_count - 1)));

rho_save = [];
sink_save = [];
time_save = [];
road_mass_save = [];
sink_mass_save = [];
total_mass_save = [];
maxrho_save = [];

save_id = 1;
[rho_save, sink_save, time_save, road_mass_save, sink_mass_save, ...
    total_mass_save, maxrho_save] = save_state(save_id, rho_save, sink_save, ...
    time_save, road_mass_save, sink_mass_save, total_mass_save, maxrho_save, ...
    rho, sink_mass, 0, net);

Tfinal = Tmax;
last_step = Ntmax;

for n = 1:Ntmax

    [rho, sink_mass] = ctm_network_step_multi_sinks(rho, sink_mass, net, ...
        sink_edges, sink_id_of_node, dt, v0, rho_hat);

    rho = max(rho, 0);
    rho = min(rho, rho_hat);

    t = n * dt;

    if mod(n, save_every) == 0 || n == Ntmax
        save_id = save_id + 1;
        [rho_save, sink_save, time_save, road_mass_save, sink_mass_save, ...
            total_mass_save, maxrho_save] = save_state(save_id, rho_save, sink_save, ...
            time_save, road_mass_save, sink_mass_save, total_mass_save, maxrho_save, ...
            rho, sink_mass, t, net);
    end

    if network_road_mass(rho, net) <= road_mass_tol
        Tfinal = t;
        last_step = n;

        save_id = save_id + 1;
        [rho_save, sink_save, time_save, road_mass_save, sink_mass_save, ...
            total_mass_save, maxrho_save] = save_state(save_id, rho_save, sink_save, ...
            time_save, road_mass_save, sink_mass_save, total_mass_save, maxrho_save, ...
            rho, sink_mass, t, net);

        fprintf('Stopping: road mass below tolerance at t = %.6f\n', Tfinal);
        break;
    end

end

rhoT_road = rho;
rhoT_sink = sink_mass;

fprintf('\nFinal summary\n');
fprintf('Tfinal = %.6f\n', Tfinal);
fprintf('last step = %d\n', last_step);
fprintf('Final road mass = %.12f\n', network_road_mass(rhoT_road, net));
fprintf('Final sink mass = %.12f\n', sum(rhoT_sink));
fprintf('Final total mass = %.12f\n', network_road_mass(rhoT_road, net) + sum(rhoT_sink));

%% ------------------------------------------------------------------------
%  Build augmented endpoint distributions for OT
%% ------------------------------------------------------------------------

rho0_aug = [rho0(:); sink_mass0(:)];
rhoT_aug = [rhoT_road(:); rhoT_sink(:)];

fprintf('Augmented initial total mass = %.12f\n', ...
    sum_augmented_mass(rho0_aug, net, Nsink));
fprintf('Augmented final total mass   = %.12f\n', ...
    sum_augmented_mass(rhoT_aug, net, Nsink));

%% ------------------------------------------------------------------------
%  Plots
%% ------------------------------------------------------------------------

figure('Color', 'w', 'Position', [80, 80, 620, 560]);
plot_network_geometry(net, exit_nodes);
title('Tiny randomly deformed directed network with reduced sinks');

%%
figure('Color', 'w', 'Position', [80, 80, 1180, 480]);

subplot(1,2,1);
plot_network_density_with_sinks(net, exit_nodes, rho0, sink_mass0, rho_color_max);
title('$\rho_0$', 'Interpreter', 'latex');

subplot(1,2,2);
plot_network_density_with_sinks(net, exit_nodes, rhoT_road, rhoT_sink, rho_color_max);
title('$\rho_T$: absorbed sink distribution', 'Interpreter', 'latex');

sgtitle('LWR baseline endpoints for FD-OT comparison');

snapshot_ids = unique(round(linspace(1, length(time_save), 6)));

%%
figure('Color', 'w', 'Position', [50, 80, 1450, 430]);

for kplot = 1:length(snapshot_ids)
    sid = snapshot_ids(kplot);

    subplot(1, length(snapshot_ids), kplot);
    plot_network_density_with_sinks(net, exit_nodes, rho_save(:, :, sid), ...
        sink_save(:, sid), rho_color_max);
    title(sprintf('t = %.2f', time_save(sid)));
end

%sgtitle('LWR / CTM evolution with Greenshields FD');

%%
figure('Color', 'w', 'Position', [100, 100, 760, 460]);

plot(time_save, road_mass_save, '-o', 'LineWidth', 2);
hold on;
plot(time_save, sink_mass_save, '-o', 'LineWidth', 2);
plot(time_save, total_mass_save, 'k--', 'LineWidth', 2);

xlabel('time');
ylabel('mass');
title('LWR: road mass, sink mass, and total mass');
legend('road mass', 'sink mass', 'total mass', 'Location', 'best');
grid on;

%%
figure('Color', 'w', 'Position', [100, 100, 760, 460]);

plot(time_save, maxrho_save, '-o', 'LineWidth', 2);
hold on;
yline(rho_c, '--', 'LineWidth', 1.5);
yline(rho_hat, ':', 'LineWidth', 1.5);

xlabel('time');
ylabel('maximum road density');
title('LWR: maximum road density');
legend('max road density', '\rho_c', '\rho_{hat}', 'Location', 'best');
grid on;

figure('Color', 'w', 'Position', [100, 100, 760, 440]);

bar(rhoT_sink, 'LineWidth', 1.2);
xlabel('sink index');
ylabel('absorbed mass');
%title('LWR: final absorbed mass at each selected sink');
grid on;

%% ------------------------------------------------------------------------
%  Density-flux relation on road cells
%% ------------------------------------------------------------------------

rho_grid = linspace(0, rho_hat, 400);
q_grid = greenshields_flux(rho_grid, v0, rho_hat);

figure('Color', 'w', 'Position', [100, 100, 700, 500]);

scatter(rho0(:), greenshields_flux(rho0(:), v0, rho_hat), 18, 'filled');
hold on;
scatter(rhoT_road(:), greenshields_flux(rhoT_road(:), v0, rho_hat), 18, 'filled');
plot(rho_grid, q_grid, 'k-', 'LineWidth', 2);
xline(rho_c, '--', 'LineWidth', 1.5);

xlabel('$\rho$', 'Interpreter', 'latex');
ylabel('$Q(\rho)$', 'Interpreter', 'latex');
%title('LWR baseline: Greenshields density--flux relation');
legend('$\rho_0$', '$\rho_T$ road cells', '$Q(\rho)$', '$\rho_c$', ...
       'Interpreter', 'latex', 'Location', 'best');
grid on;

%% ------------------------------------------------------------------------
%  Save data
%% ------------------------------------------------------------------------

save('baseline_random_network_lwr_greenshields_tiny_result.mat', ...
    'net', ...
    'exit_nodes', ...
    'sink_edges', ...
    'sink_id_of_node', ...
    'rho0', ...
    'rhoT_road', ...
    'rhoT_sink', ...
    'rho0_aug', ...
    'rhoT_aug', ...
    'sink_mass0', ...
    'rho_save', ...
    'sink_save', ...
    'time_save', ...
    'road_mass_save', ...
    'sink_mass_save', ...
    'total_mass_save', ...
    'maxrho_save', ...
    'Tfinal', ...
    'Tmax', ...
    'last_step', ...
    'v0', ...
    'rho_hat', ...
    'rho_c', ...
    'q_max', ...
    'rho_color_max', ...
    'gridN', ...
    'cells_per_edge', ...
    'perturb_std', ...
    'CFL', ...
    'dt', ...
    'num_sinks_desired');

fprintf('\nSaved file: baseline_random_network_lwr_greenshields_tiny_result.mat\n');

%% =========================================================================
%  Local functions
%% =========================================================================

function net = build_random_directed_manhattan_network(gridN, L, perturb_std, cells_per_edge)

    node_id = @(i,j) (j-1)*gridN + i;

    node_x = zeros(gridN*gridN, 1);
    node_y = zeros(gridN*gridN, 1);
    node_ij = zeros(gridN*gridN, 2);

    for j = 1:gridN
        for i = 1:gridN

            id = node_id(i,j);

            x0 = (i-1) * L / (gridN-1);
            y0 = (j-1) * L / (gridN-1);

            px = perturb_std * randn;
            py = perturb_std * randn;

            if i == 1 || i == gridN
                px = 0.20 * px;
            end
            if j == 1 || j == gridN
                py = 0.20 * py;
            end

            node_x(id) = min(max(x0 + px, 0), L);
            node_y(id) = min(max(y0 + py, 0), L);
            node_ij(id,:) = [i, j];
        end
    end

    edge_tail = [];
    edge_head = [];
    edge_type = {};

    for j = 1:gridN
        for i = 1:gridN-1
            edge_tail(end+1,1) = node_id(i,j);
            edge_head(end+1,1) = node_id(i+1,j);
            edge_type{end+1,1} = 'east';
        end
    end

    for j = 1:gridN-1
        for i = 1:gridN
            edge_tail(end+1,1) = node_id(i,j);
            edge_head(end+1,1) = node_id(i,j+1);
            edge_type{end+1,1} = 'north';
        end
    end

    E = length(edge_tail);
    M = cells_per_edge;

    edge_cell_x = zeros(E, M);
    edge_cell_y = zeros(E, M);
    cell_length = zeros(E, M);
    edge_length = zeros(E, 1);

    for e = 1:E
        tail = edge_tail(e);
        head = edge_head(e);

        x0 = node_x(tail);
        y0 = node_y(tail);
        x1 = node_x(head);
        y1 = node_y(head);

        len = sqrt((x1-x0)^2 + (y1-y0)^2);
        edge_length(e) = len;

        for k = 1:M
            alpha = (k - 0.5) / M;
            edge_cell_x(e,k) = (1-alpha)*x0 + alpha*x1;
            edge_cell_y(e,k) = (1-alpha)*y0 + alpha*y1;
            cell_length(e,k) = len / M;
        end
    end

    Nnodes = gridN * gridN;
    incoming_edges = cell(Nnodes, 1);
    outgoing_edges = cell(Nnodes, 1);

    for e = 1:E
        tail = edge_tail(e);
        head = edge_head(e);

        outgoing_edges{tail} = [outgoing_edges{tail}, e];
        incoming_edges{head} = [incoming_edges{head}, e];
    end

    net.gridN = gridN;
    net.L = L;
    net.E = E;
    net.M = M;

    net.node_x = node_x;
    net.node_y = node_y;
    net.node_ij = node_ij;

    net.edge_tail = edge_tail;
    net.edge_head = edge_head;
    net.edge_type = edge_type;

    net.edge_length = edge_length;
    net.cell_length = cell_length;

    net.edge_cell_x = edge_cell_x;
    net.edge_cell_y = edge_cell_y;

    net.cell_x = edge_cell_x(:);
    net.cell_y = edge_cell_y(:);

    net.incoming_edges = incoming_edges;
    net.outgoing_edges = outgoing_edges;

end

function [exit_nodes, sink_edges, sink_id_of_node] = ...
    find_reduced_boundary_sink_nodes_and_edges(net, num_sinks_desired)

    gridN = net.gridN;
    E = net.E;

    candidate_sink_edges = false(E,1);

    for e = 1:E
        head = net.edge_head(e);
        head_ij = net.node_ij(head,:);
        i_head = head_ij(1);
        j_head = head_ij(2);

        is_east_edge = strcmp(net.edge_type{e}, 'east');
        is_north_edge = strcmp(net.edge_type{e}, 'north');

        if is_east_edge && i_head == gridN
            candidate_sink_edges(e) = true;
        end

        if is_north_edge && j_head == gridN
            candidate_sink_edges(e) = true;
        end
    end

    candidate_nodes = unique(net.edge_head(candidate_sink_edges));

    score = net.node_x(candidate_nodes) + net.node_y(candidate_nodes);
    [~, order] = sort(score);
    candidate_nodes = candidate_nodes(order);

    if length(candidate_nodes) <= num_sinks_desired
        exit_nodes = candidate_nodes;
    else
        pick_id = round(linspace(1, length(candidate_nodes), num_sinks_desired));
        exit_nodes = candidate_nodes(pick_id);
    end

    sink_id_of_node = zeros(length(net.node_x), 1);
    for s = 1:length(exit_nodes)
        sink_id_of_node(exit_nodes(s)) = s;
    end

    sink_edges = false(E,1);
    for e = 1:E
        head = net.edge_head(e);
        if sink_id_of_node(head) > 0
            sink_edges(e) = true;
        end
    end

end

function [rho_new, sink_mass_new] = ctm_network_step_multi_sinks(rho, sink_mass, net, ...
    sink_edges, sink_id_of_node, dt, v0, rho_hat)

    E = net.E;
    M = net.M;

    rho_new = rho;
    sink_mass_new = sink_mass;

    F_internal = zeros(E, max(M-1,0));

    for e = 1:E
        for k = 1:M-1
            D = demand_greenshields(rho(e,k), v0, rho_hat);
            S = supply_greenshields(rho(e,k+1), v0, rho_hat);
            F_internal(e,k) = min(D, S);
        end
    end

    F_in_to_node = zeros(E, 1);
    F_out_of_node = zeros(E, 1);

    Nnodes = length(net.node_x);

    for n = 1:Nnodes

        in_edges_all = net.incoming_edges{n};
        out_edges = net.outgoing_edges{n};

        if isempty(in_edges_all)
            continue;
        end

        remaining_in_edges = [];

        for a = 1:length(in_edges_all)
            e = in_edges_all(a);

            if sink_edges(e)
                f = demand_greenshields(rho(e,M), v0, rho_hat);
                F_in_to_node(e) = f;

                sink_id = sink_id_of_node(n);
                if sink_id > 0
                    sink_mass_new(sink_id) = sink_mass_new(sink_id) + dt * f;
                end
            else
                remaining_in_edges = [remaining_in_edges, e]; %#ok<AGROW>
            end
        end

        if isempty(remaining_in_edges)
            continue;
        end

        if isempty(out_edges)
            for a = 1:length(remaining_in_edges)
                e = remaining_in_edges(a);
                F_in_to_node(e) = 0;
            end
            continue;
        end

        nin = length(remaining_in_edges);
        nout = length(out_edges);

        D_in = zeros(nin, 1);
        for a = 1:nin
            e = remaining_in_edges(a);
            D_in(a) = demand_greenshields(rho(e,M), v0, rho_hat);
        end

        S_out = zeros(nout, 1);
        for b = 1:nout
            e = out_edges(b);
            S_out(b) = supply_greenshields(rho(e,1), v0, rho_hat);
        end

        beta = ones(nin, nout) / nout;

        desired = zeros(nin, nout);
        for a = 1:nin
            for b = 1:nout
                desired(a,b) = beta(a,b) * D_in(a);
            end
        end

        actual = desired;

        for b = 1:nout
            request_b = sum(desired(:,b));
            if request_b > S_out(b) && request_b > 1e-14
                actual(:,b) = desired(:,b) * (S_out(b) / request_b);
            end
        end

        for a = 1:nin
            e = remaining_in_edges(a);
            F_in_to_node(e) = sum(actual(a,:));
        end

        for b = 1:nout
            e = out_edges(b);
            F_out_of_node(e) = sum(actual(:,b));
        end

    end

    for e = 1:E
        for k = 1:M

            if k == 1
                inflow = F_out_of_node(e);
            else
                inflow = F_internal(e,k-1);
            end

            if k == M
                outflow = F_in_to_node(e);
            else
                outflow = F_internal(e,k);
            end

            dxk = net.cell_length(e,k);
            rho_new(e,k) = rho(e,k) + dt/dxk * (inflow - outflow);

        end
    end

end

function D = demand_greenshields(rho, v0, rho_hat)

    rho_c = rho_hat / 2;
    q_max = greenshields_flux(rho_c, v0, rho_hat);

    rho = min(max(rho, 0), rho_hat);

    if rho <= rho_c
        D = greenshields_flux(rho, v0, rho_hat);
    else
        D = q_max;
    end

end

function S = supply_greenshields(rho, v0, rho_hat)

    rho_c = rho_hat / 2;
    q_max = greenshields_flux(rho_c, v0, rho_hat);

    rho = min(max(rho, 0), rho_hat);

    if rho <= rho_c
        S = q_max;
    else
        S = greenshields_flux(rho, v0, rho_hat);
    end

end

function q = greenshields_flux(rho, v0, rho_hat)

    rho_clip = min(max(rho, 0), rho_hat);
    q = rho_clip .* v0 .* (1 - rho_clip ./ rho_hat);

end

function rho = normalize_density_with_cap(rho_shape, net, rho_cap, target_mass)

    rho_shape = max(rho_shape, 0);

    if sum(rho_shape(:)) <= 0
        error('rho_shape has zero mass.');
    end

    max_possible_mass = rho_cap * sum(net.cell_length(:));

    if target_mass > max_possible_mass + 1e-12
        error('Target mass %.6f exceeds capacity %.6f. Increase rho_hat or network size.', ...
            target_mass, max_possible_mass);
    end

    lo = 0;
    hi = 1;

    mass_hi = network_road_mass(min(hi*rho_shape, rho_cap), net);

    while mass_hi < target_mass
        hi = 2*hi;
        mass_hi = network_road_mass(min(hi*rho_shape, rho_cap), net);

        if hi > 1e12
            error('Bisection upper bound failed in normalize_density_with_cap.');
        end
    end

    for it = 1:100
        mid = 0.5*(lo+hi);
        rho_mid = min(mid*rho_shape, rho_cap);
        mass_mid = network_road_mass(rho_mid, net);

        if mass_mid < target_mass
            lo = mid;
        else
            hi = mid;
        end
    end

    rho = min(hi*rho_shape, rho_cap);

    current_mass = network_road_mass(rho, net);
    deficit = target_mass - current_mass;

    if abs(deficit) > 1e-10
        free = rho < rho_cap - 1e-10;
        free_capacity_mass = sum((rho_cap - rho(free)) .* net.cell_length(free));

        if free_capacity_mass > 1e-14
            rho(free) = rho(free) + deficit * ...
                (rho_cap - rho(free)) / free_capacity_mass;
            rho = min(max(rho,0), rho_cap);
        end
    end

end

function m = network_road_mass(rho, net)

    m = sum(rho(:) .* net.cell_length(:));

end

function total = sum_augmented_mass(rho_aug, net, Nsink)

    Nroad = net.E * net.M;

    road_density = rho_aug(1:Nroad);
    sink_mass = rho_aug(Nroad+1:Nroad+Nsink);

    total = sum(road_density(:) .* net.cell_length(:)) + sum(sink_mass(:));

end

function [rho_save, sink_save, time_save, road_mass_save, sink_mass_save, ...
    total_mass_save, maxrho_save] = save_state(save_id, rho_save, sink_save, ...
    time_save, road_mass_save, sink_mass_save, total_mass_save, maxrho_save, ...
    rho, sink_mass, t, net)

    rho_save(:, :, save_id) = rho;
    sink_save(:, save_id) = sink_mass;
    time_save(save_id, 1) = t;

    road_mass_save(save_id, 1) = network_road_mass(rho, net);
    sink_mass_save(save_id, 1) = sum(sink_mass);
    total_mass_save(save_id, 1) = road_mass_save(save_id, 1) + sink_mass_save(save_id, 1);
    maxrho_save(save_id, 1) = max(rho, [], 'all');

end

function plot_network_geometry(net, exit_nodes)

    hold on;

    for e = 1:net.E
        tail = net.edge_tail(e);
        head = net.edge_head(e);

        x0 = net.node_x(tail);
        y0 = net.node_y(tail);
        x1 = net.node_x(head);
        y1 = net.node_y(head);

        plot([x0,x1], [y0,y1], 'k-', 'LineWidth', 1.1);

        xm = 0.65*x0 + 0.35*x1;
        ym = 0.65*y0 + 0.35*y1;
        dx = 0.13*(x1-x0);
        dy = 0.13*(y1-y0);

        quiver(xm, ym, dx, dy, 0, 'Color', [0.2 0.2 0.2], ...
            'MaxHeadSize', 1.5, 'LineWidth', 0.8);
    end

    plot(net.node_x, net.node_y, 'ko', 'MarkerSize', 4, 'MarkerFaceColor', 'w');

    scatter(net.node_x(exit_nodes), net.node_y(exit_nodes), ...
        70, 'filled', 'MarkerFaceColor', [0.9 0.1 0.1], ...
        'MarkerEdgeColor', 'k');

    axis equal;
    axis([0 net.L 0 net.L]);
    box on;
    xlabel('x');
    ylabel('y');

end

function plot_network_density_with_sinks(net, exit_nodes, rho, sink_mass, rho_color_max)

    hold on;

    for e = 1:net.E
        tail = net.edge_tail(e);
        head = net.edge_head(e);

        xt = net.node_x(tail);
        yt = net.node_y(tail);
        xh = net.node_x(head);
        yh = net.node_y(head);

        M = net.M;

        for k = 1:M

            a0 = (k-1) / M;
            a1 = k / M;

            x0 = (1-a0)*xt + a0*xh;
            y0 = (1-a0)*yt + a0*yh;
            x1 = (1-a1)*xt + a1*xh;
            y1 = (1-a1)*yt + a1*yh;

            c = rho(e,k) / rho_color_max;
            c = min(max(c, 0), 1);

            plot([x0,x1], [y0,y1], ...
                'LineWidth', 4.5, ...
                'Color', density_color(c));
        end
    end

    plot(net.node_x, net.node_y, 'k.', 'MarkerSize', 6);

    if ~isempty(exit_nodes)
        s = sink_mass(:);

        if max(s) > 0
            sink_color_value = s / max(s);
        else
            sink_color_value = zeros(size(s));
        end

        scatter(net.node_x(exit_nodes), net.node_y(exit_nodes), ...
            70, sink_color_value, 'filled', 'MarkerEdgeColor', 'k');
    end

    axis equal;
    axis([0 net.L 0 net.L]);
    box on;
    xlabel('x');
    ylabel('y');

    colormap(parula);
    caxis([0 1]);
    %cb = colorbar;
    %cb.Label.String = 'normalized road density / sink mass';

end

function color = density_color(c)

    cmap = parula(256);
    idx = round(1 + 255*c);
    idx = max(1, min(256, idx));
    color = cmap(idx, :);

end