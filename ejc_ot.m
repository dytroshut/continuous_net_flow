%% admm_fd_ot_on_lwr_greenshields_network.m
%
% ADMM solver for FD-constrained dynamic OT on the LWR baseline network.
%
% This version is matched to the revised LWR baseline with curved
% Greenshields FD:
%
%   Q(rho) = v0*rho*(1-rho/rho_hat).
%
% The ADMM problem is:
%
%   minimize sum_{i,e} dt * ell_e^2 *
%       [ 0.5*m_{e,i}^2/rho_tail + 0.5*m_{e,i}^2/rho_head ]
%
% subject to
%
%   rho(:,i+1) = rho(:,i) + dt * B*m(:,i),
%   rho(:,1)   = rho0,
%   rho(:,end) = rhoT,
%   sum rho(:,i) = 1,
%   m >= 0,
%   m <= Q(rho_bar),
%
% where rho_bar is computed using physical road density:
%
%   rho_phys = road_mass / cell_length.
%
% For sink edges, the FD density is taken from the road tail cell.
%
% Requirement:
%   Optimization Toolbox, for fmincon.

clear; clc; close all;

%% ------------------------------------------------------------------------
%  Load LWR baseline result
%% ------------------------------------------------------------------------

baseline_file_candidates = { ...
    'baseline_random_network_lwr_greenshields_tiny_result.mat', ...
    'baseline_random_network_lwr_triangular_cvx_tiny_result.mat', ...
    'baseline_random_network_lwr_multi_sinks_result.mat', ...
    'baseline_random_network_lwr_multi_sinks_cvx_small_result.mat'};

baseline_file = '';

for q = 1:length(baseline_file_candidates)
    if exist(baseline_file_candidates{q}, 'file') == 2
        baseline_file = baseline_file_candidates{q};
        break;
    end
end

if isempty(baseline_file)
    error('No baseline result file found. Run the LWR baseline script first.');
end

fprintf('Loading baseline file: %s\n', baseline_file);
S = load(baseline_file);

net             = S.net;
exit_nodes      = S.exit_nodes;
sink_edges      = S.sink_edges;
sink_id_of_node = S.sink_id_of_node;

rho0_road       = S.rho0;
rhoT_road       = S.rhoT_road;
rhoT_sink       = S.rhoT_sink;
sink_mass0      = S.sink_mass0;

rho_lwr_save    = S.rho_save;
sink_lwr_save   = S.sink_save;
time_lwr_save   = S.time_save;

Tfinal          = S.Tfinal;
rho_hat         = S.rho_hat;
rho_color_max   = S.rho_color_max;

if isfield(S, 'v0')
    v0 = S.v0;
elseif isfield(S, 'vf')
    v0 = S.vf;
else
    v0 = 0.30;
end

rho_c = rho_hat / 2;
q_max = greenshields_flux(rho_c, v0, rho_hat);

E = net.E;
M = net.M;
Nroad = E*M;
Nsink = length(exit_nodes);
Naug = Nroad + Nsink;

cell_length_vec = net.cell_length(:);

fprintf('E = %d, M = %d, road cells = %d, sinks = %d\n', E, M, Nroad, Nsink);
fprintf('LWR final time Tfinal = %.6f\n', Tfinal);
fprintf('v0 = %.6f, rho_hat = %.6f, rho_c = %.6f, q_max = %.6f\n', ...
    v0, rho_hat, rho_c, q_max);

%% ------------------------------------------------------------------------
%  Build endpoint distributions on augmented graph
%% ------------------------------------------------------------------------

rho0_aug = [rho0_road(:).*cell_length_vec; sink_mass0(:)];
rho0_aug = max(rho0_aug, 0);
rho0_aug = rho0_aug / sum(rho0_aug);

rhoT_road_mass_lwr = rhoT_road(:).*cell_length_vec;
sink_target = rhoT_sink(:);

terminal_road_residue = sum(rhoT_road_mass_lwr);

if sum(sink_target) > 1e-14
    sink_target = sink_target + terminal_road_residue * sink_target / sum(sink_target);
else
    sink_target = ones(Nsink,1)/Nsink;
end

rhoT_aug = [zeros(Nroad,1); sink_target(:)];
rhoT_aug = max(rhoT_aug, 0);
rhoT_aug = rhoT_aug / sum(rhoT_aug);

fprintf('Initial total mass = %.12f\n', sum(rho0_aug));
fprintf('Terminal total mass = %.12f\n', sum(rhoT_aug));
fprintf('Initial road mass = %.6e\n', sum(rho0_aug(1:Nroad)));
fprintf('Terminal road mass = %.6e\n', sum(rhoT_aug(1:Nroad)));
fprintf('Terminal sink mass = %.6e\n', sum(rhoT_aug(Nroad+1:end)));

fprintf('Initial max physical road density = %.6e\n', ...
    max(rho0_aug(1:Nroad)./cell_length_vec));
fprintf('rho_hat = %.6e\n', rho_hat);

%% ------------------------------------------------------------------------
%  Build augmented directed transport graph
%% ------------------------------------------------------------------------

[tails, heads, link_type, link_length] = build_augmented_transport_links( ...
    net, sink_edges, sink_id_of_node, Nsink);

m_edges = length(tails);

fprintf('Number of directed OT links = %d\n', m_edges);
fprintf('  road links     = %d\n', sum(link_type == 1));
fprintf('  junction links = %d\n', sum(link_type == 2));
fprintf('  sink links     = %d\n', sum(link_type == 3));

B = sparse(tails, (1:m_edges)', -1, Naug, m_edges) + ...
    sparse(heads, (1:m_edges)',  1, Naug, m_edges);

%% ------------------------------------------------------------------------
%  OT time discretization
%% ------------------------------------------------------------------------

T_OT_ratio = 0.70;
T_OT = T_OT_ratio * Tfinal;

K = 12;
dt_ot = T_OT / K;

time_ot_save = linspace(0, T_OT, K+1)';

fprintf('ADMM time intervals K = %d\n', K);
fprintf('OT prescribed time T_OT = %.6f\n', T_OT);
fprintf('OT time ratio T_OT/Tfinal = %.3f\n', T_OT_ratio);
fprintf('OT dt = %.6f\n', dt_ot);

%% ------------------------------------------------------------------------
%  Variable indexing
%% ------------------------------------------------------------------------

n_rho = Naug*(K+1);
n_m   = m_edges*K;
n_x   = n_rho + n_m;

idx_rho = @(a,i) (i-1)*Naug + a;
idx_m   = @(e,i) n_rho + (i-1)*m_edges + e;

%% ------------------------------------------------------------------------
%  Build affine constraint matrix for projection
%% ------------------------------------------------------------------------

[Aeq, beq] = build_affine_constraints(Naug, m_edges, K, B, rho0_aug, rhoT_aug, ...
    idx_rho, idx_m, n_x, dt_ot);

fprintf('Affine projection constraints: %d rows\n', size(Aeq,1));

AA = Aeq*Aeq';
AA = AA + 1e-10*speye(size(AA));

%% ------------------------------------------------------------------------
%  ADMM parameters
%% ------------------------------------------------------------------------

admm_rho = 20.0;
max_admm_iter = 80;

tol_primal = 5e-5;
tol_dual   = 5e-5;

eps_rho = 1e-8;
tiny_kinetic = 1e-8;

%% ------------------------------------------------------------------------
%  Initialization
%% ------------------------------------------------------------------------

R_init = zeros(Naug,K+1);
for i = 1:K+1
    theta = (i-1)/K;
    R_init(:,i) = (1-theta)*rho0_aug + theta*rhoT_aug;
    R_init(:,i) = max(R_init(:,i), eps_rho);
    R_init(:,i) = R_init(:,i)/sum(R_init(:,i));
end

M_init = zeros(m_edges,K);

x = pack_vars(R_init, M_init);
z = project_affine(x, Aeq, beq, AA);
u_dual = zeros(n_x,1);

x = z;

%% ------------------------------------------------------------------------
%  fmincon options for the x-update
%% ------------------------------------------------------------------------

fmincon_options = optimoptions('fmincon', ...
    'Algorithm', 'interior-point', ...
    'Display', 'none', ...
    'SpecifyObjectiveGradient', false, ...
    'SpecifyConstraintGradient', false, ...
    'MaxIterations', 200, ...
    'MaxFunctionEvaluations', 5e5, ...
    'OptimalityTolerance', 1e-7, ...
    'StepTolerance', 1e-10, ...
    'ConstraintTolerance', 1e-8);

lb = zeros(n_x,1);
ub = inf(n_x,1);

% Probability-mass upper bound.
for i = 1:K+1
    for a = 1:Naug
        ub(idx_rho(a,i)) = 1;
    end
end

% Physical road-density upper bound in mass variables:
% road mass <= rho_hat * cell_length.
for i = 1:K+1
    for a = 1:Nroad
        ub(idx_rho(a,i)) = rho_hat * cell_length_vec(a);
    end
end

%% ------------------------------------------------------------------------
%  ADMM iterations
%% ------------------------------------------------------------------------

history.obj = zeros(max_admm_iter,1);
history.primal = zeros(max_admm_iter,1);
history.dual = zeros(max_admm_iter,1);
history.fd_violation = zeros(max_admm_iter,1);

fprintf('\nStarting ADMM...\n');

for iter = 1:max_admm_iter

    z_old = z;

    y = z - u_dual;

    obj_handle = @(xx) objective_x_update(xx, y, admm_rho, Naug, m_edges, K, ...
        tails, heads, link_length, tiny_kinetic, dt_ot);

    nonlcon_handle = @(xx) fd_constraints_greenshields(xx, Naug, m_edges, K, ...
        tails, heads, Nroad, cell_length_vec, v0, rho_hat);

    [x, ~, exitflag] = fmincon(obj_handle, x, [], [], [], [], lb, ub, ...
        nonlcon_handle, fmincon_options);

    if exitflag <= 0
        fprintf('  fmincon warning at ADMM iter %d, exitflag = %d\n', iter, exitflag);
    end

    z = project_affine(x + u_dual, Aeq, beq, AA);

    u_dual = u_dual + x - z;

    primal_res = norm(x-z);
    dual_res = admm_rho*norm(z-z_old);

    [R_tmp, M_tmp] = unpack_vars(x, Naug, m_edges, K);
    fd_viol = compute_fd_violation_greenshields(R_tmp, M_tmp, tails, heads, ...
        Nroad, cell_length_vec, v0, rho_hat);
    kin_obj = dt_ot * kinetic_action(R_tmp, M_tmp, tails, heads, link_length, tiny_kinetic);

    history.obj(iter) = kin_obj;
    history.primal(iter) = primal_res;
    history.dual(iter) = dual_res;
    history.fd_violation(iter) = fd_viol;

    fprintf('iter %3d | obj %.4e | r %.3e | s %.3e | FD viol %.3e\n', ...
        iter, kin_obj, primal_res, dual_res, fd_viol);

    if primal_res < tol_primal && dual_res < tol_dual && fd_viol < 5e-6
        history.obj = history.obj(1:iter);
        history.primal = history.primal(1:iter);
        history.dual = history.dual(1:iter);
        history.fd_violation = history.fd_violation(1:iter);
        fprintf('ADMM converged at iteration %d.\n', iter);
        break;
    end
end

%% ------------------------------------------------------------------------
%  Use affine projected variable as final solution
%% ------------------------------------------------------------------------

[R_sol, M_sol] = unpack_vars(z, Naug, m_edges, K);

R_sol = max(R_sol, 0);
M_sol = max(M_sol, 0);

for i = 1:K+1
    R_sol(:,i) = R_sol(:,i)/sum(R_sol(:,i));
end

%% ------------------------------------------------------------------------
%  Diagnostics
%% ------------------------------------------------------------------------

endpoint_err_0 = norm(R_sol(:,1)-rho0_aug,1);
endpoint_err_T = norm(R_sol(:,end)-rhoT_aug,1);

cont_err = zeros(K,1);
for i = 1:K
    cont_err(i) = norm(R_sol(:,i+1)-R_sol(:,i)-dt_ot*B*M_sol(:,i),1);
end

fd_violation = compute_fd_violation_greenshields(R_sol, M_sol, tails, heads, ...
    Nroad, cell_length_vec, v0, rho_hat);
final_obj = dt_ot * kinetic_action(R_sol, M_sol, tails, heads, link_length, tiny_kinetic);

fprintf('\nFinal diagnostics\n');
fprintf('endpoint error t=0 = %.3e\n', endpoint_err_0);
fprintf('endpoint error t=T = %.3e\n', endpoint_err_T);
fprintf('max continuity error = %.3e\n', max(cont_err));
fprintf('FD violation = %.3e\n', fd_violation);
fprintf('final kinetic objective = %.6e\n', final_obj);

%% ------------------------------------------------------------------------
%  Recover road densities and sink masses for plotting
%% ------------------------------------------------------------------------

rho_ot_save = zeros(E,M,K+1);
sink_ot_save = zeros(Nsink,K+1);

for i = 1:K+1
    road_mass_i = R_sol(1:Nroad,i);
    road_density_i = road_mass_i ./ cell_length_vec;

    rho_ot_save(:,:,i) = reshape(road_density_i,[E,M]);
    sink_ot_save(:,i) = R_sol(Nroad+1:end,i);
end

road_mass_ot = zeros(K+1,1);
sink_mass_ot = zeros(K+1,1);
total_mass_ot = zeros(K+1,1);
maxrho_ot = zeros(K+1,1);

for i = 1:K+1
    road_density_i = rho_ot_save(:,:,i);
    sink_mass_i = sink_ot_save(:,i);

    road_mass_ot(i) = sum(road_density_i(:).*cell_length_vec);
    sink_mass_ot(i) = sum(sink_mass_i);
    total_mass_ot(i) = road_mass_ot(i) + sink_mass_ot(i);
    maxrho_ot(i) = max(road_density_i,[],'all');
end

%% ------------------------------------------------------------------------
%  Capacity ratio and FD dot data
%% ------------------------------------------------------------------------

cap_ratio = zeros(m_edges,K);
rho_bar_all = zeros(m_edges*K,1);
m_all = zeros(m_edges*K,1);

cnt = 0;

for i = 1:K
    for e = 1:m_edges
        cnt = cnt + 1;

        rb_phys = edge_physical_mid_density(R_sol, tails(e), heads(e), i, ...
            Nroad, cell_length_vec);

        Q = greenshields_flux(rb_phys, v0, rho_hat);

        cap_ratio(e,i) = M_sol(e,i)/max(Q,1e-12);
        rho_bar_all(cnt) = rb_phys;
        m_all(cnt) = M_sol(e,i);
    end
end

fprintf('max capacity ratio M/Q = %.6e\n', max(cap_ratio(:)));
fprintf('mean capacity ratio M/Q = %.6e\n', mean(cap_ratio(:)));
fprintf('max physical OT density = %.6e\n', max(rho_bar_all));

%% ------------------------------------------------------------------------
%  Plot ADMM snapshots
%% ------------------------------------------------------------------------

snapshot_ids_ot = unique(round(linspace(1,K+1,6)));

figure('Color','w','Position',[50,80,1450,430]);

for j = 1:length(snapshot_ids_ot)
    sid = snapshot_ids_ot(j);

    subplot(1,length(snapshot_ids_ot),j);
    plot_network_density_with_sinks(net,exit_nodes,rho_ot_save(:,:,sid), ...
        sink_ot_save(:,sid),rho_color_max);
    title(sprintf('t = %.2f',time_ot_save(sid)));
end

%sgtitle('ADMM FD-constrained OT evolution');

%% ------------------------------------------------------------------------
%  Direct comparison: LWR row versus ADMM OT row
%% ------------------------------------------------------------------------

num_snap = 6;

idx_ot = unique(round(linspace(1,K+1,num_snap)));
t_query = time_ot_save(idx_ot);

idx_lwr = zeros(size(idx_ot));
for j = 1:length(t_query)
    [~,idx_lwr(j)] = min(abs(time_lwr_save-t_query(j)));
end

figure('Color','w','Position',[50,50,1450,780]);

for j = 1:length(idx_ot)

    subplot(2,length(idx_ot),j);
    plot_network_density_with_sinks(net,exit_nodes,rho_lwr_save(:,:,idx_lwr(j)), ...
        sink_lwr_save(:,idx_lwr(j)),rho_color_max);
    title(sprintf('LWR, t = %.2f',time_lwr_save(idx_lwr(j))));

    subplot(2,length(idx_ot),length(idx_ot)+j);
    plot_network_density_with_sinks(net,exit_nodes,rho_ot_save(:,:,idx_ot(j)), ...
        sink_ot_save(:,idx_ot(j)),rho_color_max);
    title(sprintf('ADMM OT, t = %.2f',time_ot_save(idx_ot(j))));
end

sgtitle('Comparison: LWR baseline versus ADMM FD-constrained OT');

%% ------------------------------------------------------------------------
%  Mass curves
%% ------------------------------------------------------------------------

figure('Color','w','Position',[100,100,760,460]);

plot(time_lwr_save,S.road_mass_save,'-o','LineWidth',2);
hold on;
plot(time_lwr_save,S.sink_mass_save,'-o','LineWidth',2);
plot(time_ot_save,road_mass_ot,'--s','LineWidth',2);
plot(time_ot_save,sink_mass_ot,'--s','LineWidth',2);

xlabel('time');
ylabel('mass');
title('Road mass and sink mass: LWR versus ADMM FD-OT');
legend('LWR road','LWR sink','ADMM OT road','ADMM OT sink','Location','best');
grid on;

%% ------------------------------------------------------------------------
%  Maximum density
%% ------------------------------------------------------------------------

figure('Color','w','Position',[100,100,760,460]);

plot(time_lwr_save,S.maxrho_save,'-o','LineWidth',2);
hold on;
plot(time_ot_save,maxrho_ot,'--s','LineWidth',2);
yline(rho_c,'--','LineWidth',1.5);
yline(rho_hat,':','LineWidth',1.5);

xlabel('time');
ylabel('maximum road density');
title('Maximum road density: LWR versus OT');
legend('LWR','ADMM OT','\rho_c','\rho_{hat}','Location','best');
grid on;

%% ------------------------------------------------------------------------
%  FD dot plot: ADMM solution
%% ------------------------------------------------------------------------

rho_grid = linspace(0, rho_hat, 400);
Q_grid = greenshields_flux(rho_grid, v0, rho_hat);

figure('Color','w','Position',[100,100,700,500]);

scatter(rho_bar_all, m_all, 18, 'filled');
hold on;
plot(rho_grid, Q_grid, 'k-', 'LineWidth', 2);
xline(rho_c, '--', 'LineWidth', 1.5);

xlabel('$\rho_{\rm bar}$', 'Interpreter', 'latex');
ylabel('$m$', 'Interpreter', 'latex');
title('ADMM FD-constrained OT: edge-time pairs');
legend('ADMM edge-time pairs', '$Q(\rho)$', '$\rho_c$', ...
    'Interpreter', 'latex', 'Location', 'best');
grid on;

%% ------------------------------------------------------------------------
%  Capacity ratio histogram
%% ------------------------------------------------------------------------

figure('Color','w','Position',[100,100,760,440]);

histogram(cap_ratio(:),30);
xlabel('$m/Q(\rho)$','Interpreter','latex');
ylabel('count');
title('FD capacity ratio for ADMM FD-OT links');
grid on;

%% ------------------------------------------------------------------------
%  ADMM convergence plots
%% ------------------------------------------------------------------------

figure('Color','w','Position',[100,100,760,460]);

semilogy(history.primal,'LineWidth',2);
hold on;
semilogy(history.dual,'LineWidth',2);
semilogy(history.fd_violation + 1e-16,'LineWidth',2);

xlabel('ADMM iteration');
ylabel('residual');
title('ADMM convergence diagnostics');
legend('primal residual','dual residual','FD violation','Location','best');
grid on;

%% ------------------------------------------------------------------------
%  Save result
%% ------------------------------------------------------------------------

save('admm_fd_ot_on_lwr_greenshields_result.mat', ...
    'R_sol','M_sol','rho_ot_save','sink_ot_save','time_ot_save', ...
    'road_mass_ot','sink_mass_ot','total_mass_ot','maxrho_ot', ...
    'cap_ratio','rho_bar_all','m_all','tails','heads','link_type','link_length', ...
    'B','K','Tfinal','T_OT','T_OT_ratio','dt_ot','v0','rho_hat','rho_c', ...
    'rho_color_max','history','endpoint_err_0','endpoint_err_T', ...
    'cont_err','fd_violation','final_obj');

fprintf('\nSaved ADMM OT result to admm_fd_ot_on_lwr_greenshields_result.mat\n');

%% =========================================================================
%  Helper functions
%% =========================================================================

function [link_tail, link_head, link_type, link_length] = build_augmented_transport_links( ...
    net, sink_edges, sink_id_of_node, Nsink)

    E = net.E;
    M = net.M;
    Nroad = E*M;

    link_tail = [];
    link_head = [];
    link_type = [];
    link_length = [];

    road_id = @(e,k) sub2ind([E,M],e,k);

    for e = 1:E
        for k = 1:M-1
            tail = road_id(e,k);
            head = road_id(e,k+1);

            link_tail(end+1,1) = tail;
            link_head(end+1,1) = head;
            link_type(end+1,1) = 1;
            link_length(end+1,1) = net.cell_length(e,k);
        end
    end

    Nnodes = length(net.node_x);

    for n = 1:Nnodes

        in_edges = net.incoming_edges{n};
        out_edges = net.outgoing_edges{n};

        if isempty(in_edges)
            continue;
        end

        for a = 1:length(in_edges)
            e_in = in_edges(a);
            tail = road_id(e_in,M);

            if sink_edges(e_in)
                sink_id = sink_id_of_node(n);

                if sink_id > 0
                    head = Nroad + sink_id;

                    link_tail(end+1,1) = tail;
                    link_head(end+1,1) = head;
                    link_type(end+1,1) = 3;
                    link_length(end+1,1) = net.cell_length(e_in,M);
                end

                continue;
            end

            if isempty(out_edges)
                continue;
            end

            for b = 1:length(out_edges)
                e_out = out_edges(b);
                head = road_id(e_out,1);

                x_tail = net.edge_cell_x(e_in,M);
                y_tail = net.edge_cell_y(e_in,M);
                x_head = net.edge_cell_x(e_out,1);
                y_head = net.edge_cell_y(e_out,1);

                ell_len = sqrt((x_tail-x_head)^2+(y_tail-y_head)^2);
                ell_len = max(ell_len,0.5*(net.cell_length(e_in,M)+net.cell_length(e_out,1)));

                link_tail(end+1,1) = tail;
                link_head(end+1,1) = head;
                link_type(end+1,1) = 2;
                link_length(end+1,1) = ell_len;
            end
        end
    end

    assert(max(link_head) <= Nroad+Nsink);
    assert(min(link_tail) >= 1);
end

function [Aeq, beq] = build_affine_constraints(Naug, m_edges, K, B, rho0, rhoT, ...
    idx_rho, idx_m, n_x, dt_ot)

    eq_rows = Naug + Naug + (K+1) + K*Naug;

    ii = [];
    jj = [];
    vv = [];
    beq = zeros(eq_rows,1);

    row = 0;

    for a = 1:Naug
        row = row + 1;
        ii(end+1,1) = row;
        jj(end+1,1) = idx_rho(a,1);
        vv(end+1,1) = 1;
        beq(row) = rho0(a);
    end

    for a = 1:Naug
        row = row + 1;
        ii(end+1,1) = row;
        jj(end+1,1) = idx_rho(a,K+1);
        vv(end+1,1) = 1;
        beq(row) = rhoT(a);
    end

    for i = 1:K+1
        row = row + 1;
        for a = 1:Naug
            ii(end+1,1) = row;
            jj(end+1,1) = idx_rho(a,i);
            vv(end+1,1) = 1;
        end
        beq(row) = 1;
    end

    for i = 1:K
        for a = 1:Naug
            row = row + 1;

            ii(end+1,1) = row;
            jj(end+1,1) = idx_rho(a,i+1);
            vv(end+1,1) = 1;

            ii(end+1,1) = row;
            jj(end+1,1) = idx_rho(a,i);
            vv(end+1,1) = -1;

            [~, e_list, bval_list] = find(B(a,:));

            for q = 1:length(e_list)
                e = e_list(q);
                bval = bval_list(q);

                ii(end+1,1) = row;
                jj(end+1,1) = idx_m(e,i);
                vv(end+1,1) = -dt_ot*bval;
            end
        end
    end

    Aeq = sparse(ii,jj,vv,eq_rows,n_x);
end

function z = project_affine(y, Aeq, beq, AA)
    residual = Aeq*y - beq;
    lambda = AA \ residual;
    z = y - Aeq'*lambda;
end

function x = pack_vars(R,M)
    x = [R(:); M(:)];
end

function [R,M] = unpack_vars(x,Naug,m_edges,K)
    n_rho = Naug*(K+1);
    R = reshape(x(1:n_rho),[Naug,K+1]);
    M = reshape(x(n_rho+1:end),[m_edges,K]);
end

function val = objective_x_update(x,y,admm_rho,Naug,m_edges,K,tails,heads, ...
    link_length,tiny,dt_ot)

    [R,M] = unpack_vars(x,Naug,m_edges,K);

    val = dt_ot * kinetic_action(R,M,tails,heads,link_length,tiny) ...
        + 0.5*admm_rho*sum((x-y).^2);
end

function val = kinetic_action(R,M,tails,heads,link_length,tiny)

    [m_edges,K] = size(M);
    val = 0;

    for i = 1:K
        for e = 1:m_edges
            rt = R(tails(e),i);
            rh = R(heads(e),i+1);
            mm = M(e,i);
            ell = link_length(e);

            val = val + 0.5*ell^2*mm^2/(rt+tiny) ...
                      + 0.5*ell^2*mm^2/(rh+tiny);
        end
    end
end

function [c,ceq] = fd_constraints_greenshields(x,Naug,m_edges,K,tails,heads, ...
    Nroad, cell_length_vec, v0, rho_hat)

    [R,M] = unpack_vars(x,Naug,m_edges,K);

    c = zeros(m_edges*K,1);
    row = 0;

    for i = 1:K
        for e = 1:m_edges
            row = row + 1;

            rb_phys = edge_physical_mid_density(R, tails(e), heads(e), i, ...
                Nroad, cell_length_vec);

            Q = greenshields_flux(rb_phys, v0, rho_hat);

            c(row) = M(e,i) - Q;
        end
    end

    ceq = [];
end

function viol = compute_fd_violation_greenshields(R,M,tails,heads, ...
    Nroad, cell_length_vec, v0, rho_hat)

    [m_edges,K] = size(M);
    viol = 0;

    for i = 1:K
        for e = 1:m_edges
            rb_phys = edge_physical_mid_density(R, tails(e), heads(e), i, ...
                Nroad, cell_length_vec);

            Q = greenshields_flux(rb_phys, v0, rho_hat);
            viol = max(viol, M(e,i)-Q);
        end
    end

    viol = max(viol,0);
end

function rb_phys = edge_physical_mid_density(R, tail, head, i, Nroad, cell_length_vec)

    rho_tail_phys = R(tail,i) / cell_length_vec(tail);

    if head <= Nroad
        rho_head_phys = R(head,i+1) / cell_length_vec(head);
        rb_phys = 0.5*(rho_tail_phys + rho_head_phys);
    else
        rb_phys = rho_tail_phys;
    end

end

function q = greenshields_flux(rho, v0, rho_hat)

    rho_clip = min(max(rho,0),rho_hat);
    q = rho_clip .* v0 .* (1 - rho_clip ./ rho_hat);

end

function plot_network_density_with_sinks(net,exit_nodes,rho,sink_mass,rho_color_max)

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
            a0 = (k-1)/M;
            a1 = k/M;

            x0 = (1-a0)*xt + a0*xh;
            y0 = (1-a0)*yt + a0*yh;
            x1 = (1-a1)*xt + a1*xh;
            y1 = (1-a1)*yt + a1*yh;

            c = rho(e,k)/rho_color_max;
            c = min(max(c,0),1);

            plot([x0,x1],[y0,y1], ...
                'LineWidth',4.5, ...
                'Color',density_color(c));
        end
    end

    plot(net.node_x,net.node_y,'k.','MarkerSize',6);

    if ~isempty(exit_nodes)
        s = sink_mass(:);

        if max(s) > 0
            sink_color_value = s/max(s);
        else
            sink_color_value = zeros(size(s));
        end

        scatter(net.node_x(exit_nodes),net.node_y(exit_nodes), ...
            70,sink_color_value,'filled','MarkerEdgeColor','k');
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
    idx = round(1+255*c);
    idx = max(1,min(256,idx));
    color = cmap(idx,:);
end