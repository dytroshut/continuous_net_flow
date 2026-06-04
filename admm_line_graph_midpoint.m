% Displacement interpolation (W2) on a 30-node line graph, 6 snapshots t=0:0.2:1.
% ADMM without FD constraints. Smooth evolution via backtracking projected
% gradient for the rho-update. Plot style matches your CVX script.

clear; 
clc;

%% Problem size / styling (same as your CVX version)
N       = 30;
k       = 5;                       % 6 snapshots
eps_rho = 1e-3;                    % positivity floor
tlabels = linspace(0,1,k+1);

% Directed line graph (two directed edges per link)
tails = []; 
heads = [];
for i = 1:N-1
    tails(end+1,1) = i;   heads(end+1,1) = i+1;  % forward
    tails(end+1,1) = i+1; heads(end+1,1) = i;    % backward
end
m_edges = numel(tails);
D = sparse(1:m_edges, tails, -1, m_edges, N) + ...
    sparse(1:m_edges, heads,  1, m_edges, N);

% Forward/backward rows for undirected links j=1..N-1
ef = 2*(1:N-1) - 1;
eb = 2*(1:N-1);

%% Endpoints: two bumps, normalized & clipped
x   = (1:N)'; 
g = @(c,s) exp(-0.5*((x-c)./s).^2);
rho0 = g(4, 1.5);    
rho0 = max(rho0/sum(rho0), eps_rho); rho0 = rho0/sum(rho0);
rhoK = g(N-3, 1.5);  
rhoK = max(rhoK/sum(rhoK), eps_rho); rhoK = rhoK/sum(rhoK);

%% ========= ADMM for pure W2 (no FD) =========
% Variables
rho = zeros(N, k-1);                              % interior snapshots
for i = 1:k-1, t = i/k; 
    rho(:,i) = (1-t)*rho0 + t*rhoK; 
end
rho = project_simplex_lb(rho, eps_rho);           % per-slice projection

m   = zeros(m_edges, k);                          % momenta
lam = zeros(N, k);                                % duals for continuity

% Penalties / iteration controls
beta    = 60.0;          % continuity penalty (bigger → smoother)
maxIter = 7000;
tol_pr  = 1e-8;
obj_hist = [];
% ρ inner loop (projected gradient with backtracking)
rho_max_inner = 40;      % inner iterations per outer step
rho_ss_init   = 0.20;    % initial step size
bt_shrink     = 0.5;     % backtracking factor
bt_c          = 1e-4;    % Armijo slope constant

DDT = D*D';              % used in m-update

fprintf('Iter   objective        ||r_cont||\n');

for it = 1:maxIter
    % Build R with fixed endpoints
    R = zeros(N, k+1); R(:,1)=rho0; R(:,2:k)=rho; R(:,k+1)=rhoK;

    % ---- m-update: k independent SPD solves ----
    for i = 1:k
        rho_tail = max(R(tails, i),   eps_rho);
        rho_head = max(R(heads, i+1), eps_rho);
        Wi_diag  = 0.5./rho_tail + 0.5./rho_head;

        A   = spdiags(Wi_diag,0,m_edges,m_edges) + beta*DDT;
        rhs = beta * D * (R(:,i+1) - R(:,i)) - D * lam(:,i);

        % Small system → backslash is fine; switch to pcg for very large N.
        m(:,i) = A \ rhs;
    end

    % ---- ρ-update: projected gradient with backtracking line search ----
    % We minimize (in ρ) the augmented L over ρ with m,lam fixed:
    %   L_rho(ρ) = 0.5 * sum_i m_i^T W_i(ρ) m_i
    %              - sum_i lam_i^T (R_{i+1}-R_i)
    %              + (β/2) * sum_i ||D' m_i - (R_{i+1}-R_i)||^2
    % subject to each ρ_j ∈ simplex with lower bound eps_rho.
    ss = rho_ss_init;
    for inner = 1:rho_max_inner
        % Current objective & gradient
        [Lrho, grad] = Lrho_and_grad(rho, rho0, rhoK, m, lam, D, tails, heads, beta, eps_rho);

        % Gradient step then project (per slice)
        rho_trial = project_simplex_lb(rho - ss*grad, eps_rho);

        % Evaluate trial objective
        [Lrho_trial, ~] = Lrho_and_grad(rho_trial, rho0, rhoK, m, lam, D, tails, heads, beta, eps_rho);

        % Armijo condition: sufficient decrease
        decr = sum(sum(grad .* (rho_trial - rho)));
        if Lrho_trial <= Lrho + bt_c * ss * decr
            rho = rho_trial;
            ss  = ss / sqrt(bt_shrink);   % gently re-enlarge next step
        else
            ss  = ss * bt_shrink;         % backtrack
        end
    end

    % ---- dual ascent (continuity) ----
    R(:,2:k) = rho;
    r_cont_norm2 = 0; 
    obj = 0;
    for i = 1:k
        r_i = D' * m(:,i) - (R(:,i+1) - R(:,i));
        lam(:,i) = lam(:,i) + beta * r_i;
        r_cont_norm2 = r_cont_norm2 + norm(r_i,2)^2;

        rho_tail = max(R(tails, i),   eps_rho);
        rho_head = max(R(heads, i+1), eps_rho);
        obj = obj + 0.5*sum( (m(:,i).^2)./rho_tail + (m(:,i).^2)./rho_head );
    end
    r_cont = sqrt(r_cont_norm2);
    obj_hist = [obj_hist; obj];

    if mod(it,50)==0 || it==1
        fprintf('%4d   %12.5e   %10.3e\n', it, obj, r_cont);
    end
    if r_cont < tol_pr
        fprintf('Converged at iter %d | obj=%.6e | r_cont=%.2e\n', it, obj, r_cont);
        break;
    end
end

%% Centered-in-time momentum for symmetric snapshots (same plotting as before)
R = zeros(N,k+1); R(:,1)=rho0; R(:,2:k)=rho; R(:,k+1)=rhoK;

Mdraw = zeros(size(m,1), k+1);
for t = 0:k
    iL = max(1, t);
    iR = min(k, t+1);
    Mdraw(:,t+1) = 0.5 * ( m(:,iL) + m(:,iR) );
end

% Global scales for plotting
minR = min(R(:));  maxR = max(R(:));
flow_tot_draw = zeros(N-1, k+1);
for t = 0:k
    flow_tot_draw(:,t+1) = Mdraw(ef,t+1) + Mdraw(eb,t+1);
end
maxFlow = max(flow_tot_draw(:) + eps);

%% Plot 6 snapshots in a 2×3 grid (identical style)
figure('Name','6 snapshots (ADMM W2, centered momentum)','Color','w');
nrows = 2; ncols = 3;
for t = 0:k
    subplot(nrows, ncols, t+1);
    draw_snapshot_edges_nodes(R(:,t+1), Mdraw(:,t+1), ef, eb, minR, maxR, maxFlow);
    title(sprintf('$t=%.1f$', tlabels(t+1)), 'Interpreter','latex', 'FontSize', 15);
    if t >= (nrows-1)*ncols, xlabel('node', 'FontSize', 15); end
    if mod(t,ncols)==1, ylabel('\rho'); end
end


%% Plot convergence 
% --- Convergence plot: tight x, padded y, large fonts ---
figure('Name','ADMM convergence (objective)','Color','w');

x = 1:numel(obj_hist);                  % or 1:nIter if you keep nIter
plot(x, obj_hist, '-', 'LineWidth', 2.5); 
hold on; grid on; box on;

xlabel('iteration', 'FontSize', 14);
ylabel('kinetic objective', 'FontSize', 14);
title('ADMM convergence (objective)', 'FontSize', 16);

% Tight x-limits
xlim([x(1), x(end)]);

% Y-limits with padding (include CVX baseline if present)
y_all = obj_hist(:);
cvx_obj_star = 111.675;    % <= your CVX value (or [] to omit)
if ~isempty(cvx_obj_star) && isfinite(cvx_obj_star)
    y_all = [y_all; cvx_obj_star];
end
ymin = min(y_all);
ymax = max(y_all);
ypad = 0.08 * max(ymax - ymin, eps);   % 8% vertical padding
ylim([ymin - ypad, ymax + ypad]);

% Optional CVX baseline (dashed)
if ~isempty(cvx_obj_star) && isfinite(cvx_obj_star)
    yline(cvx_obj_star, 'k--', 'LineWidth', 2.5);
    lg = legend('ADMM objective','CVX optimum', 'Location','northeast');
else
    lg = legend('ADMM objective', 'Location','northeast');
end

% Large tick/legend fonts
set(gca, 'FontSize', 16);
set(lg,  'FontSize', 14);


% figure('Name','ADMM convergence (objective)','Color','w');
% plot(1:it, obj_hist, '-', 'LineWidth', 2); 
% hold on; 
% grid on;
% xlabel('iteration'); 
% ylabel('kinetic objective');
% title('ADMM convergence (objective)');
% %axis tight;
% 
% cvx_obj_star = 111.675;
% % Optional CVX baseline
% if ~isempty(cvx_obj_star) && isfinite(cvx_obj_star)
%     % yline(cvx_obj_star, 'k--', 'LineWidth', 3, ...
%     %     'Label', 'CVX optimum', 'LabelHorizontalAlignment','left');
%     yline(cvx_obj_star, 'k--', 'LineWidth', 3);
%     legend('ADMM objective','CVX optimum','Location','northeast');
% else
%     legend('ADMM objective','Location','northeast');
% end



%%
% ===== objective & gradient in ρ (with m,lam fixed) =====
function [Lrho, grad] = Lrho_and_grad(rho, rho0, rhoK, m, lam, D, tails, heads, beta, eps_rho)
N = size(rho,1); k = size(m,2);
R = zeros(N,k+1); R(:,1)=rho0; R(:,2:k)=rho; R(:,k+1)=rhoK;

% residuals r_i = D' m_i - (R_{i+1} - R_i)
r = zeros(N,k);
for i = 1:k
    r(:,i) = D' * m(:,i) - (R(:,i+1) - R(:,i));
end

% objective
Lrho = 0;
for i = 1:k
    rho_tail = max(R(tails, i),   eps_rho);
    rho_head = max(R(heads, i+1), eps_rho);
    Lrho = Lrho + 0.5*sum( (m(:,i).^2)./rho_tail + (m(:,i).^2)./rho_head ) ...
                 - lam(:,i)'*(R(:,i+1) - R(:,i)) ...
                 + (beta/2)*sum( r(:,i).^2 );
end

% gradient w.r.t. interior slices ρ_j = R(:,j+1), j=1..k-1
grad = zeros(N,k-1);
for j = 1:k-1
    % lam/beta contributions: −lam_{j} + lam_{j+1} − β r_{j} + β r_{j+1}
    g = (-lam(:,j) + lam(:,j+1)) + (-beta*r(:,j) + beta*r(:,j+1));

    % kinetic contributions:
    %  (head, step j):  0.5 m_j^2 / R(head,j+1)
    %  (tail, step j+1):0.5 m_{j+1}^2 / R(tail,j+1)
    denomH = max(R(heads, j+1), eps_rho);
    denomT = max(R(tails, j+1), eps_rho);
    g = g + accumarray(heads, -0.5*(m(:,j).^2)./(denomH.^2), [N,1]);
    g = g + accumarray(tails, -0.5*(m(:,j+1).^2)./(denomT.^2), [N,1]);

    grad(:,j) = g;
end
end

% ===== plotting helper (unchanged style) =====
function draw_snapshot_edges_nodes(rho_t, m_draw, ef, eb, minR, maxR, maxFlow)
N = numel(rho_t); x = 1:N; y = zeros(1,N); hold on;
E = numel(ef);
tot = m_draw(ef) + m_draw(eb);

w0 = 0.18; wscale = 1.2;
w  = w0 + wscale * (tot / maxFlow);

faceAlpha = 0.3; edgeColor = 'none';
for j = 1:E
    halfh = 0.5*w(j);
    patch([j j+1 j+1 j],[ -halfh -halfh halfh halfh ],...
          [0 0 1], 'FaceAlpha', faceAlpha, 'EdgeColor', edgeColor, 'Clipping','off');
end

den = max(maxR - minR, eps);
gamma = 0.6;
alpha = max(min((rho_t(:) - minR) / den, 1), 0) .^ gamma;
C     = [alpha, zeros(N,1), 1 - alpha];

scatter(x, y, 60, C, 'filled', 'MarkerEdgeColor', [0.25 0 0], 'LineWidth', 0.6, 'Clipping','off');
xlim([0.5, N+0.5]); ylim([-0.7, 0.7]); yticks([]); grid on; box off; set(gca,'Layer','top');
end

% ===== simplex projection with lower bound (column-wise) =====
function Xproj = project_simplex_lb(X, lb)
[n,T] = size(X);
tau_sum = 1 - n*lb;
Xshift  = max(X - lb, 0);
Xproj   = zeros(n,T);
for t = 1:T
    x = Xshift(:,t);
    u = sort(x,'descend');
    cssv = cumsum(u);
    rho = find(u > (cssv - tau_sum)./(1:numel(u))', 1, 'last');
    theta = (cssv(rho) - tau_sum)/rho;
    w = max(x - theta, 0);
    Xproj(:,t) = w + lb;
    s = sum(Xproj(:,t));
    if abs(s-1) > 1e-12
        Xproj(:,t) = Xproj(:,t) + (1 - s)/n;
        Xproj(:,t) = max(Xproj(:,t), lb);
        Xproj(:,t) = Xproj(:,t)/sum(Xproj(:,t));
    end
end
end