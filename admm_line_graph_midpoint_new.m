% ADMM displacement interpolation on a 30-node line with Greenshields FD.
% - Midpoint discretization (m_i couples rho_i and rho_{i+1})
% - Consensus m = q + u with FD projection on q
% - FD enforced on interior steps by default (i=2..k-1), to match CVX
% - Smooth rho-update via projected gradient w/ backtracking
% - Centered-in-time momentum for plotting (same look as your CVX figure)

clear; clc;

%% Problem size / discretization (same as your CVX version)
N       = 30;
k       = 5;                 % 6 snapshots: t=0:0.2:1
eps_rho = 1e-3;              % positivity floor in rho
tlabels = linspace(0,1,k+1);

%% Greenshields FD params
enforceFDInterior = true;    % true: enforce on i=2..k-1 only (CVX match)
v0      = 1.0;               % free-flow speed scale
rho_hat = 0.10;              % jam density (probability scale)

%% Build directed line graph (two directed edges per undirected link)
tails = []; heads = [];
for i = 1:N-1
    tails(end+1,1) = i;   heads(end+1,1) = i+1;  % forward
    tails(end+1,1) = i+1; heads(end+1,1) = i;    % backward
end
m_edges = numel(tails);
D = sparse(1:m_edges, tails, -1, m_edges, N) + ...
    sparse(1:m_edges, heads,  1, m_edges, N);

% indices for undirected links (for plotting total flow)
ef = 2*(1:N-1) - 1;   % forward
eb = 2*(1:N-1);       % backward

%% Endpoints: two Gaussian bumps, normalized & clipped
x   = (1:N)'; g = @(c,s) exp(-0.5*((x-c)./s).^2);
rho0 = g(4, 1.5);    rho0 = max(rho0/sum(rho0), eps_rho); rho0 = rho0/sum(rho0);
rhoK = g(N-3, 1.5);  rhoK = max(rhoK/sum(rhoK), eps_rho); rhoK = rhoK/sum(rhoK);

%% Variables (interior rho slices only; endpoints fixed)
rho = zeros(N, k-1);
for i = 1:k-1, t = i/k; rho(:,i) = (1-t)*rho0 + t*rhoK; end
rho = project_simplex_lb(rho, eps_rho);

m   = zeros(m_edges, k);          % momenta (directed)
q   = zeros(m_edges, k);          % consensus (FD-projected)
u   = zeros(m_edges, k);          % scaled duals for m=q
lam = zeros(N, k);                % duals for continuity

%% ADMM penalties and iteration controls
beta    = 60.0;                   % continuity penalty
gamma   = 50.0;                   % consensus penalty (m ~ q)
maxIter = 20000;
tol_pr  = 1e-7;
obj_hist = [];

% rho inner loop (projected gradient with backtracking)
rho_max_inner = 40;
rho_ss_init   = 0.20;
bt_shrink     = 0.5;
bt_c          = 1e-4;

DDT = D*D';                        % used in m-update

fprintf('ADMM + FD (Greenshields). N=%d, k=%d, directed edges=%d\n', N, k, m_edges);
fprintf('Iter   objective(kinetic)   ||r_cont||_2   ||r_cons||_2\n');

for it = 1:maxIter
    % Full rho array with endpoints
    R = zeros(N, k+1); 
    R(:,1)=rho0; 
    R(:,2:k)=rho; 
    R(:,k+1)=rhoK;

    %% (1) m-update: solve k independent SPD systems
    for i = 1:k
        rho_tail = max(R(tails, i),   eps_rho);
        rho_head = max(R(heads, i+1), eps_rho);
        Wi_diag  = 0.5./rho_tail + 0.5./rho_head;     % midpoint weight

        A   = spdiags(Wi_diag,0,m_edges,m_edges) + beta*DDT + gamma*speye(m_edges);
        rhs = beta * D * (R(:,i+1) - R(:,i)) - D * lam(:,i) + gamma*(q(:,i) - u(:,i));

        m(:,i) = A \ rhs;   % small system → backslash OK; use PCG for large N
    end

    %% (2) q-update: FD projection (elementwise clamp)
    % q^{t+1} = Proj_{FD(R)}(m^{t+1}+u^t)
    for i = 1:k
        z = m(:,i) + u(:,i);      % consensus target
        if enforceFDInterior && ~(i>=2 && i<=k-1)
            q(:,i) = max(z, 0);   % no FD on endpoints → nonnegativity only
        else
            rho_tail = max(R(tails, i),   eps_rho);
            rho_head = max(R(heads, i+1), eps_rho);
            rho_bar  = 0.5*(rho_tail + rho_head);
            qmax     = max( 0, v0*rho_bar - (v0/rho_hat)*(rho_bar.^2) );  % Greenshields
            q(:,i)   = min( max(z, 0), qmax );
        end
    end

    %% (3) rho-update: projected gradient with backtracking line search
    ss = rho_ss_init;
    for inner = 1:rho_max_inner
        [Lrho, grad] = Lrho_and_grad(rho, rho0, rhoK, m, lam, D, tails, heads, beta, eps_rho);
        rho_trial = project_simplex_lb(rho - ss*grad, eps_rho);

        [Lrho_trial, ~] = Lrho_and_grad(rho_trial, rho0, rhoK, m, lam, D, tails, heads, beta, eps_rho);

        decr = sum(sum(grad .* (rho_trial - rho)));
        if Lrho_trial <= Lrho + bt_c * ss * decr
            rho = rho_trial;
            ss  = ss / sqrt(bt_shrink);
        else
            ss  = ss * bt_shrink;
        end
    end

    %% (4) dual ascent
    R(:,2:k) = rho;

    r_cont2 = 0; r_cons2 = 0; obj = 0;
    for i = 1:k
        r_i = D' * m(:,i) - (R(:,i+1) - R(:,i));
        lam(:,i) = lam(:,i) + beta * r_i;
        r_cont2 = r_cont2 + norm(r_i,2)^2;

        % kinetic objective
        rho_tail = max(R(tails, i),   eps_rho);
        rho_head = max(R(heads, i+1), eps_rho);
        obj = obj + 0.5*sum( (m(:,i).^2)./rho_tail + (m(:,i).^2)./rho_head );
    end
    obj_hist = [obj_hist; obj];
    % consensus dual
    r_cons = m - q;
    u = u + r_cons;
    r_cons2 = sum(r_cons(:).^2);

    if mod(it,50)==0 || it==1
        fprintf('%4d   %14.6e   %10.3e   %10.3e\n', it, obj, sqrt(r_cont2), sqrt(r_cons2));
    end

    if sqrt(r_cont2) < tol_pr && sqrt(r_cons2) < tol_pr
        fprintf('Converged at iter %d | obj=%.6e | r_cont=%.2e | r_cons=%.2e\n', ...
            it, obj, sqrt(r_cont2), sqrt(r_cons2));
        break;
    end
end

%% Centered-in-time momentum for symmetric snapshots
R = zeros(N,k+1); R(:,1)=rho0; R(:,2:k)=rho; R(:,k+1)=rhoK;
Mdraw = zeros(size(m,1), k+1);
for t = 0:k
    iL = max(1, t); iR = min(k, t+1);
    Mdraw(:,t+1) = 0.5*( m(:,iL) + m(:,iR) );
end

% Scales for plot
minR = min(R(:)); maxR = max(R(:));
flow_tot_draw = zeros(N-1, k+1);
for t = 0:k
    flow_tot_draw(:,t+1) = Mdraw(ef,t+1) + Mdraw(eb,t+1);
end
maxFlow = max(flow_tot_draw(:) + eps);

%% Plot 6 snapshots in a 2×3 grid
figure('Name','ADMM+FD: 6 snapshots (centered momentum)','Color','w');
nrows = 2; ncols = 3;
for t = 0:k
    subplot(nrows, ncols, t+1);
    draw_snapshot_edges_nodes(R(:,t+1), Mdraw(:,t+1), ef, eb, minR, maxR, maxFlow);
    title(sprintf('$t=%.1f$', tlabels(t+1)), 'Interpreter','latex', 'FontSize', 15);
    if t >= (nrows-1)*ncols, xlabel('node', 'FontSize', 15); end
    if mod(t,ncols)==1, ylabel('\rho'); end
end



%%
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
cvx_obj_star = 3.159968e+03;    % <= your CVX value (or [] to omit)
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





%%
% ================= objective & gradient in rho (with m,lam fixed) =================
function [Lrho, grad] = Lrho_and_grad(rho, rho0, rhoK, m, lam, D, tails, heads, beta, eps_rho)
N = size(rho,1); k = size(m,2);
R = zeros(N,k+1); R(:,1)=rho0; R(:,2:k)=rho; R(:,k+1)=rhoK;

% residuals r_i
r = zeros(N,k);
for i = 1:k
    r(:,i) = D' * m(:,i) - (R(:,i+1) - R(:,i));
end

% objective in rho (kinetic + augmented continuity terms)
Lrho = 0;
for i = 1:k
    rho_tail = max(R(tails, i),   eps_rho);
    rho_head = max(R(heads, i+1), eps_rho);
    Lrho = Lrho + 0.5*sum( (m(:,i).^2)./rho_tail + (m(:,i).^2)./rho_head ) ...
                 - lam(:,i)'*(R(:,i+1) - R(:,i)) ...
                 + (beta/2)*sum( r(:,i).^2 );
end

% gradient w.r.t. interior slices rho(:,j) = R(:,j+1), j=1..k-1
grad = zeros(N,k-1);
for j = 1:k-1
    % dual+penalty parts: −lam_j + lam_{j+1} − β r_j + β r_{j+1}
    g = (-lam(:,j) + lam(:,j+1)) + (-beta*r(:,j) + beta*r(:,j+1));

    % kinetic parts at slice j+1:
    % - head contribution from step j, - tail contribution from step j+1
    denomH = max(R(heads, j+1), eps_rho).^2;
    denomT = max(R(tails, j+1), eps_rho).^2;
    g = g + accumarray(heads, -0.5*(m(:,j).^2)./denomH, [N,1]);
    g = g + accumarray(tails, -0.5*(m(:,j+1).^2)./denomT, [N,1]);

    grad(:,j) = g;
end
end

% ================= plotting helper (unchanged style) =====================
function draw_snapshot_edges_nodes(rho_t, m_draw, ef, eb, minR, maxR, maxFlow)
N = numel(rho_t); x = 1:N; y = zeros(1,N); hold on;
E = numel(ef); tot = m_draw(ef) + m_draw(eb);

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

scatter(x, y, 60, C, 'filled', ...
        'MarkerEdgeColor', [0.25 0 0], 'LineWidth', 0.6, 'Clipping','off');
xlim([0.5, N+0.5]); ylim([-0.7, 0.7]); yticks([]); grid on; box off; set(gca,'Layer','top');
end

% ========== column-wise simplex projection with lower bound =============
function Xproj = project_simplex_lb(X, lb)
[n,T]  = size(X);
tauSum = 1 - n*lb;
Xshift = max(X - lb, 0);
Xproj  = zeros(n,T);
for t = 1:T
    x = Xshift(:,t);
    u = sort(x,'descend');
    cssv = cumsum(u);
    rho = find(u > (cssv - tauSum)./(1:numel(u))', 1, 'last');
    theta = (cssv(rho) - tauSum)/rho;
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