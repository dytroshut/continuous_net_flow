% N=30 line graph, 11 snapshots with t=0..10 (k=10).
% Edges: semi-transparent blue rectangles, width ∝ total momentum (global scale),
%         narrower for a clean "wave" look.
% Nodes: large markers, blue→red by global density (gamma-boosted), drawn on top.
% Plot panels in a symmetric order around mid-time.

clear; clc;

%% Problem size / scaling
N       = 30;          % nodes
k       = 9;          % steps -> snapshots t = 0..10 (11 total)
v0      = 1;         % capacity scale (if FD block kept)
rho_hat = 0.4;         % jam density (probability scale)
eps_rho = 1e-5;        % positivity floor for quad_over_lin

% Snapshot labels (for titles)
tlabels = linspace(0,1,k+1);  % 0, 0.1, ..., 1.0

%% Directed line graph: two directed edges per undirected link
tails = []; heads = [];
for i = 1:N-1
    tails(end+1,1) = i;   heads(end+1,1) = i+1; % forward edge
    tails(end+1,1) = i+1; heads(end+1,1) = i;   % backward edge
end
m_edges = numel(tails);
D = sparse(1:m_edges, tails, -1, m_edges, N) + ...
    sparse(1:m_edges, heads,  1, m_edges, N);

% Forward/backward indices per undirected link j=1..N-1
ef = 2*(1:N-1) - 1;     % forward (j -> j+1)
eb = 2*(1:N-1);         % backward (j+1 -> j)

%% Endpoints: two bumps, clip to eps and renormalize
x   = (1:N)'; g = @(c,s) exp(-0.5*((x-c)./s).^2);
rho0 = g(4, 1.5);    rho0 = rho0 / sum(rho0);
rhoK = g(N-3, 1.5);  rhoK = rhoK / sum(rhoK);
rho0 = max(rho0, eps_rho); rho0 = rho0 / sum(rho0);
rhoK = max(rhoK, eps_rho); rhoK = rhoK / sum(rhoK);

%% CVX model (midpoint)
cvx_clear
cvx_begin
    try, cvx_solver mosek; catch, cvx_solver sdpt3; end
    cvx_precision best

    variables rho(N, k+1) m(m_edges, k)

    % Boundary + normalization
    rho(:,1)   == rho0;
    rho(:,end) == rhoK;
    sum(rho(:,1))   == 1;
    sum(rho(:,end)) == 1;

    % Interior positivity + normalization
    for i = 2:k
        rho(:,i) >= eps_rho;
        sum(rho(:,i)) == 1;
    end

    % Objective + constraints
    obj  = 0; 
    tiny = 1e-10;
    for i = 1:k
        % Continuity
        D' * m(:,i) == rho(:,i+1) - rho(:,i);

        % Midpoint densities on edges
        rho_tail = rho(tails, i);
        rho_head = rho(heads, i+1);
        rho_bar  = 0.5*(rho_tail + rho_head);

        % --- FD ONLY ON INTERIOR STEPS (i=2..k-1). Comment to remove FD. ---
        m(:,i) >= 0;
        if i >= 2 && i <= k-1
            rho_bar >= 0; rho_bar <= rho_hat;
            m(:,i) <= v0 * rho_bar - (v0 / rho_hat) * square(rho_bar);
        end
        % --------------------------------------------------------------------

        % Midpoint kinetic action
        e_term = 0;
        for e = 1:m_edges
            e_term = e_term + 0.5*quad_over_lin(m(e,i), rho_tail(e)) ...
                             + 0.5*quad_over_lin(m(e,i), rho_head(e));
        end
        obj = obj + e_term + tiny*sum_square(m(:,i));
    end
    minimize(obj)
cvx_end

fprintf('CVX status: %s | objective: %.6e\n', cvx_status, full(cvx_optval));
if ~(strcmpi(cvx_status,'Solved') || contains(cvx_status,'Inaccurate'))
    warning('Solve did not succeed; status = %s', cvx_status);
    return;
end

%% Global scales (shared across all subplots)
R = full(rho);                 % N x (k+1)
M = full(m);                   % (2N-2) x k
minR = min(R(:));              % global min density
maxR = max(R(:));              % global max density

% Total (forward+backward) momentum per undirected link
flow_tot = zeros(N-1, k);
for i = 1:k
    flow_tot(:,i) = M(ef,i) + M(eb,i);
end
maxFlow = max(flow_tot(:) + eps);   % global edge-width scale

%% Symmetric layout order around mid-time
% For k=10: [0,1,2,3,4,10,9,8,7,6,5]
left  = 0:floor(k/2)-1;
mid   = floor(k/2);
right = k:-1:ceil(k/2)+1;
t_order = [left, mid, right];

%% Plot all snapshots in symmetric order (2 rows x 6 cols; last slot unused)
figure('Name','11 snapshots (semi-transparent edges, large nodes)','Color','w');
ncols = 6; nrows = ceil((k+1)/ncols);  % 11 -> 2 rows
for p = 1:numel(t_order)
    t = t_order(p);
    subplot(nrows, ncols, p);
    % Use momentum from step i for drawing edges at snapshot t
    % (i = max(1, min(t, k)) maps t=0->i=1; t>=1 -> i=t)
    i = max(1, min(t, k));
    draw_snapshot_bluered_patches(R(:,t+1), M(:,i), ef, eb, minR, maxR, maxFlow);
    title(sprintf('t = %.1f', tlabels(t+1)));
    if p <= ncols, ylabel('\rho'); end
    if p > (nrows-1)*ncols, xlabel('node'); end
end
sgtitle('Global scales: 50% blue edges (width ∝ total momentum), nodes (blue→red by density)');


% ====== Plotting helpers ======

function draw_snapshot_bluered_patches(rho_t, m_i, ef, eb, minR, maxR, maxFlow)
% Draw snapshot with edges as semi-transparent blue rectangles (width ∝ flow),
% and large nodes on top, colored blue→red by global density (gamma-boosted).

N = numel(rho_t);
x = 1:N; y = zeros(1,N); hold on;

% Total momentum per undirected link
E = numel(ef);
tot = m_i(ef) + m_i(eb);                  % E x 1 (total flow magnitude)

% Edge widths (GLOBAL, narrower for a clean wave)
w0 = 0.35; wscale = 3.8;                  % tuned thinner
w  = w0 + wscale * (tot / maxFlow);

% --- Draw edges as rectangles centered at y=0 (50% transparency) ---
faceAlpha = 0.5;
edgeColor = 'none';
for j = 1:E
    halfh = 0.5*w(j);                     % half "height" of rectangle
    xx = [j, j+1, j+1, j];
    yy = [-halfh, -halfh, halfh, halfh];
    patch(xx, yy, [0 0 1], 'FaceAlpha', faceAlpha, ...
          'EdgeColor', edgeColor, 'Clipping','off');
end

% --- Draw nodes on top ---
den   = max(maxR - minR, eps);
gamma = 0.6;                               % <1 => stronger red at peaks
alpha = max(min((rho_t(:) - minR) / den, 1), 0) .^ gamma;  % 0..1
C     = [alpha, zeros(N,1), 1 - alpha];    % min→blue [0,0,1], max→red [1,0,0]

nodeSize = 110;
scatter(x, y, nodeSize, C, ...
        'filled', ...
        'MarkerEdgeColor', [0.25 0 0], ... % subtle dark red outline
        'LineWidth', 0.6, ...
        'Clipping','off');

% Axes styling
xlim([0.5, N+0.5]); ylim([-0.9, 0.9]);
yticks([]); grid on; box off;
set(gca, 'Layer','top');                   % nodes/axes on top
end