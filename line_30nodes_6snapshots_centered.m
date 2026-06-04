function line_30nodes_6snapshots_centered()
% N=30 line graph, 6 snapshots with t = 0:0.2:1 (k=5).
% Centered-in-time edge plotting: m_draw(t) = 0.5*(m_{max(1,t)} + m_{min(k,t+1)}).
% Edges: semi-transparent blue rectangles, width ∝ total momentum (smaller, proportional).
% Nodes: large markers, blue→red by global density (gamma-boosted), drawn on top.
% Layout: 2 rows × 3 columns. Titles use LaTeX math (not bold).

clear; clc;

%% Problem size / scaling
N       = 50;          % nodes
k       = 5;           % steps -> snapshots t = 0..5 (6 total) => 0:0.2:1
v0      = 2;         % capacity scale (if FD block kept)
% rho_hat = 1;         % jam density (probability scale)
rho_hat = 0.4;         % jam density (probability scale)
eps_rho = 1e-3;        % positivity floor for quad_over_lin

tlabels = linspace(0,1,k+1);  % 0, 0.2, 0.4, 0.6, 0.8, 1.0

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

%% Build centered-in-time momenta for plotting
R = full(rho);               % N x (k+1)
M = full(m);                 % (2N-2) x k

Mdraw = zeros(size(M,1), k+1);
for t = 0:k
    iL = max(1, t);
    iR = min(k, t+1);
    Mdraw(:,t+1) = 0.5 * ( M(:,iL) + M(:,iR) );
end

% Global scales (based on what we draw)
minR = min(R(:));  maxR = max(R(:));
flow_tot_draw = zeros(N-1, k+1);
for t = 0:k
    flow_tot_draw(:,t+1) = Mdraw(ef,t+1) + Mdraw(eb,t+1); % total fwd+back per link
end
maxFlow = max(flow_tot_draw(:) + eps);

%% Plot 6 snapshots in a 2x3 grid, LaTeX math labels for time (not bold)
figure('Name','6 snapshots (centered momentum, slim edges)','Color','w');
nrows = 2; ncols = 3;

for t = 0:k
    subplot(nrows, ncols, t+1);
    draw_snapshot_edges_nodes(R(:,t+1), Mdraw(:,t+1), ef, eb, minR, maxR, maxFlow);
    title(sprintf('$t=%.1f$', tlabels(t+1)), 'Interpreter','latex', 'FontSize', 15);
    if t >= (nrows-1)*ncols, xlabel('node', 'FontSize', 15); end
    if mod(t,ncols)==1, ylabel('\rho'); end
end
%sgtitle('single-lane line graph');
end

% ====== Plotting helper ======
function draw_snapshot_edges_nodes(rho_t, m_draw, ef, eb, minR, maxR, maxFlow)
% Edges as semi-transparent blue rectangles (width ∝ flow), nodes large blue→red on top.

N = numel(rho_t);
x = 1:N; y = zeros(1,N); hold on;

% Total momentum per undirected link
E = numel(ef);
tot = m_draw(ef) + m_draw(eb);          % change to abs(m_draw(ef) - m_draw(eb)) for directional magnitude

% Edge widths (smaller but proportional)
w0 = 0.18; 
wscale = 1.2;                           % slimmer than before, same proportions
w  = w0 + wscale * (tot / maxFlow);

% Draw edges as rectangles (50% transparency)
faceAlpha = 0.3; edgeColor = 'none';
for j = 1:E
    halfh = 0.5*w(j);
    patch([j j+1 j+1 j],[ -halfh -halfh halfh halfh ],...
          [0 0 1], 'FaceAlpha', faceAlpha, 'EdgeColor', edgeColor, 'Clipping','off');
end

% Nodes: global blue→red, gamma boosts peak visibility
den   = max(maxR - minR, eps);
gamma = 0.6;
alpha = max(min((rho_t(:) - minR) / den, 1), 0) .^ gamma;  % 0..1
C     = [alpha, zeros(N,1), 1 - alpha];                    % min→blue, max→red

nodeSize = 60;
scatter(x, y, nodeSize, C, ...
        'filled', ...
        'MarkerEdgeColor', [0.25 0 0], ...
        'LineWidth', 0.6, ...
        'Clipping','off');

% Axes styling
xlim([0.5, N+0.5]); ylim([-0.7, 0.7]);
yticks([]); grid on; box off;
set(gca, 'Layer','top'); % nodes/axes on top
end