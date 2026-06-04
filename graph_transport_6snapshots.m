%% Graph transport on Athens 300-node graph (true connectivity, node densities)
% Requires: athens_300_graph.mat with variable Gs (MATLAB graph with Nodes.X, Nodes.Y)

clear; clc;

%% --- Load graph and extract numeric edges + coordinates ---
S = load('athens_300_graph.mat');
assert(isfield(S,'Gs'),'athens_300_graph.mat must contain variable Gs');
Gs = S.Gs;

% Numeric edge list (M×2)
[s,t] = findedge(Gs);           % numeric endpoints (1..N)
E_und = [s, t];
Mlinks = size(E_und,1);
N = numnodes(Gs);

% Coordinates (Nx2), robust to cell/string
Xraw = Gs.Nodes.X;
Yraw = Gs.Nodes.Y;
if iscell(Xraw),       X = str2double(Xraw);
elseif isstring(Xraw), X = str2double(Xraw);
else,                  X = Xraw;
end
if iscell(Yraw),       Y = str2double(Yraw);
elseif isstring(Yraw), Y = str2double(Yraw);
else,                  Y = Yraw;
end
XY = [X(:), Y(:)];

% Fallback if any NaNs slipped in: spectral layout
if any(isnan(XY),'all')
    warning('Non-numeric XY detected; using spectral embedding.');
    A = adjacency(Gs); A = (A + A') > 0;
    d = sum(A,2);
    L = spdiags(d,0,N,N) - A;
    [U,~] = eigs(L + 1e-8*speye(N), 3, 'smallestabs');
    XY = [U(:,2), U(:,3)];
end

%% --- Directed incidence (sparse) ---
tails   = [E_und(:,1); E_und(:,2)];
heads   = [E_und(:,2); E_und(:,1)];
m_edges = numel(tails);
D = sparse((1:m_edges)', tails, -1, m_edges, N) + ...
    sparse((1:m_edges)', heads,  1, m_edges, N);

ef = (1:Mlinks)';                  % forward rows
eb = (Mlinks+1:2*Mlinks)';         % backward rows

%% --- Time grid + FD parameters ---
k       = 5;        % 6 snapshots: t = 0, 0.2, ..., 1.0
v0      = .5;      % capacity scale
rho_hat = .5;      % jam density
eps_rho = 1e-4;     % positivity floor

%% --- Endpoints (top-right → bottom-middle by geometry) ---
Ns = min(20,N); Nt = min(20,N);
x = XY(:,1); y = XY(:,2);
x01 = (x - min(x)) / max(eps, (max(x)-min(x)));
y01 = (y - min(y)) / max(eps, (max(y)-min(y)));
[~,iS] = sort(0.5*(x01+y01), 'descend'); Sidx = iS(1:Ns);
[~,iT] = sort(-y01 - 0.7*abs(x01-0.5), 'descend'); Tidx = iT(1:Nt);

rho0 = zeros(N,1); rho0(Sidx) = 1/numel(Sidx);
rhoK = zeros(N,1); rhoK(Tidx) = 1/numel(Tidx);
rho0 = max(rho0,eps_rho); rho0 = rho0/sum(rho0);
rhoK = max(rhoK,eps_rho); rhoK = rhoK/sum(rhoK);

%% --- CVX midpoint OT (FD only on interior steps) ---
cvx_clear
cvx_begin
    try, cvx_solver mosek; catch, cvx_solver sdpt3; end
    cvx_precision best

    variables rho(N, k+1) m(m_edges, k)

    % Boundary & normalization
    rho(:,1)   == rho0;
    rho(:,end) == rhoK;
    sum(rho(:,1))   == 1;
    sum(rho(:,end)) == 1;

    % Interior positivity & normalization
    for i = 2:k
        rho(:,i) >= eps_rho;
        sum(rho(:,i)) == 1;
    end

    % Objective + constraints
    obj  = 0; tiny = 1e-10;
    for i = 1:k
        % Continuity
        D' * m(:,i) == rho(:,i+1) - rho(:,i);

        % Mid-edge densities
        rho_tail = rho(tails, i);
        rho_head = rho(heads, i+1);
        rho_bar  = 0.5 * (rho_tail + rho_head);

        % FD (Greenshields) on interior steps only
        m(:,i) >= 0;
        if i >= 2 && i <= k-1
            rho_bar >= 0; rho_bar <= rho_hat;
            m(:,i) <= v0 * rho_bar - (v0 / rho_hat) * square(rho_bar);
        end

        % Midpoint kinetic action
        e_term = 0;
        for e = 1:m_edges
            e_term = e_term + 0.5 * quad_over_lin(m(e,i), rho_tail(e)) ...
                             + 0.5 * quad_over_lin(m(e,i), rho_head(e));
        end
        obj = obj + e_term + tiny * sum_square(m(:,i));
    end

    minimize( obj )
cvx_end
fprintf('CVX status: %s | objective: %.3e\n', cvx_status, full(cvx_optval));
if ~(strcmpi(cvx_status,'Solved') || contains(cvx_status,'Inaccurate')), return; end

%% --- Centered-in-time momentum for symmetric plots ---
R = full(rho);
M = full(m);
Mdraw = zeros(size(M,1), k+1);
for t = 0:k
    iL = max(1, t);
    iR = min(k, t+1);
    Mdraw(:, t+1) = 0.5 * (M(:, iL) + M(:, iR));
end

% Global scales
minR = min(R(:));
maxR = max(R(:));
flow_tot = zeros(Mlinks, k+1);
for t = 0:k
    flow_tot(:, t+1) = Mdraw(ef, t+1) + Mdraw(eb, t+1);
end
maxFlow = max(flow_tot(:) + eps);

%% --- Plot 6 snapshots (3×2) ---
tlabels = linspace(0,1,k+1);
figure('Color','w','Name','Athens 300-node transport (true connectivity)');
nrows = 2; ncols = 3;
for t = 0:k
    subplot(nrows, ncols, t+1);
    draw_snapshot_xy(XY, E_und, R(:, t+1), Mdraw(:, t+1), ef, eb, minR, maxR, maxFlow);
    title(sprintf('$t=%.1f$', tlabels(t+1)), 'Interpreter','latex');  % fractional time in math style
    axis equal off
end
sgtitle('Nodes: blue→red by global density; Edges: 50% blue, width ∝ total flow','Interpreter','tex');

%% ===== helper: plot one snapshot =====
function draw_snapshot_xy(XY, E, rho_t, m_draw, ef, eb, minR, maxR, maxFlow)
hold on
tot = m_draw(ef) + m_draw(eb);              % per-undirected-link total
w0 = 0.12; wscale = 1.6;                    % slim, proportional
w  = w0 + wscale * (tot / maxFlow);
alpha = 0.5;

% Edges
for j = 1:size(E,1)
    p = E(j,1); q = E(j,2);
    plot([XY(p,1), XY(q,1)], [XY(p,2), XY(q,2)], '-', ...
         'Color', [0 0 1 alpha], 'LineWidth', w(j));
end

% Nodes: blue→red by global density
den   = max(maxR - minR, eps);
gamma = 0.6;                                % <1 makes peaks redder
a     = max(min((rho_t(:) - minR) / den, 1), 0) .^ gamma;
C     = [a, zeros(size(XY,1),1), 1 - a];
scatter(XY(:,1), XY(:,2), 36, C, 'filled', ...
        'MarkerEdgeColor', [0.25 0 0], 'LineWidth', 0.6);
end