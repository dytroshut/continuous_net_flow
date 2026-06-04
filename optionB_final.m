%% Two-row comparison: constrained (FD) on top, unconstrained (gray) on bottom.
% OPTION B (exact units): snapshot momentum bars use actual totals (no normalization).
% Endpoints t=0 and t=1 show zero momentum. Interior frames come from constrained steps only.
% Bottom-row ticks are increasing (negative to zero), labels flipped to show Max at bottom → 0 at top.

clear; clc; clf;

%% ---------- Problem size / discretization ----------
N       = 30;
k       = 7;                         % 8 snapshots: 0/7..7/7
eps_rho = 1e-5;
tlabels = arrayfun(@(j) sprintf('$t=%d/7$', j), 0:k, 'UniformOutput', false);

%% ---------- Directed line graph ----------
tails = []; heads = [];
for i = 1:N-1
    tails(end+1,1) = i;   heads(end+1,1) = i+1;   % forward
    tails(end+1,1) = i+1; heads(end+1,1) = i;     % backward
end
m_edges = numel(tails);
D = sparse(1:m_edges, tails, -1, m_edges, N) + ...
    sparse(1:m_edges, heads,  1, m_edges, N);

ef = 2*(1:N-1) - 1;     % forward rows (j -> j+1)
eb = 2*(1:N-1);         % backward rows

%% ---------- Endpoints (two bumps) ----------
x   = (1:N)'; g = @(c,s) exp(-0.5*((x-c)./s).^2);
rho0 = g(4, 1.5);    rho0 = max(rho0/sum(rho0), eps_rho); rho0 = rho0/sum(rho0);
rhoK = g(N-3, 1.5);  rhoK = max(rhoK/sum(rhoK), eps_rho); rhoK = rhoK/sum(rhoK);

%% ---------- Solve #1: constrained FD on interior steps ----------
v0_cur      = 2.5;
rho_hat_cur = 0.2;
[R_fd, M_fd, status_fd, obj_fd] = solve_cvx_midpoint( ...
    N, k, D, tails, heads, ef, eb, rho0, rhoK, eps_rho, ...
    true, v0_cur, rho_hat_cur);

%% ---------- Solve #2: unconstrained baseline ----------
v0_big      = 100.0;
rho_hat_big = 100.0;
[R_free, M_free, status_free, obj_free] = solve_cvx_midpoint( ...
    N, k, D, tails, heads, ef, eb, rho0, rhoK, eps_rho, ...
    false, v0_big, rho_hat_big);

fprintf('CVX (FD):   %s | obj=%.6e\n', status_fd,   obj_fd);
fprintf('CVX (free): %s | obj=%.6e\n', status_free, obj_free);

%% ---------- OPTION B: snapshots from constrained steps only ----------
% Endpoints: zero momentum. Interior frames map to steps in {2,..,k-1}.
[Mdraw_fd,   steps_used_fd] = snapshots_from_constrained_steps(M_fd,   k); %#ok<ASGLU>
[Mdraw_free, steps_used_fr] = snapshots_from_constrained_steps(M_free, k); %#ok<ASGLU>

%% ---------- Global scales (exact units) ----------
minR = min([R_fd(:); R_free(:)]);
maxR = max([R_fd(:); R_free(:)]);

% Total momentum per undirected link for each snapshot (NO normalization)
flow_fd   = zeros(N-1, k+1);
flow_free = zeros(N-1, k+1);
for j = 0:k
    flow_fd(:,j+1)   = Mdraw_fd(ef,  j+1) + Mdraw_fd(eb,  j+1);
    flow_free(:,j+1) = Mdraw_free(ef,j+1) + Mdraw_free(eb,j+1);
end

% Common y-extent = max exact momentum seen across both cases and all frames
YMAX = max( [flow_fd(:); flow_free(:); 0] );
if YMAX == 0, YMAX = 1; end   % avoid degenerate axis if everything is zero

% Build "nice" ticks in exact units
nt = 5;                                % 5 ticks: 0 .. YMAX
yt_top    = linspace(0, YMAX, nt);     % for top row
yt_bot    = linspace(-YMAX, 0, nt);    % increasing for bottom row
ytlabelsT = arrayfun(@(v) num2str(v, '%.3g'), yt_top, 'UniformOutput', false);
ytlabelsB = fliplr(ytlabelsT);         % show largest at bottom, 0 at top

%% ---------- Plot layout ----------
figure('Name','FD constrained vs unconstrained (Exact-units Option B)','Color','w');
set(gcf,'Units','normalized','Position',[0.02 0.12 0.96 0.70]);
tiledlayout(2,8,'Padding','compact','TileSpacing','compact');

gamma = 0.6;
nodeColor = @(rho_t) [ ...
    max(min((rho_t(:)-minR)/max(maxR-minR,eps),1),0).^gamma, ...
    zeros(numel(rho_t),1), ...
    1 - max(min((rho_t(:)-minR)/max(maxR-minR,eps),1),0).^gamma ];

%% ---------- TOP ROW: FD constrained (upright blue bars, exact units) ----------
for j = 0:k
    ax = nexttile(j+1); hold(ax,'on');

    % exact bar heights
    h = max(flow_fd(:,j+1), 0);

    draw_upright_bars(ax, h, [0 0 1], 0.5);

    % nodes
    C = nodeColor(R_fd(:,j+1));
    scatter(ax, 1:N, zeros(N,1), 110, C, 'filled', ...
        'MarkerEdgeColor',[0.25 0 0],'LineWidth',0.6,'Clipping','off');

    title(ax, tlabels{j+1}, 'Interpreter','latex', 'FontSize', 18);
    xlim(ax,[0.5, N+0.5]);
    ylim(ax,[0, YMAX]);
    yticks(ax, yt_top);
    yticklabels(ax, ytlabelsT);
    grid(ax,'on'); ax.GridAlpha = 0.15; ax.FontSize = 14; box(ax,'off');

    if j==0, ylabel(ax,'FD constrained'); end
end

%% ---------- BOTTOM ROW: unconstrained (downward dark-gray bars, exact units, flipped labels) ----------
for j = 0:k
    ax2 = nexttile(8 + (j+1)); hold(ax2,'on');

    % exact bar depths (draw downward)
    h = max(flow_free(:,j+1), 0);

    draw_downward_bars(ax2, h, [0.25 0.25 0.25], 0.5);

    % nodes
    C2 = nodeColor(R_free(:,j+1));
    scatter(ax2, 1:N, zeros(N,1), 110, C2, 'filled', ...
        'MarkerEdgeColor',[0.25 0 0],'LineWidth',0.6,'Clipping','off');

    title(ax2, tlabels{j+1}, 'Interpreter','latex', 'FontSize', 18);
    xlim(ax2,[0.5, N+0.5]);
    ylim(ax2,[-YMAX, 0]);
    yticks(ax2, yt_bot);                 % increasing numeric vector
    yticklabels(ax2, ytlabelsB);         % largest at bottom, 0 at top
    grid(ax2,'on'); ax2.GridAlpha = 0.15; ax2.FontSize = 14; box(ax2,'off');

    if j==0, ylabel(ax2,'Unconstrained'); end
end

%% =================== helpers ===================

function [Mdraw, steps_used] = snapshots_from_constrained_steps(M, k)
% Build k+1 snapshot momenta from step momenta M (2E x k),
% using ONLY steps 2..k-1 for interior frames (avoid steps 1 and k).
    [E2, ~] = size(M);
    Mdraw = zeros(E2, k+1);
    steps_used = zeros(1, k+1);         % for inspection/debug
    Mdraw(:,1)   = 0; steps_used(1)   = 0;   % t=0
    Mdraw(:,k+1) = 0; steps_used(k+1) = 0;   % t=1
    for frame = 2:k                        % frames 2..k
        s = min(max(frame, 2), k-1);       % clamp to constrained steps
        Mdraw(:,frame) = M(:,s);
        steps_used(frame) = s;
    end
end

function [R, M, cvx_status_out, obj_out] = solve_cvx_midpoint( ...
    N, k, D, tails, heads, ef, eb, rho0, rhoK, eps_rho, ...
    enforceFD, v0, rho_hat)

    m_edges = numel(tails);
    cvx_clear
    cvx_begin
        try, cvx_solver mosek; catch, cvx_solver sdpt3; end
        cvx_precision best

        variables rho(N, k+1) m(m_edges, k)

        % boundary + normalization
        rho(:,1)   == rho0;
        rho(:,end) == rhoK;
        sum(rho(:,1))   == 1;
        sum(rho(:,end)) == 1;

        % interior positivity + normalization
        for ii = 2:k
            rho(:,ii) >= eps_rho;
            sum(rho(:,ii)) == 1;
        end

        obj = 0; tiny = 1e-10;
        for i = 1:k
            % continuity
            D' * m(:,i) == rho(:,i+1) - rho(:,i);

            % midpoint densities
            rho_tail = rho(tails, i);
            rho_head = rho(heads, i+1);
            rho_bar  = 0.5*(rho_tail + rho_head);

            % nonnegativity (as in your scripts)
            m(:,i) >= 0;

            % FD only on interior steps, if requested
            if enforceFD && i>=2 && i<=k-1
                rho_bar >= 0; rho_bar <= rho_hat;
                m(:,i) <= v0 * rho_bar - (v0 / rho_hat) * square(rho_bar);
            end

            % midpoint kinetic action
            e_term = 0;
            for e = 1:m_edges
                e_term = e_term + 0.5*quad_over_lin(m(e,i), rho_tail(e)) ...
                                 + 0.5*quad_over_lin(m(e,i), rho_head(e));
            end
            obj = obj + e_term + tiny*sum_square(m(:,i));
        end
        minimize(obj)
    cvx_end

    R = full(rho);
    M = full(m);
    cvx_status_out = cvx_status;
    obj_out        = full(cvx_optval);
end

function draw_upright_bars(ax,h,colorRGB,faceAlpha)
    E=numel(h);
    for j=1:E
        xx=[j,j+1,j+1,j];
        yy=[0,0,h(j),h(j)];
        patch(ax,xx,yy,colorRGB,'FaceAlpha',faceAlpha,'EdgeColor','none','Clipping','off');
    end
end

function draw_downward_bars(ax,h,colorRGB,faceAlpha)
    E=numel(h);
    for j=1:E
        xx=[j,j+1,j+1,j];
        yy=[0,0,-h(j),-h(j)];
        patch(ax,xx,yy,colorRGB,'FaceAlpha',faceAlpha,'EdgeColor','none','Clipping','off');
    end
end