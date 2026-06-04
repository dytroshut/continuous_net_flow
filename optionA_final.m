%% Two-row comparison in ORIGINAL UNITS: FD (top, blue) vs unconstrained (bottom, gray)
% Option A: bars plotted in real momentum units (no [0,1] scaling).
% Bottom row keeps downward bars; tick positions increase, labels are flipped to show 0 (top) → max (bottom).
% Solver and problem remain unchanged.

clear; clc; clf;

%% ---------- Problem size / discretization ----------
N       = 30;
k       = 7;                                    % 8 snapshots: t = 0/7..7/7
eps_rho = 1e-5;
tlabels = arrayfun(@(j) sprintf('$t=%d/7$', j), 0:k, 'UniformOutput', false);

%% ---------- Directed line graph ----------
tails = []; heads = [];
for i = 1:N-1
    tails(end+1,1) = i;   heads(end+1,1) = i+1; % forward
    tails(end+1,1) = i+1; heads(end+1,1) = i;   % backward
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
rho_hat_cur = 0.25;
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

%% ---------- OPTION A snapshot momenta (use constrained steps; endpoints zero) ----------
[Mdraw_fd,   steps_used_fd] = snapshots_from_constrained_steps(M_fd,   k); %#ok<ASGLU>
[Mdraw_free, steps_used_fr] = snapshots_from_constrained_steps(M_free, k); %#ok<ASGLU>

%% ---------- Global scales (REAL units) ----------
% Densities (for node colormap)
minR = min([R_fd(:); R_free(:)]);
maxR = max([R_fd(:); R_free(:)]);

% Momentum per undirected link (sum of forward+backward) IN REAL UNITS
flow_fd   = zeros(N-1, k+1);
flow_free = zeros(N-1, k+1);
for j = 0:k
    flow_fd(:,j+1)   = Mdraw_fd(ef,  j+1) + Mdraw_fd(eb,  j+1);   % real values
    flow_free(:,j+1) = Mdraw_free(ef,j+1) + Mdraw_free(eb,j+1);   % real values
end
YMAX = max([flow_fd(:); flow_free(:)]);     % global max (real units)
YMAX = max(YMAX, eps);                      % guard

% Choose nice ticks for real-units axis
NT = 5;
ticks_top   = linspace(0,      YMAX, NT);
labels_top  = arrayfun(@(v) nice_num(v), ticks_top, 'UniformOutput', false);
ticks_bot   = linspace(-YMAX,  0, NT);           % must increase
labels_bot  = arrayfun(@(v) nice_num(abs(v)), linspace(0,YMAX,NT), 'UniformOutput', false);
labels_bot  = fliplr(labels_bot);                % 0 (top) → max (bottom)

%% ---------- Plot layout ----------
figure('Name','FD constrained vs unconstrained (REAL units)','Color','w');
set(gcf,'Units','normalized','Position',[0.02 0.12 0.96 0.70]);
tiledlayout(2,8,'Padding','compact','TileSpacing','compact');

gamma = 0.6;
nodeColor = @(rho_t) [ ...
    max(min((rho_t(:)-minR)/max(maxR-minR,eps),1),0).^gamma, ...
    zeros(numel(rho_t),1), ...
    1 - max(min((rho_t(:)-minR)/max(maxR-minR,eps),1),0).^gamma ];

%% ---------- TOP ROW: FD constrained (upright blue bars, real units) ----------
for j = 0:k
    ax = nexttile(j+1); hold(ax,'on');
    h_real = max(flow_fd(:,j+1), 0);          % nonnegative, real units
    draw_upright_bars(ax, h_real, [0 0 1], 0.5);

    % nodes (colored by density)
    C = nodeColor(R_fd(:,j+1));
    scatter(ax, 1:N, zeros(N,1), 110, C, 'filled', ...
        'MarkerEdgeColor',[0.25 0 0],'LineWidth',0.6,'Clipping','off');

    title(ax, tlabels{j+1}, 'Interpreter','latex', 'FontSize', 18);
    xlim(ax,[0.5, N+0.5]); ylim(ax,[0, YMAX]);
    yticks(ax, ticks_top); yticklabels(ax, labels_top);
    grid(ax,'on'); ax.GridAlpha = 0.15; ax.FontSize = 14; box(ax,'off');

    if j==0, ylabel(ax,'FD constrained'); end
end

%% ---------- BOTTOM ROW: unconstrained (downward gray bars, real units) ----------
for j = 0:k
    ax2 = nexttile(8 + (j+1)); hold(ax2,'on');
    h_real = max(flow_free(:,j+1), 0);        % nonnegative, real units
    draw_downward_bars(ax2, h_real, [0.25 0.25 0.25], 0.5);

    % nodes
    C2 = nodeColor(R_free(:,j+1));
    scatter(ax2, 1:N, zeros(N,1), 110, C2, 'filled', ...
        'MarkerEdgeColor',[0.25 0 0],'LineWidth',0.6,'Clipping','off');

    title(ax2, tlabels{j+1}, 'Interpreter','latex', 'FontSize', 18);
    xlim(ax2,[0.5, N+0.5]); ylim(ax2,[-YMAX, 0]);

    % ticks must increase; labels flipped to read 0 at top → max at bottom (real units)
    yticks(ax2, ticks_bot); yticklabels(ax2, labels_bot);

    grid(ax2,'on'); ax2.GridAlpha = 0.15; ax2.FontSize = 14; box(ax2,'off');
    if j==0, ylabel(ax2,'Unconstrained'); end
end


%% =================== helpers ===================

function s = nice_num(v)
% compact numeric label, keeping significant digits sensible for plots
    if v==0, s = '0'; return; end
    if v>=1000 || v<1e-3
        s = sprintf('%.2e', v);
    elseif v>=100
        s = sprintf('%.0f', v);
    elseif v>=10
        s = sprintf('%.1f', v);
    elseif v>=1
        s = sprintf('%.2f', v);
    else
        s = sprintf('%.3f', v);
    end
end

function [Mdraw, steps_used] = snapshots_from_constrained_steps(M, k)
% Build k+1 snapshot momenta from step momenta M (2E x k),
% using ONLY steps 2..k-1 for interior frames; endpoints zero.
    [E2, ~] = size(M);
    Mdraw = zeros(E2, k+1);
    steps_used = zeros(1, k+1);
    Mdraw(:,1)   = 0; steps_used(1)   = 0;   % t=0
    Mdraw(:,k+1) = 0; steps_used(k+1) = 0;   % t=1
    for frame = 2:k
        s = min(max(frame, 2), k-1);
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

            % nonnegativity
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
% Draw upright rectangles for each undirected link (real units).
    E = numel(h);
    for j = 1:E
        xx = [j, j+1, j+1, j];
        yy = [0, 0, h(j), h(j)];
        patch(ax, xx, yy, colorRGB, 'FaceAlpha', faceAlpha, ...
              'EdgeColor','none','Clipping','off');
    end
end

function draw_downward_bars(ax,h,colorRGB,faceAlpha)
% Draw downward rectangles for each undirected link (real units).
    E = numel(h);
    for j = 1:E
        xx = [j, j+1, j+1, j];
        yy = [0, 0, -h(j), -h(j)];
        patch(ax, xx, yy, colorRGB, 'FaceAlpha', faceAlpha, ...
              'EdgeColor','none','Clipping','off');
    end
end







% %% Two-row comparison: constrained (FD) on top, unconstrained (gray) on bottom.
% % Fix: bottom yticks use increasing numeric vector.
% % Option 2: snapshots use constrained time-steps only (avoid mixing step 1 or k).
% % 8 snapshots (t = 0/7..7/7). CVX midpoint solver unchanged.
% 
% clear; clc;
% 
% %% ---------- Problem size / discretization ----------
% N       = 30;
% k       = 7;
% eps_rho = 1e-5;
% tlabels = arrayfun(@(j) sprintf('$t=%d/7$', j), 0:k, 'UniformOutput', false);
% 
% %% ---------- Directed line graph ----------
% tails = []; heads = [];
% for i = 1:N-1
%     tails(end+1,1) = i;   heads(end+1,1) = i+1;
%     tails(end+1,1) = i+1; heads(end+1,1) = i;
% end
% m_edges = numel(tails);
% D = sparse(1:m_edges, tails, -1, m_edges, N) + ...
%     sparse(1:m_edges, heads,  1, m_edges, N);
% 
% ef = 2*(1:N-1) - 1;
% eb = 2*(1:N-1);
% 
% %% ---------- Endpoints (two bumps) ----------
% x   = (1:N)'; g = @(c,s) exp(-0.5*((x-c)./s).^2);
% rho0 = g(4, 1.5);    rho0 = max(rho0/sum(rho0), eps_rho); rho0 = rho0/sum(rho0);
% rhoK = g(N-3, 1.5);  rhoK = max(rhoK/sum(rhoK), eps_rho); rhoK = rhoK/sum(rhoK);
% 
% %% ---------- Solve #1: constrained FD ----------
% v0_cur      = 3.0;
% rho_hat_cur = 0.15;
% [R_fd, M_fd, status_fd, obj_fd] = solve_cvx_midpoint( ...
%     N, k, D, tails, heads, ef, eb, rho0, rhoK, eps_rho, ...
%     true, v0_cur, rho_hat_cur);
% 
% %% ---------- Solve #2: unconstrained ----------
% v0_big      = 100.0;
% rho_hat_big = 100.0;
% [R_free, M_free, status_free, obj_free] = solve_cvx_midpoint( ...
%     N, k, D, tails, heads, ef, eb, rho0, rhoK, eps_rho, ...
%     false, v0_big, rho_hat_big);
% 
% fprintf('CVX (FD):   %s | obj=%.6e\n', status_fd,   obj_fd);
% fprintf('CVX (free): %s | obj=%.6e\n', status_free, obj_free);
% 
% %% ---------- Option 2: snapshots from constrained steps only ----------
% % Endpoints: zero momentum. Interior frames 2..k map to steps s = clamp(frame, 2..k-1)
% % so we never use step 1 or step k in the bars.
% [Mdraw_fd, steps_used_fd]   = snapshots_from_constrained_steps(M_fd, k);
% [Mdraw_free, steps_used_fr] = snapshots_from_constrained_steps(M_free, k); %#ok<NASGU>
% 
% %% ---------- Global scales ----------
% minR = min([R_fd(:); R_free(:)]);
% maxR = max([R_fd(:); R_free(:)]);
% flow_fd   = zeros(N-1, k+1);
% flow_free = zeros(N-1, k+1);
% for j = 0:k
%     flow_fd(:,j+1)   = Mdraw_fd(ef,  j+1) + Mdraw_fd(eb,  j+1);
%     flow_free(:,j+1) = Mdraw_free(ef,j+1) + Mdraw_free(eb,j+1);
% end
% maxFlow = max([flow_fd(:); flow_free(:)]) + eps;
% 
% %% ---------- Plot layout (with increasing tick vectors) ----------
% AX_YMAX = 1.0;
% ABS_TICKS      = 0:0.25:1;
% ABS_TICKLABELS = arrayfun(@num2str, ABS_TICKS, 'UniformOutput', false);
% 
% figure('Name','FD constrained vs unconstrained (downward gray bars)','Color','w');
% set(gcf,'Units','normalized','Position',[0.02 0.12 0.96 0.70]);
% tl = tiledlayout(2,8,'Padding','compact','TileSpacing','compact'); %#ok<NASGU>
% 
% gamma = 0.6;
% nodeColor = @(rho_t) [ ...
%     max(min((rho_t(:)-minR)/max(maxR-minR,eps),1),0).^gamma, ...
%     zeros(numel(rho_t),1), ...
%     1 - max(min((rho_t(:)-minR)/max(maxR-minR,eps),1),0).^gamma ];
% 
% %% ---------- TOP ROW: FD constrained ----------
% for j = 0:k
%     ax = nexttile(j+1); hold(ax,'on');
%     tot = flow_fd(:,j+1);
%     h   = AX_YMAX * max(tot,0) / maxFlow;
%     draw_upright_bars(ax, h, [0 0 1], 0.5);
% 
%     % nodes
%     C = nodeColor(R_fd(:,j+1));
%     scatter(ax, 1:N, zeros(N,1), 110, C, 'filled', ...
%         'MarkerEdgeColor',[0.25 0 0],'LineWidth',0.6,'Clipping','off');
% 
%     title(ax, tlabels{j+1}, 'Interpreter','latex', 'FontSize', 20);
%     xlim(ax,[0.5, N+0.5]);
%     ylim(ax,[0, AX_YMAX]);
%     yticks(ax, ABS_TICKS);
%     yticklabels(ax, ABS_TICKLABELS);
%     grid(ax,'on'); ax.GridAlpha = 0.15; ax.FontSize = 16; box(ax,'off');
% 
%     if j==0, ylabel(ax,'FD constrained'); end
% end
% 
% %% ---------- BOTTOM ROW: unconstrained (downward bars, labels flipped) ----------
% for j = 0:k
%     ax2 = nexttile(8 + (j+1)); hold(ax2,'on');
%     tot = flow_free(:,j+1);
%     h   = AX_YMAX * max(tot,0) / maxFlow;
%     draw_downward_bars(ax2, h, [0.25 0.25 0.25], 0.5);
% 
%     % nodes
%     C2 = nodeColor(R_free(:,j+1));
%     scatter(ax2, 1:N, zeros(N,1), 110, C2, 'filled', ...
%         'MarkerEdgeColor',[0.25 0 0],'LineWidth',0.6,'Clipping','off');
% 
%     title(ax2, tlabels{j+1}, 'Interpreter','latex', 'FontSize', 20);
%     xlim(ax2,[0.5, N+0.5]);
%     ylim(ax2,[-AX_YMAX, 0]);
% 
%     % INCREASING ticks on [-1,0] then flip labels so 1 is bottom, 0 is top
%     yt_inc = linspace(-AX_YMAX, 0, numel(ABS_TICKS));   % [-1 -0.75 ... 0]
%     yticks(ax2, yt_inc);
%     yticklabels(ax2, fliplr(ABS_TICKLABELS));          % show 1 at bottom, 0 at top
% 
%     grid(ax2,'on'); ax2.GridAlpha = 0.15; ax2.FontSize = 16; box(ax2,'off');
% 
%     if j==0, ylabel(ax2,'Unconstrained'); end
% end
% 
% %% ---------- Helpers ----------
% function [Mdraw, steps_used] = snapshots_from_constrained_steps(M, k)
% % Build k+1 snapshot momenta from step momenta M (2E x k),
% % using ONLY steps 2..k-1 for interior frames (avoid steps 1 and k).
%     [E2, ~] = size(M);
%     Mdraw = zeros(E2, k+1);
%     steps_used = zeros(1, k+1);         % for debugging/inspection
%     Mdraw(:,1)   = 0; steps_used(1)   = 0;   % t=0
%     Mdraw(:,k+1) = 0; steps_used(k+1) = 0;   % t=1
%     for frame = 2:k                        % frames 2..k
%         s = min(max(frame, 2), k-1);       % clamp to constrained steps
%         Mdraw(:,frame) = M(:,s);
%         steps_used(frame) = s;
%     end
% end
% 
% function [R, M, cvx_status_out, obj_out] = solve_cvx_midpoint( ...
%     N, k, D, tails, heads, ef, eb, rho0, rhoK, eps_rho, enforceFD, v0, rho_hat)
%     m_edges = numel(tails);
%     cvx_clear
%     cvx_begin
%         try, cvx_solver mosek; catch, cvx_solver sdpt3; end
%         cvx_precision best
%         variables rho(N,k+1) m(m_edges,k)
%         rho(:,1)==rho0; rho(:,end)==rhoK;
%         sum(rho(:,1))==1; sum(rho(:,end))==1;
%         for ii=2:k
%             rho(:,ii)>=eps_rho;
%             sum(rho(:,ii))==1;
%         end
%         obj=0; tiny=1e-10;
%         for i=1:k
%             D'*m(:,i)==rho(:,i+1)-rho(:,i);
%             rho_tail=rho(tails,i); rho_head=rho(heads,i+1);
%             rho_bar=0.5*(rho_tail+rho_head);
%             m(:,i)>=0;
%             if enforceFD && i>=2 && i<=k-1
%                 rho_bar>=0; rho_bar<=rho_hat;
%                 m(:,i)<=v0*rho_bar-(v0/rho_hat)*square(rho_bar);
%             end
%             e_term=0;
%             for e=1:m_edges
%                 e_term=e_term+0.5*quad_over_lin(m(e,i),rho_tail(e))+ ...
%                                0.5*quad_over_lin(m(e,i),rho_head(e));
%             end
%             obj=obj+e_term+tiny*sum_square(m(:,i));
%         end
%         minimize(obj)
%     cvx_end
%     R=full(rho); M=full(m);
%     cvx_status_out=cvx_status; obj_out=full(cvx_optval);
% end
% 
% function draw_upright_bars(ax,h,colorRGB,faceAlpha)
%     E=numel(h);
%     for j=1:E
%         xx=[j,j+1,j+1,j];
%         yy=[0,0,h(j),h(j)];
%         patch(ax,xx,yy,colorRGB,'FaceAlpha',faceAlpha,'EdgeColor','none','Clipping','off');
%     end
% end
% 
% function draw_downward_bars(ax,h,colorRGB,faceAlpha)
%     E=numel(h);
%     for j=1:E
%         xx=[j,j+1,j+1,j];
%         yy=[0,0,-h(j),-h(j)];
%         patch(ax,xx,yy,colorRGB,'FaceAlpha',faceAlpha,'EdgeColor','none','Clipping','off');
%     end
% end