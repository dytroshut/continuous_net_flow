clear; clc;

%% Problem size / scaling
N       = 50;          % nodes
k       = 10;          % time steps: t = 0..k   (k snapshots after t=0)
% v0      = 0.5;         % free-flow speed (capacity scale)
% rho_hat = 0.2;         % jam density (densities are probabilities)
v0      = 10;         % free-flow speed (capacity scale)
rho_hat = 10;         % jam density (densities are probabilities)

eps_rho = 1e-9;        % positivity floor (quad_over_lin domain)

%% Directed line graph (two directed edges per link)
tails = []; heads = [];
for i = 1:N-1
    tails(end+1,1) = i;   heads(end+1,1) = i+1; % forward
    tails(end+1,1) = i+1; heads(end+1,1) = i;   % backward
end
m_edges = numel(tails);
D = sparse(1:m_edges, tails, -1, m_edges, N) + ...
    sparse(1:m_edges, heads,  1, m_edges, N);

%% Initial and target densities (clip to eps and renormalize)
x   = (1:N)'; g = @(c,s) exp(-0.5*((x-c)./s).^2);
rho0 = g(3, 1.0);     rho0 = rho0 / sum(rho0);
rhoK = g(N-2, 1.0);   rhoK = rhoK / sum(rhoK);
rho0 = max(rho0, eps_rho); rho0 = rho0/sum(rho0);
rhoK = max(rhoK, eps_rho); rhoK = rhoK/sum(rhoK);

%% Show endpoints BEFORE solve
figure('Name','Initial & Target (before solve)','Color','w');
subplot(1,2,1); plot_red_bar(rho0); title('t=0 (initial)'); xlabel('node'); ylabel('\rho');
subplot(1,2,2); plot_red_bar(rhoK); title(sprintf('t=%d (target)',k)); xlabel('node');

%% CVX model: midpoint discretization
cvx_clear
cvx_begin
    cvx_precision best

    variables rho(N, k+1) m(m_edges, k)

    % Boundary & normalization
    rho(:,1)   == rho0;
    rho(:,end) == rhoK;
    sum(rho(:,1))   == 1;
    sum(rho(:,end)) == 1;

    % Positivity & normalization on interior snapshots
    for i = 2:k
        rho(:,i) >= eps_rho;
        sum(rho(:,i)) == 1;
    end

    obj = 0; 
    tiny = 1e-9;   % tiny stabilizer on m
    for i = 1:k
        % Continuity: D' m_i = rho_{i} - rho_{i-1}
        D' * m(:,i) == rho(:,i+1) - rho(:,i);

        % Edge midpoint densities for step i
        rho_tail = rho(tails, i);
        rho_head = rho(heads, i+1);
        rho_bar  = 0.5*(rho_tail + rho_head);

        % FD only on interior steps (i = 2..k-1). No FD on i=1 or i=k.

        m(:,i) >= 0;
        if i >= 2 && i <= k-1
            rho_bar >= 0; rho_bar <= rho_hat;
            % Exact Greenshields hypograph (concave, DCP-valid):
            %   m <= v0*rho_bar - (v0/rho_hat)*rho_bar.^2
            m(:,i) <= v0 * rho_bar - (v0 / rho_hat) * square(rho_bar);
        end

        % Midpoint kinetic action: sum_e 0.5*m^2/rho_tail + 0.5*m^2/rho_head
        e_term = 0;
        for e = 1:m_edges
            e_term = e_term + 0.5*quad_over_lin(m(e,i), rho_tail(e)) ...
                             + 0.5*quad_over_lin(m(e,i), rho_head(e));
        end
        obj = obj + e_term + tiny*sum_square(m(:,i));
    end
    minimize( obj )
cvx_end

fprintf('CVX status: %s | objective: %.6e\n', cvx_status, full(cvx_optval));

%% Plot all snapshots t=0..k AFTER solve (red intensity)
if strcmpi(cvx_status,'Solved') || contains(cvx_status,'Inaccurate')
    R = full(rho);  % N x (k+1)
    ncols = min(k+1, 6);
    nrows = ceil((k+1)/ncols);
    figure('Name','Snapshots after solve','Color','w');
    for t = 0:k
        subplot(nrows, ncols, t+1);
        plot_red_bar(R(:,t+1));
        title(sprintf('t=%d', t));
        if t == 0, ylabel('\rho'); end
        if t >= (nrows-1)*ncols, xlabel('node'); end
    end
    sgtitle('Density snapshots (darker red = higher \rho)');

    % Optional continuity residuals
    max_res = 0;
    for i = 1:k
        res = norm(full(D')*full(m(:,i)) - (full(rho(:,i+1)) - full(rho(:,i))), 1);
        max_res = max(max_res, res);
    end
    fprintf('Max continuity residual (L1): %.3e\n', max_res);
else
    warning('Solve did not succeed; status = %s', cvx_status);
end


% ---- helper: red-intensity bar plot (darker = higher density) ----
function plot_red_bar(rho)
    rho = rho(:);
    b = bar(rho, 1.0, 'EdgeColor', 'none'); hold on;
    % higher density -> darker red (reduce red channel toward 0)
    r = 1 - min(rho / max(rho + eps), 1);
    C = [r, zeros(numel(r),1), zeros(numel(r),1)];
    if verLessThan('matlab','9.6')
        set(b,'FaceColor',[1 0 0]);
    else
        b.FaceColor = 'flat';
        b.CData = C;
    end
    ylim([0, max(1e-3, 1.1*max(rho))]);
    grid on; box off;
end