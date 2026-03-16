% =========================================================================
%% 子函数1：平板-平板 Lifshitz 自由能密度
% =========================================================================
function G = casimir_lifshitz_G(r, T, eps1, eps2, N_mat, err, k_rtol, c, hb, kb)
% CASIMIR_LIFSHITZ_G  平板-平板单位面积 Casimir 自由能（Lifshitz 公式）
%
% 输入：
%   r      - 板间距 [m]
%   T      - 温度 [K]
%   eps1   - 材料1介电函数句柄 @(xi_array) -> eps_array
%   eps2   - 材料2介电函数句柄 @(xi_array) -> eps_array
%   N_mat  - 松原频率截断数
%   err    - 松原求和收敛判据
%   k_rtol - k 积分相对误差
%   c,hb,kb - 物理常数
%
% 输出：
%   G - 单位面积 Casimir 自由能 [J/m^2]（负值为引力）
%
% 公式（虚频 Matsubara 求和）：
%   G = (kT/2pi) * sum'_n int_0^inf dk k *
%       [ln(1-r1TM*r2TM*e^{-2rq}) + ln(1-r1TE*r2TE*e^{-2rq})]
%   sum' 表示 n=0 项权重 1/2（梯形法则）
%   q  = sqrt(k^2 + xi_n^2/c^2)       （真空法向波矢）
%   q1 = sqrt(k^2 + eps1*xi_n^2/c^2)  （介质1法向波矢）
%   Fresnel TM: r_j = (eps_j*q - q_j)/(eps_j*q + q_j)
%   Fresnel TE: r_j = (q - q_j)/(q + q_j)
%
% 数值技巧：
%   k 积分 Waypoints = [xi/c, 1/r, 5/r]，覆盖色散截断和指数截断

    n    = 0 : N_mat;
    xi_n = 2*pi * kb*T .* n ./ hb;   % 松原频率 [rad/s]
    ep1  = eps1(xi_n);
    ep2  = eps2(xi_n);

    y    = zeros(1, N_mat+1);
    prev = 0;

    for i = 1 : N_mat+1
        xi = xi_n(i);
        e1 = ep1(i);
        e2 = ep2(i);

        % 法向波矢
        q0 = @(k) sqrt(k.^2 + xi^2/c^2);
        q1 = @(k) sqrt(k.^2 + e1*xi^2/c^2);
        q2 = @(k) sqrt(k.^2 + e2*xi^2/c^2);

        % Fresnel 系数（真空|材料j 界面）
        r1TM = @(k) (e1.*q0(k) - q1(k)) ./ (e1.*q0(k) + q1(k));
        r1TE = @(k) (q0(k)     - q1(k)) ./ (q0(k)     + q1(k));
        r2TM = @(k) (e2.*q0(k) - q2(k)) ./ (e2.*q0(k) + q2(k));
        r2TE = @(k) (q0(k)     - q2(k)) ./ (q0(k)     + q2(k));

        ex = @(k) exp(-2.*r.*q0(k));

        integrand = @(k) k .* ( ...
            log(1 - r1TM(k).*r2TM(k).*ex(k)) + ...
            log(1 - r1TE(k).*r2TE(k).*ex(k)) );

        % Waypoints：色散截断 xi/c + 指数截断 1/r, 5/r
        if xi > 0
            wp = sort([xi/c, 1/r, 5/r]);
        else
            wp = [1/r, 5/r];
        end

        y(i) = integral(integrand, 0, Inf, ...
                        'RelTol', k_rtol, 'AbsTol', 0, ...
                        'Waypoints', wp);

        % 松原收敛检测（从第3项开始）
        if i > 2
            cur = sum(y);
            if abs(cur - prev) / (abs(prev) + 1e-300) < err
                break;
            end
            prev = cur;
        else
            prev = sum(y);
        end
    end

    % 梯形求和：n=0 项权重 1/2
    G = (sum(y) - 0.5*y(1)) * kb*T / (2*pi);
end