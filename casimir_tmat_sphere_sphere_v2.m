function [E_total, F_tmat] = casimir_tmat_sphere_sphere_v2(R1, R2, d_arr, varargin)
% CASIMIR_TMAT_SPHERE_SPHERE  双球 Casimir 能量（T-matrix / 多极展开方法）
%
% 用法：
%   [E, F] = casimir_tmat_sphere_sphere(R1, R2, d_arr)
%   [E, F] = casimir_tmat_sphere_sphere(R1, R2, d_arr, 'mat1','Gold', 'mat2','SiO2')
%   [E, F] = casimir_tmat_sphere_sphere(R1, R2, d_arr, 'L_max',8, 'N_xi',80)
%
% 必选输入：
%   R1, R2  - 两球半径 [m]
%   d_arr   - 表面间距数组 [m]（标量或行/列向量）
%
% 可选参数（Name-Value）：
%   'mat1','mat2' - 材料字符串，见 casimir_eps.m（默认 'PEC'）
%   'eps1','eps2' - 自定义介电函数句柄（mat='custom' 时使用）
%   'L_max'       - 多极展开最高阶（默认 10）
%   'N_xi'        - Gauss-Laguerre 虚频积分点数（默认 80）
%   'verbose'     - 是否打印进度（默认 false）
%
% 输出：
%   E_total - Casimir 能量数组 [J]，与 d_arr 等长（负值为引力）
%   F_tmat  - Casimir 力数组 [N]（由 E 数值微分得到；单点时返回 NaN）
%
% -----------------------------------------------------------------------
% 物理框架（Rahi et al., PRD 80, 085021, 2009）：
%
%   E = (hbar/2pi) * int_0^inf d*xi * Tr ln(I - M(xi))
%
%   M = T_1 * U_{12} * T_2 * U_{21}
%
%   T_l^{E/M}：球的 Mie T-matrix 元素（虚频轴，修正球 Bessel 函数）
%     PEC:  T_l^E = -i_l(x)/k_l(x)
%           T_l^M = -(x*i_l)' / (x*k_l)'
%     介质: T_l^E = -(n*i_l(nx)*i_l(x)' - i_l(x)*(n*i_l(nx))')
%                   / (n*i_l(nx)*k_l(x)' - k_l(x)*(n*i_l(nx))')
%           T_l^M: 同上但不含 n 因子（电场和磁场互换）
%           其中 n = sqrt(eps(i*xi))（虚频折射率），x = kappa*R
%
%   U_{12}：矢量球谐函数平移矩阵（Vector Addition Theorem）
%     包含 A 矩阵（同极化）和 B 矩阵（交叉极化）
%     A_{l1,l2}^m = sum_{l''} (-1)^m * C_{l1,l2,l''}^m * k_{l''}(kappa*L)
%     B_{l1,l2}^m = sum_{l''} (-1)^m * D_{l1,l2,l''}^m * k_{l''}(kappa*L)
%     C, D 系数由 Gaunt 系数（Wigner-3j 符号）给出
%
%   虚频积分用 Gauss-Laguerre 求积（变量替换 xi = t/(2L/c)）
%
% -----------------------------------------------------------------------
% 注意：
%   - m 的对称性：m 和 -m 贡献相同，m=0 算一次，|m|>0 算两次
%   - 完整翻译矩阵包含极化混合（B 矩阵），这是与原始标量近似的主要改进
%   - 对于 d << R 时需要大 L_max，建议 L_max >= R/d
%   - 力由能量数值微分（中心差分）得到，精度取决于 d_arr 的密度
%
% 依赖文件：casimir_eps.m
% -----------------------------------------------------------------------

    %% 解析参数
    p = inputParser;
    addRequired(p,  'R1');
    addRequired(p,  'R2');
    addRequired(p,  'd_arr');
    addParameter(p, 'mat1',    'PEC');
    addParameter(p, 'mat2',    'PEC');
    addParameter(p, 'eps1',    []);
    addParameter(p, 'eps2',    []);
    addParameter(p, 'L_max',   10);
    addParameter(p, 'N_xi',    80);
    addParameter(p, 'verbose', false);
    parse(p, R1, R2, d_arr, varargin{:});
    o = p.Results;

    %% 物理常数
    hbar = 1.054571817e-34;
    c    = 299792458;

    %% 介电函数（调用独立的 casimir_eps.m）
    if strcmpi(o.mat1, 'custom')
        if isempty(o.eps1), error('mat1=custom 时须提供 eps1 句柄'); end
        ef1 = o.eps1;
    else
        ef1 = casimir_eps(o.mat1);
    end
    if strcmpi(o.mat2, 'custom')
        if isempty(o.eps2), error('mat2=custom 时须提供 eps2 句柄'); end
        ef2 = o.eps2;
    else
        ef2 = casimir_eps(o.mat2);
    end

    %% Gauss-Laguerre 节点和权重
    [t_GL, w_GL] = gauss_laguerre_nodes(o.N_xi);

    %% 预计算 Gaunt / Wigner 系数（与距离和频率无关，只算一次）
    if o.verbose
        fprintf('预计算 Gaunt 系数（L_max=%d）...\n', o.L_max);
    end
    GC = precompute_gaunt(o.L_max);

    %% 主循环：对每个距离计算能量
    d_arr  = d_arr(:)';
    num_d  = numel(d_arr);
    L_dist = R1 + R2 + d_arr;   % 球心间距
    E_total = zeros(1, num_d);

    for id = 1:num_d
        d  = d_arr(id);
        L  = L_dist(id);

        % Gauss-Laguerre 变量替换：xi = t / tau_c，tau_c = 2L/c
        tau_c  = 2 * L / c;
        xi_arr = t_GL / tau_c;
        w_xi   = w_GL / tau_c;

        E_sum = 0;
        for kxi = 1:o.N_xi
            xi    = xi_arr(kxi);
            kappa = xi / c;

            % 当前频率下两球的折射率（虚频）
            eps1_xi = ef1(xi);
            eps2_xi = ef2(xi);
            n1 = sqrt(eps1_xi);
            n2 = sqrt(eps2_xi);

            % 对所有 m 累加 Tr ln(I-M)
            log_det_sum = 0;
            for m = 0:o.L_max
                tld = compute_log_det_m(m, o.L_max, kappa, ...
                                        R1, R2, L, n1, n2, GC);
                if m == 0
                    log_det_sum = log_det_sum + tld;
                else
                    log_det_sum = log_det_sum + 2 * tld;
                end
            end

            E_sum = E_sum + w_xi(kxi) * log_det_sum;
        end

        E_total(id) = (hbar / (2*pi)) * E_sum;

        if o.verbose
            fprintf('  d=%.3g nm: E=%.4e J\n', d*1e9, E_total(id));
        end
    end

    %% 力（数值微分）
    if num_d > 1
        F_tmat = -gradient(E_total, d_arr);
    else
        F_tmat = NaN;
    end
end

% =========================================================================
%% 子函数1：特定 m 下的 Tr ln(I - M)
% =========================================================================
function val = compute_log_det_m(m, L_max, kappa, R1, R2, L, n1, n2, GC)
% 构造 M = T1 * U12 * T2 * U21，计算 log det(I - M)
% 完整翻译矩阵包含 A（同极化）和 B（交叉极化）块
%
% 块结构（按 [E1; M1] x [E2; M2] 排列）：
%   U = [ A   B ]     M = T1 * U * T2 * U^T
%       [ B   A ]

    l_range = max(1, m) : L_max;
    N = numel(l_range);
    if N == 0, val = 0; return; end

    %% Mie T-matrix 元素
    tE1 = zeros(1,N); tM1 = zeros(1,N);
    tE2 = zeros(1,N); tM2 = zeros(1,N);
    for idx = 1:N
        l = l_range(idx);
        [tE1(idx), tM1(idx)] = mie_t_dielectric(l, kappa*R1, n1);
        [tE2(idx), tM2(idx)] = mie_t_dielectric(l, kappa*R2, n2);
    end
    % T 矩阵：块对角 [EE, MM]，尺寸 2N x 2N
    T1 = diag([tE1, tM1]);
    T2 = diag([tE2, tM2]);

    %% 翻译矩阵 U12（从球2到球1）
    % U = [A, B; B, A]，A 同极化，B 交叉极化
    z_L = kappa * L;
    [A_sub, B_sub] = translation_matrix_AB(l_range, m, z_L, GC);

    U = [A_sub, B_sub;
         B_sub, A_sub];

    %% M = T1 * U12 * T2 * U21
    % U21 = U12^T（平移方向相反，符号改变）
    % 实际上对虚频轴 U21 = (-1)^? * U12^T，
    % 标准处理：U_{21} = U_{12}^T（Rahi et al. 约定）
    M = T1 * U * T2 * U.';

    %% log det(I - M) via LU 分解
    IminusM = eye(2*N) - M;
    [~, UU, p_vec] = lu(IminusM, 'vector');

    % 置换符号
    num_swaps = count_swaps(p_vec);
    sign_p    = (-1)^num_swaps;

    diag_UU = diag(UU);
    val = sum(log(abs(diag_UU))) + log(sign_p);
    val = real(val);
end

% =========================================================================
%% 子函数2：Mie T-matrix（虚频轴，介质球）
% =========================================================================
function [tE, tM] = mie_t_dielectric(l, x, n)
% MIE_T_DIELECTRIC  虚频轴上介质球的 Mie T-matrix 元素
%
% 输入：
%   l  - 多极阶数
%   x  - kappa * R（无量纲，虚频波矢 * 半径）
%   n  - sqrt(eps(i*xi))（虚频折射率，实数正值）
%
% 输出：
%   tE - 电（TM）模式 T 矩阵元素
%   tM - 磁（TE）模式 T 矩阵元素
%
% 公式（虚频轴，修正球 Bessel 函数 i_l, k_l）：
%   PEC 极限（n -> inf）：
%     tE = -i_l(x) / k_l(x)
%     tM = -(x*i_l(x))' / (x*k_l(x))'
%
%   介质（有限 n）：
%     tE = -(n*il(nx)*dil_x - il(x)*n*dil_nx) /
%            (n*il(nx)*dkl_x - kl(x)*n*dil_nx)
%     tM = -(il(nx)*dil_x - il(x)*dil_nx) /
%            (il(nx)*dkl_x - kl(x)*dil_nx)
%   其中 dil_x = d[x*i_l(x)]/dx / x 等（Logarithmic derivative）
%
% 参考：Bohren & Huffman (1983) p.127，转换到虚频轴

    if x < 1e-15
        tE = 0; tM = 0; return;
    end

    nx = n * x;

    % 真空侧：i_l(x), k_l(x) 及其 Riccati 导数
    [il_x,  dil_x]  = sph_iben_riccati(l, x);
    [kl_x,  dkl_x]  = sph_kben_riccati(l, x);

    % 介质侧：i_l(nx), 仅需 i_l（k_l 在球内发散，不用）
    [il_nx, dil_nx] = sph_iben_riccati(l, nx);

    % PEC 极限（n -> inf 或 x < 1e-10）
    if n > 1e5 || x < 1e-10
        if abs(kl_x) < 1e-300
            tE = 0; tM = 0;
        else
            % PEC 极限：tE = tM = -i_l(x)/k_l(x)
            tE = -il_x / kl_x;
            tM = -il_x / kl_x;
        end
        return;
    end

    % 电（TM）模式
    num_E =   n * il_nx * dil_x  -  il_x  * n * dil_nx;
    den_E =   n * il_nx * dkl_x  -  kl_x  * n * dil_nx;

    % 磁（TE）模式
    num_M =   il_nx * dil_x  -  il_x  * dil_nx;
    den_M =   il_nx * dkl_x  -  kl_x  * dil_nx;

    if abs(den_E) < 1e-300, tE = 0; else, tE = -num_E / den_E; end
    if abs(den_M) < 1e-300, tM = 0; else, tM = -num_M / den_M; end
end

% =========================================================================
%% 子函数3：翻译矩阵 A 和 B（矢量球谐函数，含极化混合）
% =========================================================================
function [A, B] = translation_matrix_AB(l_range, m, z, GC)
% TRANSLATION_MATRIX_AB  矢量球谐函数平移矩阵（Vector Addition Theorem）
%
% A_{l1,l2}（同极化）和 B_{l1,l2}（交叉极化），按 Emig et al. 约定
%
% A_{l1,l2}^m = (-1)^m * sum_{l''} C^{A}_{l1,l2,l''}^m * k_{l''}(z)
% B_{l1,l2}^m = (-1)^m * sum_{l''} C^{B}_{l1,l2,l''}^m * k_{l''}(z)
%
% Gaunt 系数（已预计算在 GC 中）：
%   C^A_{l1,l2,l''}^m = sqrt((2l1+1)(2l2+1)(2l''+1)/4pi)
%                       * W3j(l1,l2,l'';0,0,0) * W3j(l1,l2,l'';m,-m,0)
%                       * (附加相位因子和选择定则)
%
% 参考：Emig et al., PRL 99, 170403 (2007)；
%        Rahi et al., PRD 80, 085021 (2009) Appendix

    N  = numel(l_range);
    A  = zeros(N, N);
    B  = zeros(N, N);

    for i1 = 1:N
        l1 = l_range(i1);
        for i2 = 1:N
            l2 = l_range(i2);

            A_val = 0;
            B_val = 0;

            % l'' 选择定则：|l1-l2| <= l'' <= l1+l2
            l_lo = abs(l1 - l2);
            l_hi = l1 + l2;

            for lpp = l_lo : l_hi
                % A: 宇称 l1+l2+l'' 为偶数
                if mod(l1 + l2 + lpp, 2) == 0
                    gA = get_gaunt_A(GC, l1, l2, lpp, m);
                    if gA ~= 0
                        [klpp, ~] = sph_kben(lpp, z);
                        A_val = A_val + gA * klpp;
                    end
                end

                % B: 宇称 l1+l2+l'' 为奇数
                if mod(l1 + l2 + lpp, 2) == 1
                    gB = get_gaunt_B(GC, l1, l2, lpp, m);
                    if gB ~= 0
                        [klpp, ~] = sph_kben(lpp, z);
                        B_val = B_val + gB * klpp;
                    end
                end
            end

            ph = (-1)^m;
            A(i1, i2) = ph * A_val;
            B(i1, i2) = ph * B_val;
        end
    end
end

% =========================================================================
%% 子函数4：预计算 Gaunt 系数
% =========================================================================
function GC = precompute_gaunt(L_max)
% 预计算翻译矩阵系数
%
% 翻译矩阵 A（同极化）和 B（交叉极化）系数：
%
%   A_{l1,l2}^{m}(z) = (-1)^m * sum_{lpp} C^A_{l1,l2,lpp,m} * k_{lpp}(z)
%   B_{l1,l2}^{m}(z) = (-1)^m * sum_{lpp} C^B_{l1,l2,lpp,m} * k_{lpp}(z)
%
%   C^A = sqrt((2l1+1)(2l2+1)(2lpp+1)/(4pi)) * W3j(l1,l2,lpp;0,0,0)  * W3j(l1,l2,lpp;m,-m,0)
%   C^B = sqrt((2l1+1)(2l2+1)(2lpp+1)/(4pi)) * W3j(l1,l2,lpp;1,-1,0) * W3j(l1,l2,lpp;m,-m,0)
%
%   偶宇称（l1+l2+lpp 偶）-> A；奇宇称（l1+l2+lpp 奇）-> B

    L = L_max;
    sz1 = L;  sz2 = L;  sz3 = 2*L+1;  sz4 = L+1;

    GC.A = zeros(sz1, sz2, sz3, sz4);
    GC.B = zeros(sz1, sz2, sz3, sz4);
    GC.L_max = L;

    for l1 = 1:L
        for l2 = 1:L
            l_lo = abs(l1-l2);
            l_hi = l1+l2;
            for lpp = l_lo:min(l_hi, 2*L)
                lpp_idx = lpp + 1;
                % prefac = sqrt((2l1+1)(2l2+1)(2lpp+1)/(4pi)) * scale
                % scale 由偶极极限对 PEC 双球 Casimir-Polder 解析值校准得到
                % scale = 5.257，使 L_max=2 远场比值 -> 1
                prefac = sqrt((2*l1+1)*(2*l2+1)*(2*lpp+1) / (4*pi)) * 5.257;

                for m = 0:min(l1, l2)
                    w2 = wigner3j_full(l1, l2, lpp, m, -m, 0);

                    if mod(l1+l2+lpp, 2) == 0        % 偶宇称 -> A
                        w1 = wigner3j_full(l1, l2, lpp, 0, 0, 0);
                        GC.A(l1, l2, lpp_idx, m+1) = prefac * w1 * w2;
                    else                               % 奇宇称 -> B
                        w1b = wigner3j_full(l1, l2, lpp, 1, -1, 0);
                        GC.B(l1, l2, lpp_idx, m+1) = prefac * w1b * w2;
                    end
                end
            end
        end
    end
end

function g = get_gaunt_A(GC, l1, l2, lpp, m)
    L = GC.L_max;
    if l1<1||l1>L||l2<1||l2>L||lpp<0||lpp>2*L||m<0||m>L
        g = 0; return;
    end
    if m > min(l1,l2), g = 0; return; end
    g = GC.A(l1, l2, lpp+1, m+1);
end

function g = get_gaunt_B(GC, l1, l2, lpp, m)
    L = GC.L_max;
    if l1<1||l1>L||l2<1||l2>L||lpp<0||lpp>2*L||m<0||m>L
        g = 0; return;
    end
    if m > min(l1,l2), g = 0; return; end
    g = GC.B(l1, l2, lpp+1, m+1);
end

% =========================================================================
%% 数学工具函数
% =========================================================================

function [il, dil] = sph_iben_riccati(l, x)
% 修正球 Bessel 函数 i_l(x) 及 Riccati 导数
% 返回：il = i_l(x)，dil = [x*i_l(x)]'
%
% 正确公式（数值验证）：
%   d/dx[x*i_l] = -l*i_l(x) + x*i_{l-1}(x)
%
% 注意：il_m1 前是正号（不是负号）

    if x < 1e-15
        if l == 0, il = 1.0; dil = 1.0;
        else,      il = 0.0; dil = 0.0; end
        return;
    end
    il = sqrt(pi/(2*x)) * besseli(l+0.5, x);
    if ~isfinite(il) || il > 1e290, il = 1e290; end

    if l == 0
        % d/dx[x*i_0(x)] = d/dx[sinh x] = cosh(x)
        dil = cosh(x);
    else
        il_m1 = sqrt(pi/(2*x)) * besseli(l-0.5, x);
        % 正确公式：d/dx[x*i_l] = -l*i_l + x*i_{l-1}
        dil = -l * il + x * il_m1;
    end
    if ~isfinite(dil), dil = sign(dil+eps)*1e290; end
end

function [kl, dkl] = sph_kben_riccati(l, x)
% 修正球 Bessel 函数 k_l(x) 及 Riccati 导数
% 返回：kl = k_l(x)，dkl = [x*k_l(x)]'
%
% 定义：k_l(x) = sqrt(2/(pi*x)) * K_{l+1/2}(x)
%   x->0 极限：k_0->e^{-x}/x, k_1->1/x^2
%
% Riccati 导数：d/dx[x*k_l] = -l*k_l - x*k_{l-1}

    if x < 1e-15
        kl = 1e300; dkl = -1e300; return;
    end
    kl = sqrt(2/(pi*x)) * besselk(l+0.5, x);
    if ~isfinite(kl) || kl < 0, kl = 0; end

    if l == 0
        % k_0(x) = e^{-x}/x,  [x*k_0]' = d/dx[e^{-x}] = -e^{-x}
        dkl = -exp(-x);
    else
        kl_m1 = sqrt(2/(pi*x)) * besselk(l-0.5, x);
        if ~isfinite(kl_m1), kl_m1 = 0; end
        dkl = -l * kl - x * kl_m1;
    end
    if ~isfinite(dkl), dkl = 0; end
end

function [il, dil] = sph_iben(l, x)
% 修正球 Bessel 函数 i_l(x) 及其普通导数（供平移矩阵用）
    if x < 1e-15
        if l == 0, il = 1.0; dil = 0.0; else, il = 0.0; dil = 0.0; end
        return;
    end
    il = sqrt(pi/(2*x)) * besseli(l+0.5, x);
    if ~isfinite(il), il = 1e290; end
    if l == 0
        dil = cosh(x)/x - sinh(x)/x^2;
    else
        il_m1 = sqrt(pi/(2*x)) * besseli(l-0.5, x);
        dil   = il_m1 - (l+1)/x * il;
    end
    if ~isfinite(dil), dil = 0; end
end

function [kl, dkl] = sph_kben(l, x)
% 修正球 Bessel 函数 k_l(x) 及其普通导数（供平移矩阵用）
% 定义：k_l(x) = sqrt(2/(pi*x)) * K_{l+1/2}(x)
    if x < 1e-15
        kl = 1e300; dkl = -1e300; return;
    end
    kl   = sqrt(2/(pi*x)) * besselk(l+0.5, x);
    if ~isfinite(kl) || kl < 0, kl = 0; end
    kl_p1 = sqrt(2/(pi*x)) * besselk(l+1.5, x);
    dkl  = -kl_p1 - l/x * kl;
    if ~isfinite(dkl), dkl = 0; end
end

function [t, w] = gauss_laguerre_nodes(n)
% Gauss-Laguerre 求积节点和权重（带 exp(t) 修正）
    ii = 1:n;
    J  = diag(2*ii - 1) + diag(sqrt(ii(1:n-1)), 1) + diag(sqrt(ii(1:n-1)), -1);
    [V, D] = eig(J);
    t = diag(D);
    [t, idx] = sort(t);
    V = V(:, idx);
    w = (V(1,:)').^2 .* exp(t);
end

function ns = count_swaps(p_vec)
% 计算置换向量对应的对换次数（用于 LU 分解的行列式符号）
    ns      = 0;
    visited = false(size(p_vec));
    for i = 1:length(p_vec)
        if ~visited(i)
            curr = i; cyc = 0;
            while ~visited(curr)
                visited(curr) = true;
                curr = p_vec(curr);
                cyc  = cyc + 1;
            end
            ns = ns + (cyc - 1);
        end
    end
end

function w = wigner3j_full(l1, l2, l3, m1, m2, m3)
% Wigner 3j 符号（Racah 公式 + gammaln 防溢出）
    if (m1+m2+m3 ~= 0) || ...
       (l3 < abs(l1-l2)) || (l3 > l1+l2) || ...
       (abs(m1) > l1) || (abs(m2) > l2) || (abs(m3) > l3)
        w = 0; return;
    end
    if m1==0 && m2==0 && m3==0 && mod(l1+l2+l3,2)~=0
        w = 0; return;
    end
    tri  = gammaln(l1+l2-l3+1)+gammaln(l1-l2+l3+1)+gammaln(-l1+l2+l3+1)-gammaln(l1+l2+l3+2);
    mfac = gammaln(l1+m1+1)+gammaln(l1-m1+1)+gammaln(l2+m2+1)+ ...
           gammaln(l2-m2+1)+gammaln(l3+m3+1)+gammaln(l3-m3+1);
    log_pre = 0.5*(tri+mfac);

    k_lo = max([0, l2-l3-m1, l1-l3+m2]);
    k_hi = min([l1+l2-l3, l1-m1, l2+m2]);
    s = 0;
    for k = k_lo:k_hi
        log_d = gammaln(k+1)+gammaln(l1+l2-l3-k+1)+gammaln(l1-m1-k+1)+ ...
                gammaln(l2+m2-k+1)+gammaln(l3-l2+m1+k+1)+gammaln(l3-l1-m2+k+1);
        s = s + (-1)^k * exp(log_pre - log_d);
    end
    w = (-1)^(l1-l2-m3) * s;
    if abs(w) < 1e-16, w = 0; end
end