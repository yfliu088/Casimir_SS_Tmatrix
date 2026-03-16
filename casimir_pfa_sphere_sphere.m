function E = casimir_pfa_sphere_sphere(R1, R2, d, varargin)
% CASIMIR_PFA_SPHERE_SPHERE  双球 Casimir 能量（PFA / Derjaguin 近似）
%
% 用法：
%   E = casimir_pfa_sphere_sphere(R1, R2, d)
%   E = casimir_pfa_sphere_sphere(R1, R2, d, 'mat1','Gold', 'mat2','SiO2')
%   E = casimir_pfa_sphere_sphere(R1, R2, d, 'T', 300, 'N_mat', 2000)
%
% 必选输入：
%   R1    - 球1半径 [m]
%   R2    - 球2半径 [m]
%   d     - 表面间距 [m]  （需满足 d << min(R1,R2)，PFA 条件）
%
% 可选参数（Name-Value）：
%   'mat1'    - 球1材料字符串（默认 'PEC'）
%   'mat2'    - 球2材料字符串（默认 'PEC'）
%               可选：'PEC' | 'SiO2' | 'Gold' | 'Silver' | 'PS' |
%                     'PTFE' | 'Si' | 'custom'
%   'eps1'    - 球1自定义介电函数句柄 @(xi) ...（仅 mat1='custom' 时使用）
%   'eps2'    - 球2自定义介电函数句柄 @(xi) ...（仅 mat2='custom' 时使用）
%   'T'       - 温度 [K]（默认 300）
%   'N_mat'   - 松原频率截断数（默认 2000）
%   'err'     - 松原求和收敛判据（默认 1e-6）
%   'k_rtol'  - k 积分相对误差（默认 1e-6）
%   'r_rtol'  - 外层 r 积分相对误差（默认 1e-4）
%   'verbose' - 是否打印信息（默认 false）
%
% 输出：
%   E  - PFA Casimir 能量 [J]（负值为引力）
%
% 物理公式：
%   E = 2*pi*R_eff * int_{d}^{inf} G(r) dr
%   R_eff = R1*R2/(R1+R2)
%   G(r) 为平板-平板 Lifshitz 自由能密度 [J/m^2]
%
% 外层积分做对数变量替换 r = d*exp(t)，消除下限奇异性：
%   E = 2*pi*R_eff * int_{0}^{ln(r_fac)} G(d*e^t)*d*e^t dt
%
% 注意：
%   - 力可由 F = -dE/dd 数值微分得到，或直接用 F = -2*pi*R_eff*G(d)
%   - Gold/Silver 的 n=0 松原项在 xi->0 时取 PEC 极限（eps->inf）
%
% 参考文献：
%   Derjaguin (1934); Lifshitz (1956);
%   Parsegian, "Van der Waals Forces" (2006) [材料参数]
%   Emig et al., PRL 99, 170403 (2007) [验证]

%% ---- 解析可选参数 ----
p = inputParser;
addRequired(p,  'R1');
addRequired(p,  'R2');
addRequired(p,  'd');
addParameter(p, 'mat1',    'PEC');
addParameter(p, 'mat2',    'PEC');
addParameter(p, 'eps1',    []);        % 自定义介电函数句柄
addParameter(p, 'eps2',    []);
addParameter(p, 'T',       300);
addParameter(p, 'N_mat',   2000);
addParameter(p, 'err',     1e-6);
addParameter(p, 'k_rtol',  1e-6);
addParameter(p, 'r_rtol',  1e-4);
addParameter(p, 'verbose', false);
parse(p, R1, R2, d, varargin{:});
o = p.Results;

%% ---- 物理常数 ----
c  = 299792458;
hb = 1.054571817e-34;
ev = 1.6021766208e-19;
kb = 1.380649e-23;

%% ---- 介电函数 ----
if strcmpi(o.mat1, 'custom')
    if isempty(o.eps1)
        error('mat1=custom 时必须提供 eps1 句柄');
    end
    ef1 = o.eps1;
else
    ef1 = casimir_eps(o.mat1, hb, ev);
end

if strcmpi(o.mat2, 'custom')
    if isempty(o.eps2)
        error('mat2=custom 时必须提供 eps2 句柄');
    end
    ef2 = o.eps2;
else
    ef2 = casimir_eps(o.mat2, hb, ev);
end

%% ---- Derjaguin 等效半径 ----
R_eff = R1 * R2 / (R1 + R2);

%% ---- 打印信息 ----
if o.verbose
    fprintf('--- casimir_pfa_sphere_sphere ---\n');
    fprintf('  R1=%.3g um, mat1=%s\n', R1*1e6, o.mat1);
    fprintf('  R2=%.3g um, mat2=%s\n', R2*1e6, o.mat2);
    fprintf('  R_eff=%.3g um\n', R_eff*1e6);
    fprintf('  d=%.3g nm, T=%.1f K\n', d*1e9, o.T);
end

%% ---- PFA 能量积分 ----
% 变量替换 r = d*exp(t)，t in [0, t_max]
% int_{d}^{inf} G(r) dr = int_{0}^{t_max} G(d*e^t)*d*e^t dt
% t_max = ln(200) 对应 r = 200d（G 此时已可忽略）
t_max = log(200);

integrand_t = @(t) arrayfun( ...
    @(ti) casimir_lifshitz_G(d*exp(ti), o.T, ef1, ef2, ...
          o.N_mat, o.err, o.k_rtol, c, hb, kb) * d * exp(ti), t);

E = 2*pi * R_eff * integral(integrand_t, 0, t_max, ...
                             'RelTol', o.r_rtol, 'AbsTol', 0);

if o.verbose
    G0 = casimir_lifshitz_G(d, o.T, ef1, ef2, o.N_mat, o.err, o.k_rtol, c, hb, kb);
    fprintf('  G(d) = %.4e J/m^2\n', G0);
    fprintf('  F    = %.4e N\n', -2*pi*R_eff*G0);
    fprintf('  E    = %.4e J = %.4e eV\n', E, E/ev);
end

end % casimir_pfa_sphere_sphere


