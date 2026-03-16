function f = casimir_eps(material, varargin)
% CASIMIR_EPS  虚频轴介电函数 eps(i*xi) 的句柄
%
% 用法：
%   f = casimir_eps('Gold')
%   f = casimir_eps('custom', 'handle', @(xi) ...)
%
% 输入：
%   material - 材料名称字符串（不区分大小写）
%
% 输出：
%   f - 函数句柄 f(xi_array)，xi 单位 [rad/s]，返回正实数数组
%       虚频轴上 eps(i*xi) 恒为实数且 >= 1（物理要求）
%
% -----------------------------------------------------------------------
% 支持材料：
%
%   'PEC'    理想导体，eps -> +inf，用 1e12 近似
%
%   'Gold'   金，Drude 模型
%              eps = 1 + wp^2/(xi^2 + gamma*xi)
%              wp = 1.37e16 rad/s，gamma = 5.32e13 rad/s
%              xi=0 时取 PEC 极限（eps=1e12）
%              参考：Lambrecht & Reynaud, EPJD 8 (2000) 43
%
%   'Silver' 银，Drude 模型
%              wp = 1.39e16 rad/s，gamma = 2.73e13 rad/s
%              参考：Johnson & Christy, PRB 6 (1972) 4370
%
%   'SiO2'   熔融石英，Lorentz 双振子拟合（虚频轴）
%              IR振子: C=1.098, omega=8.35e13 rad/s
%              UV振子: C=1.696, omega=2.03e16 rad/s
%              参考：Parsegian, "Van der Waals Forces" (2006) Table A.4
%
%   'Si'     本征硅，单振子 + 高频介电常数
%              eps_inf=11.87，C=0.864，omega=6.6e15 rad/s
%              参考：Parsegian (2006)
%
%   'PS'     聚苯乙烯，双振子（IR + UV）
%              参考：Parsegian (2006) Table A.5
%
%   'PTFE'   聚四氟乙烯（特氟龙），双振子（IR + UV）
%              参考：Parsegian (2006) Table A.5
%
%   'Water'  水，六振子 Lorentz 模型
%              参考：Parsegian (2006) Table A.3
%
%   'custom' 用户自定义，须额外传入 'handle' 参数：
%              f = casimir_eps('custom', 'handle', @(xi) your_func(xi))
%
% -----------------------------------------------------------------------
% 所有 Lorentz 振子形式：
%   eps(i*xi) = eps_inf + sum_j  C_j * omega_j^2 / (omega_j^2 + xi^2)
% Drude 形式：
%   eps(i*xi) = 1 + wp^2 / (xi^2 + gamma*xi)   （xi > 0）
%   eps(0)    = +inf  ->  取 1e12
% -----------------------------------------------------------------------

    % 物理常数（仅供内部单位转换用）
    hb = 1.054571817e-34;
    ev = 1.6021766208e-19;

    switch lower(strtrim(material))

        % ----------------------------------------------------------
        case 'pec'
            f = @(xi) 1e12 * ones(size(xi));

        % ----------------------------------------------------------
        case 'gold'
            wp    = 1.37e16;    % [rad/s]
            gamma = 5.32e13;    % [rad/s]
            f = @(xi) arrayfun(@(x) drude_eps(x, 1, wp, gamma), xi);

        % ----------------------------------------------------------
        case 'silver'
            wp    = 1.39e16;
            gamma = 2.73e13;
            f = @(xi) arrayfun(@(x) drude_eps(x, 1, wp, gamma), xi);

        % ----------------------------------------------------------
        case 'sio2'
            % Lorentz 双振子，参数已转换为 rad/s
            C  = [1.098,  1.696];
            w0 = [8.35e13, 2.03e16];
            f = lorentz_handle(1, C, w0);

        % ----------------------------------------------------------
        case 'si'
            C  = 0.864;
            w0 = 6.6e15;
            f = lorentz_handle(11.87, C, w0);

        % ----------------------------------------------------------
        case 'ps'
            % 聚苯乙烯
            C  = [0.121,  1.455];
            w0 = [2.32e14, 1.50e16];
            f = lorentz_handle(1, C, w0);

        % ----------------------------------------------------------
        case 'ptfe'
            % 聚四氟乙烯
            C  = [0.494,  1.543];
            w0 = [1.50e14, 1.52e16];
            f = lorentz_handle(1, C, w0);

        % ----------------------------------------------------------
        case 'water'
            % 水，六振子（微波+红外+紫外）
            C  = [75.2,  3.48,  0.10,  0.05,  0.65,  0.59];
            w0 = [1.07e11, 1.01e14, 3.19e14, 5.65e14, 1.57e16, 2.51e16];
            f = lorentz_handle(1, C, w0);

        % ----------------------------------------------------------
        case 'custom'
            p = inputParser;
            addParameter(p, 'handle', []);
            parse(p, varargin{:});
            if isempty(p.Results.handle)
                error('casimir_eps: custom 材料须提供 ''handle'' 参数，例：\n  casimir_eps(''custom'',''handle'',@(xi)...)');
            end
            f = p.Results.handle;

        % ----------------------------------------------------------
        otherwise
            error(['casimir_eps: 未知材料 "%s"。\n' ...
                   '支持：PEC | Gold | Silver | SiO2 | Si | PS | PTFE | Water | custom'], ...
                   material);
    end
end

% =========================================================================
%% 内部辅助函数
% =========================================================================

function f = lorentz_handle(eps_inf, C, w0)
% 返回 Lorentz 振子句柄：eps = eps_inf + sum C_j*w0_j^2/(w0_j^2+xi^2)
    C  = C(:)';   % 行向量
    w0 = w0(:)';
    f  = @(xi) eps_inf + sum( ...
             bsxfun(@times, C .* w0.^2, ...
                    1 ./ bsxfun(@plus, w0.^2, xi(:).^2)), 2)';
end

function ep = drude_eps(xi, eps_inf, wp, gamma)
% Drude 模型标量，处理 xi=0 极限（金属静态极限 eps->+inf）
    if xi == 0
        ep = 1e12;
    else
        ep = eps_inf + wp^2 / (xi^2 + gamma*xi);
    end
end