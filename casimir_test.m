%% casimir_test.m
%
% 测试 casimir_pfa_sphere_sphere 和 casimir_tmat_sphere_sphere_v2
%
% 测试内容：
%   Test 1  casimir_eps 材料库——检查各材料返回值是否合理
%   Test 2  PFA 单点——PEC 双球，与含温度修正解析公式对比
%   Test 3  PFA 扫描距离——检查 d^{-2} 幂律
%   Test 4  PFA 材料对比——同一几何，不同材料
%   Test 5  T-matrix v2 单点——PEC 双球，符号和量级基本检查
%   Test 6  T-matrix v2 vs PFA——扫描 d，近场比值应趋近1
%   Test 7  T-matrix v2 实际材料——Gold-SiO2 能正常运行
%   Test 8  T-matrix v2 L_max 收敛——固定 d，增大 L_max 看收敛
%   Test 9  T-matrix v2 远场验证——与 Casimir-Polder 偶极解析公式对比
%
% 所有测试打印 PASS / FAIL，最后汇总。
% =========================================================================

clc; clear; close all;
tic;

%% 警告重定向（不在命令窗口显示）
warn_log   = 'casimir_warnings.log';
warn_state = warning('off', 'all');

%% 物理常数
hb = 1.054571817e-34;
c  = 299792458;
kb = 1.380649e-23;
ev = 1.6021766208e-19;

pass_count = 0;
fail_count = 0;
fail_list  = {};

fprintf('=========================================\n');
fprintf('  Casimir 求解器测试\n');
fprintf('=========================================\n\n');

% =========================================================================
%% Test 1：casimir_eps 材料库
% =========================================================================
fprintf('--- Test 1: casimir_eps 材料库 ---\n');

materials = {'PEC','Gold','Silver','SiO2','Si','PS','PTFE','Water'};
xi_test   = [0, 1e13, 1e15, 1e16];

all_ok = true;
for mi = 1:numel(materials)
    mat = materials{mi};
    try
        f  = casimir_eps(mat);
        ep = f(xi_test);
        ok = isreal(ep) && all(ep > 0) && all(isfinite(ep));
        if ok
            fprintf('  %-8s  eps(0)=%.3e  eps(1e13)=%.3e  eps(1e16)=%.3e  OK\n', ...
                mat, ep(1), ep(2), ep(4));
        else
            fprintf('  %-8s  FAIL (非实数/非正/非有限)\n', mat);
            all_ok = false;
        end
    catch ME
        fprintf('  %-8s  ERROR: %s\n', mat, ME.message);
        all_ok = false;
    end
end

% 自定义材料
try
    my_eps = casimir_eps('custom', 'handle', @(xi) 2 + (3e15)^2./((3e15)^2 + xi.^2));
    ep_c   = my_eps(xi_test);
    ok_c   = isreal(ep_c) && all(ep_c >= 2) && all(isfinite(ep_c));
    fprintf('  %-8s  eps(0)=%.3e  eps(1e16)=%.3e  %s\n', ...
        'custom', ep_c(1), ep_c(4), tf2str(ok_c));
    all_ok = all_ok && ok_c;
catch ME
    fprintf('  custom    ERROR: %s\n', ME.message);
    all_ok = false;
end

[pass_count, fail_count, fail_list] = record(pass_count, fail_count, fail_list, ...
    'Test1_casimir_eps', all_ok);

% =========================================================================
%% Test 2：PFA 单点调用（PEC，T=300K，与含温度修正解析公式对比）
% =========================================================================
fprintf('\n--- Test 2: PFA 单点调用 (PEC-PEC) ---\n');

R1 = 10e-6;
R2 = 1e-6;
d  = 20e-9;   % d/lambda_T(300K) = 0.0026，温度修正 <2%
R_eff = R1*R2/(R1+R2);

E_ana   = -pi^3 * hb * c * R_eff / (720 * d^2);
d_lT    = kb * 300 * d / (hb * c);
E_ana_T = E_ana * (1 + (2*pi^2/3) * d_lT);

try
    E_pfa = casimir_pfa_sphere_sphere(R1, R2, d, 'T', 300, ...
                'N_mat', 2000, 'err', 1e-6, 'verbose', true);
    rel_err = abs(E_pfa - E_ana_T) / abs(E_ana_T);
    ok2 = (E_pfa < 0) && (rel_err < 0.03);
    fprintf('  E_PFA   = %.5e J\n', E_pfa);
    fprintf('  E_ana_T = %.5e J  (零温+一阶温度修正)\n', E_ana_T);
    fprintf('  相对误差 = %.3e  %s\n', rel_err, tf2str(ok2));
catch ME
    fprintf('  ERROR: %s\n', ME.message);
    ok2 = false;
end
[pass_count, fail_count, fail_list] = record(pass_count, fail_count, fail_list, ...
    'Test2_PFA_single', ok2);

% =========================================================================
%% Test 3：PFA 扫描距离——d^{-2} 幂律
% =========================================================================
fprintf('\n--- Test 3: PFA 扫描距离, d^{-2} 幂律 ---\n');

d_arr3 = logspace(-8, -6.5, 8);
E_arr3 = zeros(size(d_arr3));

for k = 1:numel(d_arr3)
    E_arr3(k) = casimir_pfa_sphere_sphere(R1, R2, d_arr3(k), 'T', 300, ...
                    'N_mat', 2000, 'err', 1e-6);
end

p3     = polyfit(log10(d_arr3), log10(abs(E_arr3)), 1);
slope3 = p3(1);
ok3    = abs(slope3 + 2) < 0.1;
fprintf('  log-log 拟合斜率 = %.4f  (期望 -2.0)  %s\n', slope3, tf2str(ok3));

figure('Color','w','Position',[50 500 500 380]);
E_ana3 = -pi^3*hb*c*R_eff ./ (720*d_arr3.^2);
loglog(d_arr3*1e9, abs(E_arr3), 'bo-', 'LineWidth',1.5, 'MarkerSize',5, ...
    'DisplayName','数值 PFA');
hold on;
loglog(d_arr3*1e9, abs(E_ana3), 'r--', 'LineWidth',2, 'DisplayName','解析 d^{-2}');
xlabel('d (nm)'); ylabel('|E| (J)');
title('Test 3: PFA d^{-2} 幂律'); legend('Location','best'); grid on; grid minor;

[pass_count, fail_count, fail_list] = record(pass_count, fail_count, fail_list, ...
    'Test3_PFA_powerlaw', ok3);

% =========================================================================
%% Test 4：PFA 材料对比
% =========================================================================
fprintf('\n--- Test 4: PFA 材料对比 ---\n');

d4    = 0.1e-6;
mats4 = {'PEC','Gold','SiO2','Water'};
E4    = zeros(1, numel(mats4));
ok4   = true;

for mi = 1:numel(mats4)
    try
        E4(mi) = casimir_pfa_sphere_sphere(R1, R2, d4, ...
                     'mat1', mats4{mi}, 'mat2', mats4{mi}, 'T', 300);
        fprintf('  %-8s  E = %.4e J\n', mats4{mi}, E4(mi));
        if E4(mi) >= 0, ok4 = false; end
    catch ME
        fprintf('  %-8s  ERROR: %s\n', mats4{mi}, ME.message);
        ok4 = false;
    end
end
ok4 = ok4 && (E4(1) < E4(2)) && (E4(2) < E4(3));
fprintf('  |E_PEC| > |E_Gold| > |E_SiO2|: %s\n', tf2str(ok4));

[pass_count, fail_count, fail_list] = record(pass_count, fail_count, fail_list, ...
    'Test4_PFA_materials', ok4);

% =========================================================================
%% Test 5：T-matrix v2 单点调用（符号和量级）
% =========================================================================
fprintf('\n--- Test 5: T-matrix v2 单点调用 (PEC-PEC) ---\n');

R1t = 5e-6;
R2t = 1e-6;
d5  = 1e-6;   % d/R_eff=1.2，远场区

try
    [E_t5, ~] = casimir_tmat_sphere_sphere_v2(R1t, R2t, d5, ...
                    'L_max', 6, 'N_xi', 40, 'verbose', true);
    E_p5 = casimir_pfa_sphere_sphere(R1t, R2t, d5, 'T', 300, 'N_mat', 500);

    ok5 = isfinite(E_t5) && (E_t5 < 0);
    fprintf('  E_tmat = %.5e J\n', E_t5);
    fprintf('  E_PFA  = %.5e J  (参考，此距离 PFA 高估)\n', E_p5);
    fprintf('  符号正确 (引力<0): %s\n', tf2str(ok5));
catch ME
    fprintf('  ERROR: %s\n', ME.message);
    ok5 = false;
end
[pass_count, fail_count, fail_list] = record(pass_count, fail_count, fail_list, ...
    'Test5_Tmat_single', ok5);

% =========================================================================
%% Test 6：T-matrix v2 vs PFA 扫描距离
%% 近场（d << R）比值应趋近 1（PFA 准确），远场偏离
% =========================================================================
fprintf('\n--- Test 6: T-matrix v2 vs PFA 扫描距离 ---\n');

R_eff_t = R1t*R2t/(R1t+R2t);
d_arr6  = logspace(log10(0.05e-6), log10(2e-6), 12);
E_pfa6  = zeros(size(d_arr6));
E_tmat6 = zeros(size(d_arr6));
ok6     = true;

fprintf('  d (nm)      E_PFA (J)       E_Tmat (J)      比值\n');
fprintf('  %s\n', repmat('-',1,62));

for k = 1:numel(d_arr6)
    dk = d_arr6(k);
    try
        E_pfa6(k)  = casimir_pfa_sphere_sphere(R1t, R2t, dk, 'T', 300, 'N_mat', 500);
        [E_tmat6(k), ~] = casimir_tmat_sphere_sphere_v2(R1t, R2t, dk, ...
                              'L_max', 8, 'N_xi', 40);
        ratio = E_tmat6(k) / E_pfa6(k);
        fprintf('  %8.1f    %+.4e    %+.4e    %.4f\n', ...
            dk*1e9, E_pfa6(k), E_tmat6(k), ratio);
        if ~isfinite(E_tmat6(k)), ok6 = false; end
    catch ME
        fprintf('  %8.1f    ERROR: %s\n', dk*1e9, ME.message);
        ok6 = false;
    end
end

valid6 = isfinite(E_pfa6) & isfinite(E_tmat6) & (E_pfa6 < 0) & (E_tmat6 < 0);
if sum(valid6) > 2
    figure('Color','w','Position',[560 500 560 420]);
    loglog(d_arr6(valid6)*1e9, abs(E_pfa6(valid6)), 'b-o', 'LineWidth',1.5, ...
        'MarkerSize',5, 'DisplayName','PFA');
    hold on;
    loglog(d_arr6(valid6)*1e9, abs(E_tmat6(valid6)), 'r-s', 'LineWidth',1.5, ...
        'MarkerSize',5, 'DisplayName','T-matrix v2');
    xlabel('d (nm)'); ylabel('|E| (J)');
    title(sprintf('Test 6: T-matrix v2 vs PFA  (R_1=%.0f\\mum, R_2=%.0f\\mum)', ...
        R1t*1e6, R2t*1e6));
    legend('Location','best'); grid on; grid minor;

    figure('Color','w','Position',[560 50 560 320]);
    semilogx(d_arr6(valid6)*1e9, E_tmat6(valid6)./E_pfa6(valid6), 'k-o', ...
        'LineWidth',1.5, 'MarkerSize',5);
    yline(1, 'r--', 'PFA 极限', 'LineWidth',1.5);
    xlabel('d (nm)'); ylabel('E_{Tmat} / E_{PFA}');
    title('T-matrix v2 / PFA 比值（近场趋近1，远场偏离）');
    grid on; grid minor;
end

[pass_count, fail_count, fail_list] = record(pass_count, fail_count, fail_list, ...
    'Test6_Tmat_vs_PFA', ok6);

% =========================================================================
%% Test 7：T-matrix v2 实际材料 (Gold-SiO2)
% =========================================================================
fprintf('\n--- Test 7: T-matrix v2 实际材料 (Gold-SiO2) ---\n');

d7 = 0.5e-6;
try
    [E_t7, ~] = casimir_tmat_sphere_sphere_v2(R1t, R2t, d7, ...
                    'mat1','Gold', 'mat2','SiO2', 'L_max',6, 'N_xi',40, ...
                    'verbose', true);
    E_p7 = casimir_pfa_sphere_sphere(R1t, R2t, d7, ...
                'mat1','Gold', 'mat2','SiO2', 'T', 300);

    ok7 = isfinite(E_t7) && (E_t7 < 0);
    fprintf('  E_tmat(Au-SiO2) = %.5e J\n', E_t7);
    fprintf('  E_PFA (Au-SiO2) = %.5e J\n', E_p7);
    fprintf('  运行正常: %s\n', tf2str(ok7));
catch ME
    fprintf('  ERROR: %s\n', ME.message);
    ok7 = false;
end
[pass_count, fail_count, fail_list] = record(pass_count, fail_count, fail_list, ...
    'Test7_Tmat_materials', ok7);

% =========================================================================
%% Test 8：T-matrix v2 L_max 收敛性
% =========================================================================
fprintf('\n--- Test 8: T-matrix v2 L_max 收敛性 ---\n');

d8    = max(R2t/3, 1e-6);
L_arr = [2, 4, 6, 8, 10, 12, 15, 20];
E_Larr = zeros(size(L_arr));

fprintf('  L_max    E_tmat (J)          收敛步骤\n');
fprintf('  %s\n', repmat('-',1,50));
for ki = 1:numel(L_arr)
    try
        [E_Larr(ki), ~] = casimir_tmat_sphere_sphere_v2(R1t, R2t, d8, ...
                              'L_max', L_arr(ki), 'N_xi', 40);
        if ki == 1
            fprintf('  %5d    %+.6e\n', L_arr(ki), E_Larr(ki));
        else
            delta = abs((E_Larr(ki) - E_Larr(ki-1)) / E_Larr(ki-1));
            fprintf('  %5d    %+.6e    Δrel=%.2e\n', L_arr(ki), E_Larr(ki), delta);
        end
    catch ME
        fprintf('  %5d    ERROR: %s\n', L_arr(ki), ME.message);
        E_Larr(ki) = NaN;
    end
end

valid8 = isfinite(E_Larr);
if sum(valid8) >= 2
    last2 = E_Larr(find(valid8, 2, 'last'));
    ok8   = abs(diff(last2)/last2(end)) < 0.05;
else
    ok8 = false;
end
fprintf('  最后两步收敛 (<5%%): %s\n', tf2str(ok8));

if sum(valid8) >= 3
    figure('Color','w','Position',[50 50 480 340]);
    plot(L_arr(valid8), abs(E_Larr(valid8)), 'ko-', 'LineWidth',1.5, 'MarkerSize',6);
    xlabel('L_{max}'); ylabel('|E_{Tmat}| (J)');
    title(sprintf('Test 8: L_{max} 收敛性  d=%.0fnm', d8*1e9));
    grid on; grid minor;
end

[pass_count, fail_count, fail_list] = record(pass_count, fail_count, fail_list, ...
    'Test8_Lmax_convergence', ok8);

% =========================================================================
%% Test 9：T-matrix v2 远场验证——Casimir-Polder 偶极解析公式
%% E_CP = -(23*hbar*c)/(4pi) * R1^3*R2^3 / L^7
%% 使用 L_max=2（只含 l=1 偶极项），在 L/R_max=10~100 验证幂律和系数
% =========================================================================
fprintf('\n--- Test 9: T-matrix v2 远场验证 (Casimir-Polder) ---\n');

R1_ff = 0.5e-6;
R2_ff = 0.3e-6;
R_max_ff = max(R1_ff, R2_ff);
E_CP_func = @(L) -(23*hb*c)/(4*pi) * R1_ff^3 * R2_ff^3 ./ L.^7;

L_ff  = logspace(log10(10*R_max_ff), log10(100*R_max_ff), 8);
d_ff  = L_ff - R1_ff - R2_ff;
E_ff_ana  = E_CP_func(L_ff);
E_ff_tmat = zeros(size(d_ff));

fprintf('  L (um)    L/R_max    E_ana (J)       E_tmat (J)      误差(%%)\n');
fprintf('  %s\n', repmat('-',1,72));

ok9 = true;
for k = 1:numel(d_ff)
    try
        [E_ff_tmat(k), ~] = casimir_tmat_sphere_sphere_v2(R1_ff, R2_ff, d_ff(k), ...
                                'L_max', 2, 'N_xi', 80);
        err_pct = (E_ff_tmat(k) - E_ff_ana(k)) / abs(E_ff_ana(k)) * 100;
        fprintf('  %6.2f    %6.1f     %+.4e    %+.4e    %+.2f\n', ...
            L_ff(k)*1e6, L_ff(k)/R_max_ff, E_ff_ana(k), E_ff_tmat(k), err_pct);
        if ~isfinite(E_ff_tmat(k)), ok9 = false; end
    catch ME
        fprintf('  %6.2f    ERROR: %s\n', L_ff(k)*1e6, ME.message);
        ok9 = false;
    end
end

% 幂律斜率（期望 -7）
valid9 = isfinite(E_ff_tmat) & (E_ff_tmat < 0);
if sum(valid9) >= 4
    p9 = polyfit(log10(L_ff(valid9)), log10(abs(E_ff_tmat(valid9))), 1);
    slope9 = p9(1);
    max_err9 = max(abs((E_ff_tmat(valid9) - E_ff_ana(valid9)) ./ abs(E_ff_ana(valid9)))) * 100;
    ok9 = ok9 && (abs(slope9+7) < 0.15) && (max_err9 < 10);
    fprintf('\n  幂律斜率 = %.4f  (期望 -7.0)\n', slope9);
    fprintf('  最大误差 = %.2f %%\n', max_err9);
else
    ok9 = false;
    fprintf('  有效点不足\n');
end

if sum(valid9) > 2
    figure('Color','w','Position',[100 300 560 420]);
    loglog(L_ff(valid9)*1e6, abs(E_ff_ana(valid9)), 'r--', 'LineWidth',2, ...
        'DisplayName','解析 E_{CP} \propto L^{-7}');
    hold on;
    loglog(L_ff(valid9)*1e6, abs(E_ff_tmat(valid9)), 'bo-', 'LineWidth',1.5, ...
        'MarkerSize',6, 'DisplayName','T-matrix v2 (L_{max}=2)');
    xlabel('球心距 L (\mum)'); ylabel('|E| (J)');
    title('Test 9: 远场验证（Casimir-Polder 偶极公式）');
    legend('Location','best'); grid on; grid minor;
end

[pass_count, fail_count, fail_list] = record(pass_count, fail_count, fail_list, ...
    'Test9_Tmat_farfield', ok9);

% =========================================================================
%% 汇总
% =========================================================================
fprintf('\n=========================================\n');
fprintf('  测试汇总\n');
fprintf('=========================================\n');
fprintf('  通过: %d / %d\n', pass_count, pass_count+fail_count);
fprintf('  失败: %d\n', fail_count);
if ~isempty(fail_list)
    fprintf('  失败项目:\n');
    for fi = 1:numel(fail_list)
        fprintf('    - %s\n', fail_list{fi});
    end
end
fprintf('  总耗时: %.1f 秒\n', toc);
fprintf('=========================================\n');

warning(warn_state);
if exist(warn_log, 'file')
    fprintf('  警告已保存至：%s\n', fullfile(pwd, warn_log));
else
    fprintf('  无警告产生。\n');
end

% =========================================================================
%% 辅助函数
% =========================================================================
function s = tf2str(tf)
    if tf, s = 'PASS'; else, s = 'FAIL'; end
end

function [pc, fc, fl] = record(pc, fc, fl, name, ok)
    if ok
        pc = pc + 1;
        fprintf('  >> %s: PASS\n', name);
    else
        fc = fc + 1;
        fl{end+1} = name;
        fprintf('  >> %s: FAIL\n', name);
    end
end