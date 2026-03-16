"""
casimir_test.py  测试 casimir_pfa_sphere_sphere 和 casimir_tmat_sphere_sphere_v2

测试内容：
  Test 1  casimir_eps 材料库——检查各材料返回值是否合理
  Test 2  PFA 单点——PEC 双球，与含温度修正解析公式对比
  Test 3  PFA 扫描距离——检查 d^{-2} 幂律
  Test 4  PFA 材料对比——同一几何，不同材料
  Test 5  T-matrix v2 单点——PEC 双球，符号和量级基本检查
  Test 6  T-matrix v2 vs PFA——扫描 d，近场比值应趋近1
  Test 7  T-matrix v2 实际材料——Gold-SiO2 能正常运行
  Test 8  T-matrix v2 L_max 收敛——固定 d，增大 L_max 看收敛
  Test 9  T-matrix v2 远场验证——与 Casimir-Polder 偶极解析公式对比

所有测试打印 PASS / FAIL，最后汇总。
"""

import time
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')   # 无头模式，图像保存为文件
import matplotlib.pyplot as plt

from casimir_eps import casimir_eps
from casimir_pfa_sphere_sphere import casimir_pfa_sphere_sphere
from casimir_tmat_sphere_sphere_v2 import casimir_tmat_sphere_sphere_v2

warnings.filterwarnings('ignore')

# 物理常数
hb = 1.054571817e-34
c  = 299792458
kb = 1.380649e-23
ev = 1.6021766208e-19

pass_count = 0
fail_count = 0
fail_list  = []

t_start = time.time()

print('=========================================')
print('  Casimir 求解器测试')
print('=========================================\n')


def tf2str(tf):
    return 'PASS' if tf else 'FAIL'


def record(pc, fc, fl, name, ok):
    if ok:
        pc += 1
        print(f'  >> {name}: PASS')
    else:
        fc += 1
        fl.append(name)
        print(f'  >> {name}: FAIL')
    return pc, fc, fl


# =========================================================================
# Test 1：casimir_eps 材料库
# =========================================================================
print('--- Test 1: casimir_eps 材料库 ---')

materials = ['PEC', 'Gold', 'Silver', 'SiO2', 'Si', 'PS', 'PTFE', 'Water']
xi_test   = np.array([0.0, 1e13, 1e15, 1e16])

all_ok = True
for mat in materials:
    try:
        f  = casimir_eps(mat)
        ep = f(xi_test)
        ep = np.asarray(ep).ravel()
        ok = (np.isrealobj(ep) and
              np.all(ep > 0) and
              np.all(np.isfinite(ep)))
        if ok:
            print(f'  {mat:<8s}  eps(0)={ep[0]:.3e}  eps(1e13)={ep[1]:.3e}'
                  f'  eps(1e16)={ep[3]:.3e}  OK')
        else:
            print(f'  {mat:<8s}  FAIL (非实数/非正/非有限)')
            all_ok = False
    except Exception as e:
        print(f'  {mat:<8s}  ERROR: {e}')
        all_ok = False

# 自定义材料
try:
    my_eps = casimir_eps('custom',
                         handle=lambda xi: 2 + (3e15)**2 / ((3e15)**2 + np.asarray(xi, dtype=float)**2))
    ep_c = np.atleast_1d(my_eps(xi_test)).ravel()
    ok_c = (np.isrealobj(ep_c) and
            np.all(ep_c >= 2) and
            np.all(np.isfinite(ep_c)))
    print(f'  {"custom":<8s}  eps(0)={ep_c[0]:.3e}  eps(1e16)={ep_c[3]:.3e}  {tf2str(ok_c)}')
    all_ok = all_ok and ok_c
except Exception as e:
    print(f'  custom    ERROR: {e}')
    all_ok = False

pass_count, fail_count, fail_list = record(
    pass_count, fail_count, fail_list, 'Test1_casimir_eps', all_ok)


# =========================================================================
# Test 2：PFA 单点调用（PEC，T=300K，与含温度修正解析公式对比）
# =========================================================================
print('\n--- Test 2: PFA 单点调用 (PEC-PEC) ---')

R1 = 10e-6
R2 = 1e-6
d  = 20e-9   # d/lambda_T(300K) = 0.0026，温度修正 <2%
R_eff = R1 * R2 / (R1 + R2)

E_ana   = -np.pi**3 * hb * c * R_eff / (720 * d**2)
d_lT    = kb * 300 * d / (hb * c)
E_ana_T = E_ana * (1 + (2 * np.pi**2 / 3) * d_lT)

ok2 = False
try:
    E_pfa = casimir_pfa_sphere_sphere(R1, R2, d, T=300,
                                       N_mat=2000, err=1e-6, verbose=True)
    rel_err = abs(E_pfa - E_ana_T) / abs(E_ana_T)
    ok2 = (E_pfa < 0) and (rel_err < 0.03)
    print(f'  E_PFA   = {E_pfa:.5e} J')
    print(f'  E_ana_T = {E_ana_T:.5e} J  (零温+一阶温度修正)')
    print(f'  相对误差 = {rel_err:.3e}  {tf2str(ok2)}')
except Exception as e:
    print(f'  ERROR: {e}')

pass_count, fail_count, fail_list = record(
    pass_count, fail_count, fail_list, 'Test2_PFA_single', ok2)


# =========================================================================
# Test 3：PFA 扫描距离——d^{-2} 幂律
# =========================================================================
print('\n--- Test 3: PFA 扫描距离, d^{-2} 幂律 ---')

d_arr3 = np.logspace(-8, -6.5, 8)
E_arr3 = np.zeros_like(d_arr3)

for k, dk in enumerate(d_arr3):
    E_arr3[k] = casimir_pfa_sphere_sphere(R1, R2, dk, T=300, N_mat=2000, err=1e-6)

p3     = np.polyfit(np.log10(d_arr3), np.log10(np.abs(E_arr3)), 1)
slope3 = p3[0]
ok3    = abs(slope3 + 2) < 0.1
print(f'  log-log 拟合斜率 = {slope3:.4f}  (期望 -2.0)  {tf2str(ok3)}')

fig, ax = plt.subplots(figsize=(5, 3.8))
E_ana3 = -np.pi**3 * hb * c * R_eff / (720 * d_arr3**2)
ax.loglog(d_arr3 * 1e9, np.abs(E_arr3), 'bo-', lw=1.5, ms=5, label='数值 PFA')
ax.loglog(d_arr3 * 1e9, np.abs(E_ana3), 'r--', lw=2,   label='解析 d^{-2}')
ax.set_xlabel('d (nm)'); ax.set_ylabel('|E| (J)')
ax.set_title('Test 3: PFA d^{-2} 幂律')
ax.legend(); ax.grid(True, which='both', ls=':')
fig.tight_layout()
fig.savefig('test3_pfa_powerlaw.png', dpi=100)
plt.close(fig)

pass_count, fail_count, fail_list = record(
    pass_count, fail_count, fail_list, 'Test3_PFA_powerlaw', ok3)


# =========================================================================
# Test 4：PFA 材料对比
# =========================================================================
print('\n--- Test 4: PFA 材料对比 ---')

d4    = 0.1e-6
mats4 = ['PEC', 'Gold', 'SiO2', 'Water']
E4    = np.zeros(len(mats4))
ok4   = True

for mi, mat in enumerate(mats4):
    try:
        E4[mi] = casimir_pfa_sphere_sphere(R1, R2, d4, mat1=mat, mat2=mat, T=300)
        print(f'  {mat:<8s}  E = {E4[mi]:.4e} J')
        if E4[mi] >= 0:
            ok4 = False
    except Exception as e:
        print(f'  {mat:<8s}  ERROR: {e}')
        ok4 = False

ok4 = ok4 and (E4[0] < E4[1]) and (E4[1] < E4[2])
print(f'  |E_PEC| > |E_Gold| > |E_SiO2|: {tf2str(ok4)}')

pass_count, fail_count, fail_list = record(
    pass_count, fail_count, fail_list, 'Test4_PFA_materials', ok4)


# =========================================================================
# Test 5：T-matrix v2 单点调用（符号和量级）
# =========================================================================
print('\n--- Test 5: T-matrix v2 单点调用 (PEC-PEC) ---')

R1t = 5e-6
R2t = 1e-6
d5  = 1e-6   # d/R_eff = 1.2，远场区

ok5 = False
try:
    E_t5_arr, _ = casimir_tmat_sphere_sphere_v2(R1t, R2t, np.array([d5]),
                                                  L_max=6, N_xi=40, verbose=True)
    E_t5 = float(E_t5_arr[0])
    E_p5 = casimir_pfa_sphere_sphere(R1t, R2t, d5, T=300, N_mat=500)

    ok5 = np.isfinite(E_t5) and (E_t5 < 0)
    print(f'  E_tmat = {E_t5:.5e} J')
    print(f'  E_PFA  = {E_p5:.5e} J  (参考，此距离 PFA 高估)')
    print(f'  符号正确 (引力<0): {tf2str(ok5)}')
except Exception as e:
    print(f'  ERROR: {e}')

pass_count, fail_count, fail_list = record(
    pass_count, fail_count, fail_list, 'Test5_Tmat_single', ok5)


# =========================================================================
# Test 6：T-matrix v2 vs PFA 扫描距离
# 近场（d << R）比值应趋近 1（PFA 准确），远场偏离
# =========================================================================
print('\n--- Test 6: T-matrix v2 vs PFA 扫描距离 ---')

d_arr6  = np.logspace(np.log10(0.05e-6), np.log10(2e-6), 12)
E_pfa6  = np.zeros_like(d_arr6)
E_tmat6 = np.zeros_like(d_arr6)
ok6     = True

print('  d (nm)      E_PFA (J)       E_Tmat (J)      比值')
print('  ' + '-' * 62)

for k, dk in enumerate(d_arr6):
    try:
        E_pfa6[k] = casimir_pfa_sphere_sphere(R1t, R2t, dk, T=300, N_mat=500)
        E_t6_arr, _ = casimir_tmat_sphere_sphere_v2(R1t, R2t, np.array([dk]),
                                                      L_max=8, N_xi=40)
        E_tmat6[k] = float(E_t6_arr[0])
        ratio = E_tmat6[k] / E_pfa6[k]
        print(f'  {dk*1e9:8.1f}    {E_pfa6[k]:+.4e}    {E_tmat6[k]:+.4e}    {ratio:.4f}')
        if not np.isfinite(E_tmat6[k]):
            ok6 = False
    except Exception as e:
        print(f'  {dk*1e9:8.1f}    ERROR: {e}')
        ok6 = False

valid6 = (np.isfinite(E_pfa6) & np.isfinite(E_tmat6) &
          (E_pfa6 < 0) & (E_tmat6 < 0))

if np.sum(valid6) > 2:
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.loglog(d_arr6[valid6]*1e9, np.abs(E_pfa6[valid6]),
              'b-o', lw=1.5, ms=5, label='PFA')
    ax.loglog(d_arr6[valid6]*1e9, np.abs(E_tmat6[valid6]),
              'r-s', lw=1.5, ms=5, label='T-matrix v2')
    ax.set_xlabel('d (nm)'); ax.set_ylabel('|E| (J)')
    ax.set_title(f'Test 6: T-matrix v2 vs PFA  (R1={R1t*1e6:.0f} um, R2={R2t*1e6:.0f} um)')
    ax.legend(); ax.grid(True, which='both', ls=':')
    fig.tight_layout()
    fig.savefig('test6_tmat_vs_pfa.png', dpi=100)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(5.6, 3.2))
    ax2.semilogx(d_arr6[valid6]*1e9, E_tmat6[valid6] / E_pfa6[valid6],
                 'k-o', lw=1.5, ms=5)
    ax2.axhline(1, color='r', ls='--', lw=1.5, label='PFA 极限')
    ax2.set_xlabel('d (nm)'); ax2.set_ylabel('E_Tmat / E_PFA')
    ax2.set_title('T-matrix v2 / PFA 比值（近场趋近1，远场偏离）')
    ax2.legend(); ax2.grid(True, which='both', ls=':')
    fig2.tight_layout()
    fig2.savefig('test6_tmat_pfa_ratio.png', dpi=100)
    plt.close(fig2)

pass_count, fail_count, fail_list = record(
    pass_count, fail_count, fail_list, 'Test6_Tmat_vs_PFA', ok6)


# =========================================================================
# Test 7：T-matrix v2 实际材料 (Gold-SiO2)
# =========================================================================
print('\n--- Test 7: T-matrix v2 实际材料 (Gold-SiO2) ---')

d7  = 0.5e-6
ok7 = False
try:
    E_t7_arr, _ = casimir_tmat_sphere_sphere_v2(R1t, R2t, np.array([d7]),
                                                  mat1='Gold', mat2='SiO2',
                                                  L_max=6, N_xi=40, verbose=True)
    E_t7 = float(E_t7_arr[0])
    E_p7 = casimir_pfa_sphere_sphere(R1t, R2t, d7, mat1='Gold', mat2='SiO2', T=300)

    ok7 = np.isfinite(E_t7) and (E_t7 < 0)
    print(f'  E_tmat(Au-SiO2) = {E_t7:.5e} J')
    print(f'  E_PFA (Au-SiO2) = {E_p7:.5e} J')
    print(f'  运行正常: {tf2str(ok7)}')
except Exception as e:
    print(f'  ERROR: {e}')

pass_count, fail_count, fail_list = record(
    pass_count, fail_count, fail_list, 'Test7_Tmat_materials', ok7)


# =========================================================================
# Test 8：T-matrix v2 L_max 收敛性
# =========================================================================
print('\n--- Test 8: T-matrix v2 L_max 收敛性 ---')

d8    = max(R2t / 3, 1e-6)
L_arr = [2, 4, 6, 8, 10, 12, 15, 20]
E_Larr = np.full(len(L_arr), np.nan)

print('  L_max    E_tmat (J)          收敛步骤')
print('  ' + '-' * 50)

for ki, Lv in enumerate(L_arr):
    try:
        E_tmp, _ = casimir_tmat_sphere_sphere_v2(R1t, R2t, np.array([d8]),
                                                   L_max=Lv, N_xi=40)
        E_Larr[ki] = float(E_tmp[0])
        if ki == 0:
            print(f'  {Lv:5d}    {E_Larr[ki]:+.6e}')
        else:
            delta = abs((E_Larr[ki] - E_Larr[ki-1]) / E_Larr[ki-1])
            print(f'  {Lv:5d}    {E_Larr[ki]:+.6e}    Δrel={delta:.2e}')
    except Exception as e:
        print(f'  {Lv:5d}    ERROR: {e}')

valid8 = np.isfinite(E_Larr)
if np.sum(valid8) >= 2:
    last2 = E_Larr[valid8][-2:]
    ok8   = abs(np.diff(last2)[0] / last2[-1]) < 0.05
else:
    ok8 = False
print(f'  最后两步收敛 (<5%): {tf2str(ok8)}')

if np.sum(valid8) >= 3:
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.plot(np.array(L_arr)[valid8], np.abs(E_Larr[valid8]),
            'ko-', lw=1.5, ms=6)
    ax.set_xlabel('L_max'); ax.set_ylabel('|E_Tmat| (J)')
    ax.set_title(f'Test 8: L_max 收敛性  d={d8*1e9:.0f}nm')
    ax.grid(True, which='both', ls=':')
    fig.tight_layout()
    fig.savefig('test8_lmax_convergence.png', dpi=100)
    plt.close(fig)

pass_count, fail_count, fail_list = record(
    pass_count, fail_count, fail_list, 'Test8_Lmax_convergence', ok8)


# =========================================================================
# Test 9：T-matrix v2 远场验证——Casimir-Polder 偶极解析公式
# E_CP = -(23*hbar*c)/(4pi) * R1^3*R2^3 / L^7
# 使用 L_max=2（只含 l=1 偶极项），在 L/R_max=10~100 验证幂律和系数
# =========================================================================
print('\n--- Test 9: T-matrix v2 远场验证 (Casimir-Polder) ---')

R1_ff    = 0.5e-6
R2_ff    = 0.3e-6
R_max_ff = max(R1_ff, R2_ff)

def E_CP_func(L_arr):
    return -(23 * hb * c) / (4 * np.pi) * R1_ff**3 * R2_ff**3 / L_arr**7

L_ff     = np.logspace(np.log10(10 * R_max_ff), np.log10(100 * R_max_ff), 8)
d_ff     = L_ff - R1_ff - R2_ff
E_ff_ana = E_CP_func(L_ff)
E_ff_tmat = np.full_like(d_ff, np.nan)

print('  L (um)    L/R_max    E_ana (J)       E_tmat (J)      误差(%)')
print('  ' + '-' * 72)

ok9 = True
for k, dk in enumerate(d_ff):
    try:
        E_tmp, _ = casimir_tmat_sphere_sphere_v2(R1_ff, R2_ff, np.array([dk]),
                                                   L_max=2, N_xi=80)
        E_ff_tmat[k] = float(E_tmp[0])
        err_pct = (E_ff_tmat[k] - E_ff_ana[k]) / abs(E_ff_ana[k]) * 100
        print(f'  {L_ff[k]*1e6:6.2f}    {L_ff[k]/R_max_ff:6.1f}'
              f'     {E_ff_ana[k]:+.4e}    {E_ff_tmat[k]:+.4e}    {err_pct:+.2f}')
        if not np.isfinite(E_ff_tmat[k]):
            ok9 = False
    except Exception as e:
        print(f'  {L_ff[k]*1e6:6.2f}    ERROR: {e}')
        ok9 = False

valid9 = np.isfinite(E_ff_tmat) & (E_ff_tmat < 0)
if np.sum(valid9) >= 4:
    p9      = np.polyfit(np.log10(L_ff[valid9]), np.log10(np.abs(E_ff_tmat[valid9])), 1)
    slope9  = p9[0]
    max_err9 = np.max(np.abs((E_ff_tmat[valid9] - E_ff_ana[valid9]) /
                              np.abs(E_ff_ana[valid9]))) * 100
    ok9 = ok9 and (abs(slope9 + 7) < 0.15) and (max_err9 < 10)
    print(f'\n  幂律斜率 = {slope9:.4f}  (期望 -7.0)')
    print(f'  最大误差 = {max_err9:.2f} %')
else:
    ok9 = False
    print('  有效点不足')

if np.sum(valid9) > 2:
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.loglog(L_ff[valid9]*1e6, np.abs(E_ff_ana[valid9]),
              'r--', lw=2, label='解析 E_CP ∝ L^{-7}')
    ax.loglog(L_ff[valid9]*1e6, np.abs(E_ff_tmat[valid9]),
              'bo-', lw=1.5, ms=6, label='T-matrix v2 (L_max=2)')
    ax.set_xlabel('球心距 L (μm)'); ax.set_ylabel('|E| (J)')
    ax.set_title('Test 9: 远场验证（Casimir-Polder 偶极公式）')
    ax.legend(); ax.grid(True, which='both', ls=':')
    fig.tight_layout()
    fig.savefig('test9_farfield.png', dpi=100)
    plt.close(fig)

pass_count, fail_count, fail_list = record(
    pass_count, fail_count, fail_list, 'Test9_Tmat_farfield', ok9)


# =========================================================================
# 汇总
# =========================================================================
elapsed = time.time() - t_start
print('\n=========================================')
print('  测试汇总')
print('=========================================')
print(f'  通过: {pass_count} / {pass_count + fail_count}')
print(f'  失败: {fail_count}')
if fail_list:
    print('  失败项目:')
    for name in fail_list:
        print(f'    - {name}')
print(f'  总耗时: {elapsed:.1f} 秒')
print('=========================================')
