"""
casimir_pfa_sphere_sphere.py  双球 Casimir 能量（PFA / Derjaguin 近似）

用法：
    E = casimir_pfa_sphere_sphere(R1, R2, d)
    E = casimir_pfa_sphere_sphere(R1, R2, d, mat1='Gold', mat2='SiO2')
    E = casimir_pfa_sphere_sphere(R1, R2, d, T=300, N_mat=2000)

物理公式：
    E = 2*pi*R_eff * int_{d}^{inf} G(r) dr
    R_eff = R1*R2/(R1+R2)
    G(r) 为平板-平板 Lifshitz 自由能密度 [J/m^2]

外层积分做对数变量替换 r = d*exp(t)，消除下限奇异性：
    E = 2*pi*R_eff * int_{0}^{ln(200)} G(d*e^t)*d*e^t dt

注意：
    - 力可由 F = -dE/dd 数值微分得到，或直接用 F = -2*pi*R_eff*G(d)
    - Gold/Silver 的 n=0 松原项在 xi->0 时取 PEC 极限（eps->inf）

参考文献：
    Derjaguin (1934); Lifshitz (1956);
    Parsegian, "Van der Waals Forces" (2006) [材料参数]
    Emig et al., PRL 99, 170403 (2007) [验证]
"""

import numpy as np
from scipy.integrate import quad

from casimir_eps import casimir_eps
from casimir_lifshitz_G import casimir_lifshitz_G


def casimir_pfa_sphere_sphere(R1, R2, d,
                               mat1='PEC', mat2='PEC',
                               eps1=None, eps2=None,
                               T=300,
                               N_mat=2000,
                               err=1e-6,
                               k_rtol=1e-6,
                               r_rtol=1e-4,
                               verbose=False):
    """
    双球 Casimir 能量（PFA / Derjaguin 近似）

    参数
    ----
    R1, R2   : float
        球1、球2半径 [m]
    d        : float
        表面间距 [m]（需满足 d << min(R1,R2)，PFA 条件）
    mat1, mat2 : str
        材料字符串（默认 'PEC'）
        可选：'PEC' | 'SiO2' | 'Gold' | 'Silver' | 'PS' | 'PTFE' | 'Si' | 'Water' | 'custom'
    eps1, eps2 : callable, optional
        自定义介电函数句柄（仅 mat='custom' 时使用）
    T        : float
        温度 [K]（默认 300）
    N_mat    : int
        松原频率截断数（默认 2000）
    err      : float
        松原求和收敛判据（默认 1e-6）
    k_rtol   : float
        k 积分相对误差（默认 1e-6）
    r_rtol   : float
        外层 r 积分相对误差（默认 1e-4）
    verbose  : bool
        是否打印信息（默认 False）

    返回
    ----
    E : float
        PFA Casimir 能量 [J]（负值为引力）
    """
    # 物理常数
    c  = 299792458
    hb = 1.054571817e-34
    ev = 1.6021766208e-19
    kb = 1.380649e-23

    # 介电函数
    if mat1.lower() == 'custom':
        if eps1 is None:
            raise ValueError('mat1=custom 时必须提供 eps1 句柄')
        ef1 = eps1
    else:
        ef1 = casimir_eps(mat1)

    if mat2.lower() == 'custom':
        if eps2 is None:
            raise ValueError('mat2=custom 时必须提供 eps2 句柄')
        ef2 = eps2
    else:
        ef2 = casimir_eps(mat2)

    # Derjaguin 等效半径
    R_eff = R1 * R2 / (R1 + R2)

    if verbose:
        print('--- casimir_pfa_sphere_sphere ---')
        print(f'  R1={R1*1e6:.3g} um, mat1={mat1}')
        print(f'  R2={R2*1e6:.3g} um, mat2={mat2}')
        print(f'  R_eff={R_eff*1e6:.3g} um')
        print(f'  d={d*1e9:.3g} nm, T={T:.1f} K')

    # PFA 能量积分
    # 变量替换 r = d*exp(t)，t in [0, t_max=ln(200)]
    # int_{d}^{inf} G(r) dr = int_{0}^{ln(200)} G(d*e^t) * d*e^t dt
    t_max = np.log(200.0)

    def integrand_t(t,
                    _d=d, _T=T, _ef1=ef1, _ef2=ef2,
                    _N_mat=N_mat, _err=err, _k_rtol=k_rtol,
                    _c=c, _hb=hb, _kb=kb):
        r = _d * np.exp(t)
        G = casimir_lifshitz_G(r, _T, _ef1, _ef2,
                               _N_mat, _err, _k_rtol, _c, _hb, _kb)
        return G * _d * np.exp(t)

    val, _ = quad(integrand_t, 0.0, t_max,
                  limit=100, epsrel=r_rtol, epsabs=0)
    E = 2.0 * np.pi * R_eff * val

    if verbose:
        G0 = casimir_lifshitz_G(d, T, ef1, ef2, N_mat, err, k_rtol, c, hb, kb)
        print(f'  G(d) = {G0:.4e} J/m^2')
        print(f'  F    = {-2*np.pi*R_eff*G0:.4e} N')
        print(f'  E    = {E:.4e} J = {E/ev:.4e} eV')

    return E
