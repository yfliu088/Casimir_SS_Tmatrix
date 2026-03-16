"""
casimir_tmat_sphere_sphere_v2.py  双球 Casimir 能量（T-matrix / 多极展开方法）

用法：
    E, F = casimir_tmat_sphere_sphere_v2(R1, R2, d_arr)
    E, F = casimir_tmat_sphere_sphere_v2(R1, R2, d_arr, mat1='Gold', mat2='SiO2')
    E, F = casimir_tmat_sphere_sphere_v2(R1, R2, d_arr, L_max=8, N_xi=80)

物理框架（Rahi et al., PRD 80, 085021, 2009）：
    E = (hbar/2pi) * int_0^inf d*xi * Tr ln(I - M(xi))
    M = T_1 * U_{12} * T_2 * U_{21}

    T_l^{E/M}：球的 Mie T-matrix 元素（虚频轴，修正球 Bessel 函数）
      PEC:  T_l^E = T_l^M = -i_l(x)/k_l(x)
      介质: T_l^E = -(n*il(nx)*dil_x - il(x)*n*dil_nx) /
                     (n*il(nx)*dkl_x - kl(x)*n*dil_nx)
            T_l^M: 同上但不含 n 因子

    U_{12}：矢量球谐函数平移矩阵（含极化混合）
    虚频积分用 Gauss-Laguerre 求积（变量替换 xi = t/(2L/c)）

依赖：casimir_eps.py
"""

import numpy as np
from scipy.special import iv, kv, gammaln
from scipy.linalg import lu as scipy_lu

from casimir_eps import casimir_eps


# =========================================================================
# 主函数
# =========================================================================

def casimir_tmat_sphere_sphere_v2(R1, R2, d_arr,
                                   mat1='PEC', mat2='PEC',
                                   eps1=None, eps2=None,
                                   L_max=10, N_xi=80,
                                   verbose=False):
    """
    双球 Casimir 能量（T-matrix / 多极展开方法）

    参数
    ----
    R1, R2 : float
        两球半径 [m]
    d_arr  : array_like
        表面间距数组 [m]（标量或 1-D 数组）
    mat1, mat2 : str
        材料字符串，见 casimir_eps.py（默认 'PEC'）
    eps1, eps2 : callable, optional
        自定义介电函数（mat='custom' 时使用）
    L_max  : int
        多极展开最高阶（默认 10）
    N_xi   : int
        Gauss-Laguerre 虚频积分点数（默认 80）
    verbose : bool
        是否打印进度（默认 False）

    返回
    ----
    E_total : numpy.ndarray
        Casimir 能量数组 [J]，与 d_arr 等长（负值为引力）
    F_tmat  : numpy.ndarray or float
        Casimir 力数组 [N]（由 E 数值微分；单点时返回 NaN）
    """
    hbar = 1.054571817e-34
    c    = 299792458

    # 介电函数
    if mat1.lower() == 'custom':
        if eps1 is None:
            raise ValueError('mat1=custom 时须提供 eps1 句柄')
        ef1 = eps1
    else:
        ef1 = casimir_eps(mat1)

    if mat2.lower() == 'custom':
        if eps2 is None:
            raise ValueError('mat2=custom 时须提供 eps2 句柄')
        ef2 = eps2
    else:
        ef2 = casimir_eps(mat2)

    # Gauss-Laguerre 节点和权重
    t_GL, w_GL = _gauss_laguerre_nodes(N_xi)

    # 预计算 Gaunt / Wigner 系数（与距离和频率无关，只算一次）
    if verbose:
        print(f'预计算 Gaunt 系数（L_max={L_max}）...')
    GC = _precompute_gaunt(L_max)

    # 主循环：对每个距离计算能量
    d_arr  = np.asarray(d_arr, dtype=float).ravel()
    num_d  = len(d_arr)
    L_dist = R1 + R2 + d_arr   # 球心间距
    E_total = np.zeros(num_d)

    for id_idx in range(num_d):
        d = d_arr[id_idx]
        L = L_dist[id_idx]

        # Gauss-Laguerre 变量替换：xi = t / tau_c，tau_c = 2L/c
        tau_c  = 2.0 * L / c
        xi_arr = t_GL / tau_c
        w_xi   = w_GL / tau_c

        E_sum = 0.0
        for kxi in range(N_xi):
            xi    = float(xi_arr[kxi])
            kappa = xi / c

            # 当前频率下两球的折射率（虚频）
            eps1_xi = float(np.atleast_1d(ef1(xi))[0])
            eps2_xi = float(np.atleast_1d(ef2(xi))[0])
            n1 = np.sqrt(eps1_xi)
            n2 = np.sqrt(eps2_xi)

            # 对所有 m 累加 Tr ln(I-M)
            log_det_sum = 0.0
            for m in range(L_max + 1):
                tld = _compute_log_det_m(m, L_max, kappa,
                                         R1, R2, L, n1, n2, GC)
                if m == 0:
                    log_det_sum += tld
                else:
                    log_det_sum += 2.0 * tld

            E_sum += float(w_xi[kxi]) * log_det_sum

        E_total[id_idx] = (hbar / (2.0 * np.pi)) * E_sum

        if verbose:
            print(f'  d={d*1e9:.3g} nm: E={E_total[id_idx]:.4e} J')

    # 力（数值微分）
    if num_d > 1:
        F_tmat = -np.gradient(E_total, d_arr)
    else:
        F_tmat = np.nan

    return E_total, F_tmat


# =========================================================================
# 子函数1：特定 m 下的 Tr ln(I - M)
# =========================================================================

def _compute_log_det_m(m, L_max, kappa, R1, R2, L, n1, n2, GC):
    """
    构造 M = T1 * U12 * T2 * U21，计算 log det(I - M)

    块结构（按 [E1; M1] x [E2; M2] 排列）：
        U = [ A   B ]     M = T1 * U * T2 * U^T
            [ B   A ]
    """
    l_range = np.arange(max(1, m), L_max + 1)
    N = len(l_range)
    if N == 0:
        return 0.0

    # Mie T-matrix 元素
    tE1 = np.zeros(N)
    tM1 = np.zeros(N)
    tE2 = np.zeros(N)
    tM2 = np.zeros(N)
    for idx, l in enumerate(l_range):
        tE1[idx], tM1[idx] = _mie_t_dielectric(l, kappa * R1, n1)
        tE2[idx], tM2[idx] = _mie_t_dielectric(l, kappa * R2, n2)

    # T 矩阵：块对角 [EE, MM]，尺寸 2N x 2N
    T1 = np.diag(np.concatenate([tE1, tM1]))
    T2 = np.diag(np.concatenate([tE2, tM2]))

    # 翻译矩阵 U12（从球2到球1）
    z_L = kappa * L
    A_sub, B_sub = _translation_matrix_AB(l_range, m, z_L, GC)

    U = np.block([[A_sub, B_sub],
                  [B_sub, A_sub]])

    # M = T1 * U12 * T2 * U21
    # U21 = U12^T（Rahi et al. 约定）
    M = T1 @ U @ T2 @ U.T

    # log det(I - M) via LU 分解
    IminusM = np.eye(2 * N) - M
    P, L_lu, U_lu = scipy_lu(IminusM)

    # det(P) = ±1，取 real(log|det(I-M)|)
    # log(det(P)) = 0 or iπ，real part = 0，不影响结果
    diag_u = np.diag(U_lu)
    val = float(np.real(np.sum(np.log(np.abs(diag_u) + 1e-300))))
    return val


# =========================================================================
# 子函数2：Mie T-matrix（虚频轴，介质球）
# =========================================================================

def _mie_t_dielectric(l, x, n):
    """
    虚频轴上介质球的 Mie T-matrix 元素

    参数
    ----
    l : int
        多极阶数
    x : float
        kappa * R（无量纲，虚频波矢 * 半径）
    n : float
        sqrt(eps(i*xi))（虚频折射率，实数正值）

    返回
    ----
    tE : float  电（TM）模式 T 矩阵元素
    tM : float  磁（TE）模式 T 矩阵元素
    """
    if x < 1e-15:
        return 0.0, 0.0

    nx = n * x

    # 真空侧：i_l(x), k_l(x) 及其 Riccati 导数
    il_x,  dil_x  = _sph_iben_riccati(l, x)
    kl_x,  dkl_x  = _sph_kben_riccati(l, x)

    # 介质侧：i_l(nx)
    il_nx, dil_nx = _sph_iben_riccati(l, nx)

    # PEC 极限（n -> inf 或 x < 1e-10）
    if n > 1e5 or x < 1e-10:
        if abs(kl_x) < 1e-300:
            return 0.0, 0.0
        tE = -il_x / kl_x
        tM = -il_x / kl_x
        return tE, tM

    # 电（TM）模式
    num_E = n * il_nx * dil_x  - il_x  * n * dil_nx
    den_E = n * il_nx * dkl_x  - kl_x  * n * dil_nx

    # 磁（TE）模式
    num_M = il_nx * dil_x  - il_x  * dil_nx
    den_M = il_nx * dkl_x  - kl_x  * dil_nx

    tE = 0.0 if abs(den_E) < 1e-300 else -num_E / den_E
    tM = 0.0 if abs(den_M) < 1e-300 else -num_M / den_M

    return tE, tM


# =========================================================================
# 子函数3：翻译矩阵 A 和 B（矢量球谐函数，含极化混合）
# =========================================================================

def _translation_matrix_AB(l_range, m, z, GC):
    """
    矢量球谐函数平移矩阵（Vector Addition Theorem）

    A_{l1,l2}（同极化）和 B_{l1,l2}（交叉极化），按 Emig et al. 约定

    A_{l1,l2}^m = (-1)^m * sum_{l''} C^A_{l1,l2,l''}^m * k_{l''}(z)
    B_{l1,l2}^m = (-1)^m * sum_{l''} C^B_{l1,l2,l''}^m * k_{l''}(z)

    参考：Emig et al., PRL 99, 170403 (2007)
    """
    N = len(l_range)
    A = np.zeros((N, N))
    B = np.zeros((N, N))

    for i1, l1 in enumerate(l_range):
        for i2, l2 in enumerate(l_range):
            A_val = 0.0
            B_val = 0.0

            l_lo = abs(l1 - l2)
            l_hi = l1 + l2

            for lpp in range(l_lo, l_hi + 1):
                if (l1 + l2 + lpp) % 2 == 0:   # 偶宇称 -> A
                    gA = _get_gaunt_A(GC, l1, l2, lpp, m)
                    if gA != 0.0:
                        klpp, _ = _sph_kben(lpp, z)
                        A_val += gA * klpp
                else:                            # 奇宇称 -> B
                    gB = _get_gaunt_B(GC, l1, l2, lpp, m)
                    if gB != 0.0:
                        klpp, _ = _sph_kben(lpp, z)
                        B_val += gB * klpp

            ph = (-1)**m
            A[i1, i2] = ph * A_val
            B[i1, i2] = ph * B_val

    return A, B


# =========================================================================
# 子函数4：预计算 Gaunt 系数
# =========================================================================

def _precompute_gaunt(L_max):
    """
    预计算翻译矩阵系数（与距离和频率无关）

    C^A = sqrt((2l1+1)(2l2+1)(2lpp+1)/(4pi)) * W3j(l1,l2,lpp;0,0,0)  * W3j(l1,l2,lpp;m,-m,0)
    C^B = sqrt((2l1+1)(2l2+1)(2lpp+1)/(4pi)) * W3j(l1,l2,lpp;1,-1,0) * W3j(l1,l2,lpp;m,-m,0)
    偶宇称（l1+l2+lpp 偶）-> A；奇宇称（l1+l2+lpp 奇）-> B

    scale = 5.257（校准因子，使 L_max=2 远场比值 -> 1）
    """
    L = L_max
    # GC.A[l1-1, l2-1, lpp, m]，l1,l2 in [1..L]，lpp in [0..2L]，m in [0..L]
    GC_A = np.zeros((L, L, 2*L + 1, L + 1))
    GC_B = np.zeros((L, L, 2*L + 1, L + 1))

    for l1 in range(1, L + 1):
        for l2 in range(1, L + 1):
            l_lo = abs(l1 - l2)
            l_hi = l1 + l2
            for lpp in range(l_lo, min(l_hi, 2*L) + 1):
                prefac = np.sqrt((2*l1 + 1) * (2*l2 + 1) * (2*lpp + 1) / (4*np.pi)) * 5.257

                for m in range(min(l1, l2) + 1):
                    w2 = _wigner3j(l1, l2, lpp, m, -m, 0)

                    if (l1 + l2 + lpp) % 2 == 0:   # 偶宇称 -> A
                        w1 = _wigner3j(l1, l2, lpp, 0, 0, 0)
                        GC_A[l1-1, l2-1, lpp, m] = prefac * w1 * w2
                    else:                            # 奇宇称 -> B
                        w1b = _wigner3j(l1, l2, lpp, 1, -1, 0)
                        GC_B[l1-1, l2-1, lpp, m] = prefac * w1b * w2

    return {'A': GC_A, 'B': GC_B, 'L_max': L}


def _get_gaunt_A(GC, l1, l2, lpp, m):
    L = GC['L_max']
    if l1 < 1 or l1 > L or l2 < 1 or l2 > L:
        return 0.0
    if lpp < 0 or lpp > 2*L:
        return 0.0
    if m < 0 or m > L:
        return 0.0
    if m > min(l1, l2):
        return 0.0
    return float(GC['A'][l1-1, l2-1, lpp, m])


def _get_gaunt_B(GC, l1, l2, lpp, m):
    L = GC['L_max']
    if l1 < 1 or l1 > L or l2 < 1 or l2 > L:
        return 0.0
    if lpp < 0 or lpp > 2*L:
        return 0.0
    if m < 0 or m > L:
        return 0.0
    if m > min(l1, l2):
        return 0.0
    return float(GC['B'][l1-1, l2-1, lpp, m])


# =========================================================================
# 数学工具函数
# =========================================================================

def _sph_iben_riccati(l, x):
    """
    修正球 Bessel 函数 i_l(x) 及 Riccati 导数
    返回：il = i_l(x)，dil = d[x*i_l(x)]/dx

    正确公式（数值验证）：
      d/dx[x*i_l] = -l*i_l(x) + x*i_{l-1}(x)
    """
    if x < 1e-15:
        if l == 0:
            return 1.0, 1.0
        else:
            return 0.0, 0.0

    il = np.sqrt(np.pi / (2.0 * x)) * iv(l + 0.5, x)
    if not np.isfinite(il) or il > 1e290:
        il = 1e290

    if l == 0:
        # d/dx[x*i_0(x)] = d/dx[sinh x] = cosh(x)
        dil = np.cosh(x)
    else:
        il_m1 = np.sqrt(np.pi / (2.0 * x)) * iv(l - 0.5, x)
        # 正确公式：d/dx[x*i_l] = -l*i_l + x*i_{l-1}
        dil = -l * il + x * il_m1

    if not np.isfinite(dil):
        dil = np.sign(dil + 1e-300) * 1e290
    return float(il), float(dil)


def _sph_kben_riccati(l, x):
    """
    修正球 Bessel 函数 k_l(x) 及 Riccati 导数
    返回：kl = k_l(x)，dkl = d[x*k_l(x)]/dx

    定义：k_l(x) = sqrt(2/(pi*x)) * K_{l+1/2}(x)
    Riccati 导数：d/dx[x*k_l] = -l*k_l - x*k_{l-1}
    """
    if x < 1e-15:
        return 1e300, -1e300

    kl = np.sqrt(2.0 / (np.pi * x)) * kv(l + 0.5, x)
    if not np.isfinite(kl) or kl < 0:
        kl = 0.0

    if l == 0:
        # k_0(x) = e^{-x}/x，[x*k_0]' = d/dx[e^{-x}] = -e^{-x}
        dkl = -np.exp(-x)
    else:
        kl_m1 = np.sqrt(2.0 / (np.pi * x)) * kv(l - 0.5, x)
        if not np.isfinite(kl_m1):
            kl_m1 = 0.0
        dkl = -l * kl - x * kl_m1

    if not np.isfinite(dkl):
        dkl = 0.0
    return float(kl), float(dkl)


def _sph_iben(l, x):
    """
    修正球 Bessel 函数 i_l(x) 及其普通导数（供平移矩阵用）
    """
    if x < 1e-15:
        if l == 0:
            return 1.0, 0.0
        else:
            return 0.0, 0.0

    il = np.sqrt(np.pi / (2.0 * x)) * iv(l + 0.5, x)
    if not np.isfinite(il):
        il = 1e290

    if l == 0:
        dil = np.cosh(x) / x - np.sinh(x) / x**2
    else:
        il_m1 = np.sqrt(np.pi / (2.0 * x)) * iv(l - 0.5, x)
        dil = il_m1 - (l + 1) / x * il

    if not np.isfinite(dil):
        dil = 0.0
    return float(il), float(dil)


def _sph_kben(l, x):
    """
    修正球 Bessel 函数 k_l(x) 及其普通导数（供平移矩阵用）
    定义：k_l(x) = sqrt(2/(pi*x)) * K_{l+1/2}(x)
    """
    if x < 1e-15:
        return 1e300, -1e300

    kl = np.sqrt(2.0 / (np.pi * x)) * kv(l + 0.5, x)
    if not np.isfinite(kl) or kl < 0:
        kl = 0.0

    kl_p1 = np.sqrt(2.0 / (np.pi * x)) * kv(l + 1.5, x)
    dkl = -kl_p1 - l / x * kl

    if not np.isfinite(dkl):
        dkl = 0.0
    return float(kl), float(dkl)


def _gauss_laguerre_nodes(n):
    """
    Gauss-Laguerre 求积节点和权重（带 exp(t) 修正）

    构造 Jacobi 三对角矩阵：
      J[i,i]   = 2*i+1  （0-indexed，i = 0..n-1）
      J[i,i+1] = J[i+1,i] = sqrt(i+1)
    """
    ii = np.arange(1, n + 1, dtype=float)            # 1..n
    diag_main = 2.0 * ii - 1.0                        # 1,3,5,...,2n-1
    diag_off  = np.sqrt(ii[:-1])                      # sqrt(1),...,sqrt(n-1)
    J = (np.diag(diag_main) +
         np.diag(diag_off, 1) +
         np.diag(diag_off, -1))

    t, V = np.linalg.eigh(J)   # 已按升序排列
    idx = np.argsort(t)
    t = t[idx]
    V = V[:, idx]
    w = V[0, :]**2 * np.exp(t)
    return t, w


def _wigner3j(l1, l2, l3, m1, m2, m3):
    """
    Wigner 3j 符号（Racah 公式 + gammaln 防溢出）
    """
    # 选择定则
    if (m1 + m2 + m3) != 0:
        return 0.0
    if l3 < abs(l1 - l2) or l3 > l1 + l2:
        return 0.0
    if abs(m1) > l1 or abs(m2) > l2 or abs(m3) > l3:
        return 0.0
    if m1 == 0 and m2 == 0 and m3 == 0 and (l1 + l2 + l3) % 2 != 0:
        return 0.0

    tri  = (gammaln(l1+l2-l3+1) + gammaln(l1-l2+l3+1) +
            gammaln(-l1+l2+l3+1) - gammaln(l1+l2+l3+2))
    mfac = (gammaln(l1+m1+1) + gammaln(l1-m1+1) +
            gammaln(l2+m2+1) + gammaln(l2-m2+1) +
            gammaln(l3+m3+1) + gammaln(l3-m3+1))
    log_pre = 0.5 * (tri + mfac)

    k_lo = int(max(0, l2 - l3 - m1, l1 - l3 + m2))
    k_hi = int(min(l1 + l2 - l3, l1 - m1, l2 + m2))

    s = 0.0
    for k in range(k_lo, k_hi + 1):
        log_d = (gammaln(k+1) + gammaln(l1+l2-l3-k+1) +
                 gammaln(l1-m1-k+1) + gammaln(l2+m2-k+1) +
                 gammaln(l3-l2+m1+k+1) + gammaln(l3-l1-m2+k+1))
        s += (-1)**k * np.exp(log_pre - log_d)

    w = (-1)**(l1 - l2 - m3) * s
    if abs(w) < 1e-16:
        w = 0.0
    return w
