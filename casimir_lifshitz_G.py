"""
casimir_lifshitz_G.py  平板-平板单位面积 Casimir 自由能（Lifshitz 公式）

公式（虚频 Matsubara 求和）：
  G = (kT/2pi) * sum'_n int_0^inf dk k *
      [ln(1-r1TM*r2TM*e^{-2rq}) + ln(1-r1TE*r2TE*e^{-2rq})]
  sum' 表示 n=0 项权重 1/2（梯形法则）
  q  = sqrt(k^2 + xi_n^2/c^2)       （真空法向波矢）
  q1 = sqrt(k^2 + eps1*xi_n^2/c^2)  （介质1法向波矢）
  Fresnel TM: r_j = (eps_j*q - q_j)/(eps_j*q + q_j)
  Fresnel TE: r_j = (q - q_j)/(q + q_j)

数值技巧：
  k 积分在 Waypoints = [xi/c, 1/r, 5/r] 处分段，覆盖色散截断和指数截断
"""

import numpy as np
from scipy.integrate import quad


def casimir_lifshitz_G(r, T, eps1, eps2,
                       N_mat=2000, err=1e-6, k_rtol=1e-6,
                       c=299792458,
                       hb=1.054571817e-34,
                       kb=1.380649e-23):
    """
    平板-平板单位面积 Casimir 自由能（Lifshitz 公式）

    参数
    ----
    r      : float
        板间距 [m]
    T      : float
        温度 [K]
    eps1   : callable
        材料1介电函数 eps1(xi_array) -> numpy.ndarray
    eps2   : callable
        材料2介电函数 eps2(xi_array) -> numpy.ndarray
    N_mat  : int
        松原频率截断数（默认 2000）
    err    : float
        松原求和收敛判据（默认 1e-6）
    k_rtol : float
        k 积分相对误差（默认 1e-6）
    c      : float
        光速 [m/s]
    hb     : float
        约化 Planck 常数 [J·s]
    kb     : float
        Boltzmann 常数 [J/K]

    返回
    ----
    G : float
        单位面积 Casimir 自由能 [J/m^2]（负值为引力）
    """
    # 松原频率 xi_n = 2*pi*kT/hbar * n
    n    = np.arange(N_mat + 1)
    xi_n = 2.0 * np.pi * kb * T * n / hb  # shape (N_mat+1,)

    ep1 = np.atleast_1d(eps1(xi_n))
    ep2 = np.atleast_1d(eps2(xi_n))

    y    = np.zeros(N_mat + 1)
    prev = 0.0

    for i in range(N_mat + 1):
        xi = xi_n[i]
        e1 = float(ep1[i])
        e2 = float(ep2[i])

        # 法向波矢（真空和介质中）
        def q0(k, _xi=xi):
            return np.sqrt(k**2 + _xi**2 / c**2)

        def q1(k, _xi=xi, _e1=e1):
            return np.sqrt(k**2 + _e1 * _xi**2 / c**2)

        def q2(k, _xi=xi, _e2=e2):
            return np.sqrt(k**2 + _e2 * _xi**2 / c**2)

        # Fresnel 反射系数（真空|材料j 界面）
        def r1TM(k, _xi=xi, _e1=e1):
            _q0 = q0(k, _xi); _q1 = q1(k, _xi, _e1)
            return (_e1 * _q0 - _q1) / (_e1 * _q0 + _q1)

        def r1TE(k, _xi=xi, _e1=e1):
            _q0 = q0(k, _xi); _q1 = q1(k, _xi, _e1)
            return (_q0 - _q1) / (_q0 + _q1)

        def r2TM(k, _xi=xi, _e2=e2):
            _q0 = q0(k, _xi); _q2 = q2(k, _xi, _e2)
            return (_e2 * _q0 - _q2) / (_e2 * _q0 + _q2)

        def r2TE(k, _xi=xi, _e2=e2):
            _q0 = q0(k, _xi); _q2 = q2(k, _xi, _e2)
            return (_q0 - _q2) / (_q0 + _q2)

        def ex(k, _xi=xi):
            return np.exp(-2.0 * r * q0(k, _xi))

        def integrand(k, _xi=xi, _e1=e1, _e2=e2):
            _ex = ex(k, _xi)
            return k * (np.log(1.0 - r1TM(k, _xi, _e1) * r2TM(k, _xi, _e2) * _ex) +
                        np.log(1.0 - r1TE(k, _xi, _e1) * r2TE(k, _xi, _e2) * _ex))

        # Waypoints：色散截断 xi/c 和指数截断 1/r, 5/r
        if xi > 0:
            wp_pts = sorted([xi / c, 1.0 / r, 5.0 / r])
        else:
            wp_pts = [1.0 / r, 5.0 / r]

        # 分段积分（scipy.quad 不支持带 points 的无穷上限，手动分段）
        segments = [0.0] + wp_pts
        result = 0.0
        for j in range(len(segments) - 1):
            val, _ = quad(integrand, segments[j], segments[j + 1],
                          limit=100, epsrel=k_rtol, epsabs=0)
            result += val
        # 最后一段到无穷
        val, _ = quad(integrand, segments[-1], np.inf,
                      limit=100, epsrel=k_rtol, epsabs=0)
        result += val
        y[i] = result

        # 松原收敛检测（从第3项开始，对应 MATLAB i>2 即 1-indexed i=3,4,...）
        if i > 1:   # 0-indexed: i=2 对应 MATLAB i=3
            cur = float(np.sum(y))
            if abs(cur - prev) / (abs(prev) + 1e-300) < err:
                break
            prev = cur
        else:
            prev = float(np.sum(y))

    # 梯形求和：n=0 项权重 1/2
    G = (float(np.sum(y)) - 0.5 * float(y[0])) * kb * T / (2.0 * np.pi)
    return G
