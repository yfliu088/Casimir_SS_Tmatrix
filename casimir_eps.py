"""
casimir_eps.py  虚频轴介电函数 eps(i*xi) 的工厂函数

用法：
    f = casimir_eps('Gold')
    f = casimir_eps('custom', handle=lambda xi: ...)

输入：
    material - 材料名称字符串（不区分大小写）
    handle   - 自定义介电函数（仅 material='custom' 时使用）

输出：
    f - 可调用对象 f(xi_array)，xi 单位 [rad/s]，返回正实数 numpy 数组
        虚频轴上 eps(i*xi) 恒为实数且 >= 1（物理要求）

-----------------------------------------------------------------------
支持材料：

  'PEC'    理想导体，eps -> +inf，用 1e12 近似

  'Gold'   金，Drude 模型
             eps = 1 + wp^2/(xi^2 + gamma*xi)
             wp = 1.37e16 rad/s，gamma = 5.32e13 rad/s
             xi=0 时取 PEC 极限（eps=1e12）
             参考：Lambrecht & Reynaud, EPJD 8 (2000) 43

  'Silver' 银，Drude 模型
             wp = 1.39e16 rad/s，gamma = 2.73e13 rad/s
             参考：Johnson & Christy, PRB 6 (1972) 4370

  'SiO2'   熔融石英，Lorentz 双振子拟合（虚频轴）
             IR振子: C=1.098, omega=8.35e13 rad/s
             UV振子: C=1.696, omega=2.03e16 rad/s
             参考：Parsegian, "Van der Waals Forces" (2006) Table A.4

  'Si'     本征硅，单振子 + 高频介电常数
             eps_inf=11.87，C=0.864，omega=6.6e15 rad/s
             参考：Parsegian (2006)

  'PS'     聚苯乙烯，双振子（IR + UV）
             参考：Parsegian (2006) Table A.5

  'PTFE'   聚四氟乙烯（特氟龙），双振子（IR + UV）
             参考：Parsegian (2006) Table A.5

  'Water'  水，六振子 Lorentz 模型
             参考：Parsegian (2006) Table A.3

  'custom' 用户自定义，须额外传入 handle 参数：
             f = casimir_eps('custom', handle=lambda xi: your_func(xi))

-----------------------------------------------------------------------
所有 Lorentz 振子形式：
  eps(i*xi) = eps_inf + sum_j  C_j * omega_j^2 / (omega_j^2 + xi^2)
Drude 形式：
  eps(i*xi) = 1 + wp^2 / (xi^2 + gamma*xi)   （xi > 0）
  eps(0)    = +inf  ->  取 1e12
-----------------------------------------------------------------------
"""

import numpy as np


def casimir_eps(material, handle=None):
    """
    返回虚频轴介电函数 eps(i*xi) 的可调用对象。

    参数
    ----
    material : str
        材料名称（不区分大小写）：
        'PEC' | 'Gold' | 'Silver' | 'SiO2' | 'Si' | 'PS' | 'PTFE' | 'Water' | 'custom'
    handle : callable, optional
        自定义介电函数，仅 material='custom' 时使用。
        签名：handle(xi_array) -> numpy.ndarray（与 xi_array 等长）

    返回
    ----
    f : callable
        f(xi_array) -> numpy.ndarray，xi 单位 [rad/s]，返回正实数数组。
    """
    mat = material.strip().lower()

    if mat == 'pec':
        return lambda xi: 1e12 * np.ones_like(np.asarray(xi, dtype=float))

    elif mat == 'gold':
        wp    = 1.37e16    # [rad/s]
        gamma = 5.32e13    # [rad/s]
        return _make_drude(1.0, wp, gamma)

    elif mat == 'silver':
        wp    = 1.39e16
        gamma = 2.73e13
        return _make_drude(1.0, wp, gamma)

    elif mat == 'sio2':
        C  = np.array([1.098, 1.696])
        w0 = np.array([8.35e13, 2.03e16])
        return _make_lorentz(1.0, C, w0)

    elif mat == 'si':
        C  = np.array([0.864])
        w0 = np.array([6.6e15])
        return _make_lorentz(11.87, C, w0)

    elif mat == 'ps':
        C  = np.array([0.121, 1.455])
        w0 = np.array([2.32e14, 1.50e16])
        return _make_lorentz(1.0, C, w0)

    elif mat == 'ptfe':
        C  = np.array([0.494, 1.543])
        w0 = np.array([1.50e14, 1.52e16])
        return _make_lorentz(1.0, C, w0)

    elif mat == 'water':
        C  = np.array([75.2, 3.48, 0.10, 0.05, 0.65, 0.59])
        w0 = np.array([1.07e11, 1.01e14, 3.19e14, 5.65e14, 1.57e16, 2.51e16])
        return _make_lorentz(1.0, C, w0)

    elif mat == 'custom':
        if handle is None:
            raise ValueError(
                "casimir_eps: custom 材料须提供 handle 参数，例：\n"
                "  casimir_eps('custom', handle=lambda xi: ...)")
        return handle

    else:
        raise ValueError(
            f'casimir_eps: 未知材料 "{material}"。\n'
            '支持：PEC | Gold | Silver | SiO2 | Si | PS | PTFE | Water | custom')


# =========================================================================
# 内部辅助函数
# =========================================================================

def _make_lorentz(eps_inf, C, w0):
    """
    返回 Lorentz 振子可调用对象：
        eps(i*xi) = eps_inf + sum_j C_j * w0_j^2 / (w0_j^2 + xi^2)
    """
    C  = np.asarray(C, dtype=float).ravel()
    w0 = np.asarray(w0, dtype=float).ravel()

    def f(xi):
        xi_arr = np.atleast_1d(np.asarray(xi, dtype=float))
        # Broadcasting: xi_arr shape (n,), w0 shape (m,) -> result shape (n,)
        return eps_inf + np.sum(
            C * w0**2 / (w0**2 + xi_arr[:, np.newaxis]**2), axis=1)

    return f


def _make_drude(eps_inf, wp, gamma):
    """
    返回 Drude 模型可调用对象（标量处理 xi=0 极限）：
        eps(i*xi) = eps_inf + wp^2 / (xi^2 + gamma*xi)   (xi > 0)
        eps(0)    = 1e12
    """
    def f(xi):
        xi_arr = np.asarray(xi, dtype=float)
        safe   = np.where(xi_arr == 0, 1.0, xi_arr)   # 避免除零
        val    = eps_inf + wp**2 / (safe**2 + gamma * safe)
        return np.where(xi_arr == 0, 1e12, val)

    return f
