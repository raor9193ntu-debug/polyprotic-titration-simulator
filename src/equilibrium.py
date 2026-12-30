"""分析化學多質子酸鹼平衡核心方程式模組。

本模組直接實現：
1. 基於 Log-Sum-Exp 穩定演算法的各階解離分率 α_j(pH)（避免高次冪溢位／下溢）。
2. 通用電荷平衡殘差函數 F(pH) = [H+] - Kw/[H+] + q_t * c_t + c_a * (z̄(pH) - z_init)。
3. 嚴謹解析導數 F'(pH) = -ln(10) * ([H+] + [OH-] + c_a * Var(j)) < 0，
   數學上保證 F(pH) 在實數軸上嚴格單調遞減，必存在唯一解。
4. 嚴謹 Van Slyke 緩衝容量公式 β(pH) = -F'(pH)。
"""

from typing import Sequence, Tuple, Union
import numpy as np

LN10: float = float(np.log(10.0))
KW_25C: float = 1.0e-14


def water_kw(temp_c: float = 25.0) -> float:
    """計算指定攝氏溫度下水的離子積 Kw。

    25.0°C 時回傳標準教科書定義值 1.0e-14；其餘溫度 (0–100°C) 採用
    Harned & Robinson (1940) 經驗熱力學公式：
        pKw(T) = 4470.99 / T - 6.0875 + 0.01706 * T  (T 為絕對溫度 K)
    """
    if abs(temp_c - 25.0) < 1e-9:
        return KW_25C
    if not (0.0 <= temp_c <= 100.0):
        raise ValueError("溫度需介於 0°C 至 100°C 之間。")
    t_kelvin = temp_c + 273.15
    pkw = 4470.99 / t_kelvin - 6.0875 + 0.01706 * t_kelvin
    return float(10.0 ** (-pkw))


def alpha_fractions(
    ph: Union[float, np.ndarray],
    pka_list: Sequence[float],
) -> np.ndarray:
    """計算 n 元酸鹼系統在給定 pH 下的各階物種分率 α_0, α_1, ..., α_n。

    理論推導：
        第 j 階物種相對於完全質子化態 (j = 0) 的濃度比為：
            w_j = [H_{n-j}A] / [H_nA] = (Ka1 * Ka2 * ... * Kaj) / [H+]^j
        取對數得：
            log10(w_j) = j * pH - sum_{k=1}^{j} pKa_k,   其中 log10(w_0) = 0
        採用 Log-Sum-Exp 平移（減去每點最大值 M = max_j log10(w_j)）：
            α_j = 10^(log10(w_j) - M) / sum_{m=0}^{n} 10^(log10(w_m) - M)
        可徹底消除任意高元數或極端 pH 下的浮點數溢位／下溢。

    Args:
        ph: 單一 pH 浮點數或一維 NumPy 陣列。
        pka_list: 酸解離常數 pKa 序列（長度 n）。

    Returns:
        若輸入為純量，回傳形狀為 (n + 1,) 的陣列；
        若輸入為長度 N 的陣列，回傳形狀為 (N, n + 1) 的二維陣列。
    """
    pkas = np.asarray(pka_list, dtype=float)
    n = pkas.size
    if n == 0:
        raise ValueError("pka_list 不可為空。")

    is_scalar = np.ndim(ph) == 0
    ph_arr = np.atleast_1d(np.asarray(ph, dtype=float))  # shape (N,)

    # 累積和 [0, pKa1, pKa1+pKa2, ..., sum(pKa)]
    cum_pka = np.concatenate(([0.0], np.cumsum(pkas)))  # shape (n+1,)
    j_idx = np.arange(n + 1, dtype=float)  # shape (n+1,)

    # log10(w_j) 形狀 (N, n+1)
    log10_w = ph_arr[:, None] * j_idx[None, :] - cum_pka[None, :]
    max_log10_w = np.max(log10_w, axis=1, keepdims=True)
    shifted = np.power(10.0, log10_w - max_log10_w)
    alphas = shifted / np.sum(shifted, axis=1, keepdims=True)

    return alphas[0] if is_scalar else alphas


def mean_charge_and_variance(
    ph: Union[float, np.ndarray],
    pka_list: Sequence[float],
    z0: int = 0,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray], np.ndarray]:
    """計算分析物物種平均電荷 z̄(pH)、去質子數變異數 Var(j) 與分率陣列 α。

    其中：
        j̄ = sum_{j=0}^{n} j * α_j
        z̄ = z0 - j̄
        Var(j) = sum_{j=0}^{n} α_j * (j - j̄)^2
    """
    alphas = alpha_fractions(ph, pka_list)
    n = len(pka_list)
    j_idx = np.arange(n + 1, dtype=float)

    if alphas.ndim == 1:
        j_bar = float(np.dot(j_idx, alphas))
        z_bar = float(z0) - j_bar
        var_j = float(np.dot(alphas, (j_idx - j_bar) ** 2))
        return z_bar, var_j, alphas
    else:
        j_bar = alphas @ j_idx  # shape (N,)
        z_bar = float(z0) - j_bar
        var_j = np.sum(alphas * (j_idx[None, :] - j_bar[:, None]) ** 2, axis=1)
        return z_bar, var_j, alphas


def charge_balance_residual(
    ph: Union[float, np.ndarray],
    c_a: float,
    c_t: float,
    pka_list: Sequence[float],
    z0: int = 0,
    z_init: int = 0,
    titrant_type: str = "base",
    kw: float = KW_25C,
) -> Union[float, np.ndarray]:
    """計算通用電荷平衡殘差函數 F(pH)。

    方程式：
        F(pH) = [H+] - [OH-] + q_t * c_t + c_a * (z̄(pH) - z_init) = 0
    其中：
        [H+] = 10^(-pH),  [OH-] = Kw * 10^(pH)
        q_t = +1（強鹼滴定劑，如 NaOH 提供 Na+）
        q_t = -1（強酸滴定劑，如 HCl 提供 Cl-）
        -z_init * c_a 為樣品本身帶入之惰性抗衡離子電荷。
    """
    q_t = 1.0 if titrant_type == "base" else -1.0
    h_plus = np.power(10.0, -np.asarray(ph, dtype=float))
    oh_minus = kw / h_plus
    z_bar, _, _ = mean_charge_and_variance(ph, pka_list, z0=z0)
    res = h_plus - oh_minus + q_t * c_t + c_a * (z_bar - float(z_init))
    return float(res) if np.ndim(ph) == 0 else res


def charge_balance_derivative(
    ph: Union[float, np.ndarray],
    c_a: float,
    pka_list: Sequence[float],
    kw: float = KW_25C,
) -> Union[float, np.ndarray]:
    """計算電荷平衡函數對 pH 的嚴謹解析導數 F'(pH)。

    推導結果：
        d(α_j)/d(pH) = ln(10) * α_j * (j - j̄)
        d(z̄)/d(pH) = -ln(10) * Var(j) <= 0
        F'(pH) = -ln(10) * ([H+] + [OH-] + c_a * Var(j)) < 0

    由於各項皆嚴格為正，F'(pH) 在全定義域內恆小於 0，確保解的唯一性。
    """
    h_plus = np.power(10.0, -np.asarray(ph, dtype=float))
    oh_minus = kw / h_plus
    _, var_j, _ = mean_charge_and_variance(ph, pka_list, z0=0)
    deriv = -LN10 * (h_plus + oh_minus + c_a * var_j)
    return float(deriv) if np.ndim(ph) == 0 else deriv


def buffer_capacity_analytical(
    ph: Union[float, np.ndarray],
    c_a: float,
    pka_list: Sequence[float],
    kw: float = KW_25C,
) -> Union[float, np.ndarray]:
    """計算嚴謹 Van Slyke 緩衝容量 β(pH) = dC_b / d(pH) (單位：M / pH)。

    數學上恰等於電荷平衡導數的負值：
        β(pH) = -F'(pH) = ln(10) * ([H+] + [OH-] + c_a * Var(j))
    """
    return -charge_balance_derivative(ph, c_a, pka_list, kw=kw)
