"""數值微分、當量點自動定位與實驗數據非線性最小平方擬合模組。"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from .equilibrium import KW_25C
from .solver import solve_hybrid_ph


@dataclass
class EquivalencePoint:
    """偵測到的當量點資訊。"""

    index: int
    volume_ml: float
    ph: float
    slope_dph_dv: float


@dataclass
class FitResult:
    """實驗數據非線性擬合結果與統計評估指標。"""

    c_a_fit: float
    c_a_ci95: float
    pka_fit: List[float]
    pka_ci95: List[float]
    v_smooth: np.ndarray
    ph_smooth: np.ndarray
    ph_pred_at_exp: np.ndarray
    residuals: np.ndarray
    r_squared: float
    rmse: float
    mae: float
    success: bool
    message: str


def numerical_derivatives(
    v: np.ndarray,
    ph: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """自主實作二階精度中央差分法計算一階 (dpH/dV) 與二階導數 (d²pH/dV²)。

    支援等距與非等距體積網格（透過三點 Lagrange 差商公式，於等距時化簡為
    (y_{i+1} - y_{i-1}) / (2h) 與 (y_{i-1} - 2y_i + y_{i+1}) / h²）。
    """
    v = np.asarray(v, dtype=float)
    y = np.asarray(ph, dtype=float)
    n = v.size
    if n < 3:
        raise ValueError("計算數值微分至少需要 3 個數據點。")

    d1 = np.empty(n, dtype=float)
    d2 = np.empty(n, dtype=float)

    # 內部點：三點非等距中央差分
    h1 = v[1:-1] - v[:-2]
    h2 = v[2:] - v[1:-1]
    h_sum = h1 + h2

    d1[1:-1] = (
        -h2 / (h1 * h_sum) * y[:-2]
        + (h2 - h1) / (h1 * h2) * y[1:-1]
        + h1 / (h2 * h_sum) * y[2:]
    )
    d2[1:-1] = 2.0 * (
        y[:-2] / (h1 * h_sum)
        - y[1:-1] / (h1 * h2)
        + y[2:] / (h2 * h_sum)
    )

    # 左端點 (i = 0)：二階前向差分
    h01 = v[1] - v[0]
    h12 = v[2] - v[1]
    h02 = h01 + h12
    d1[0] = (
        -(2.0 * h01 + h12) / (h01 * h02) * y[0]
        + h02 / (h01 * h12) * y[1]
        - h01 / (h12 * h02) * y[2]
    )
    d2[0] = d2[1]

    # 右端點 (i = n - 1)：二階後向差分
    hn1 = v[-1] - v[-2]
    hn2 = v[-2] - v[-3]
    hn0 = hn1 + hn2
    d1[-1] = (
        hn1 / (hn2 * hn0) * y[-3]
        - hn0 / (hn1 * hn2) * y[-2]
        + (2.0 * hn1 + hn2) / (hn1 * hn0) * y[-1]
    )
    d2[-1] = d2[-2]

    return d1, d2


def detect_equivalence_points(
    v: np.ndarray,
    ph: np.ndarray,
    dph_dv: np.ndarray,
    d2ph_dv2: np.ndarray,
    titrant_type: str = "base",
    min_prominence: float = 0.08,
    min_distance_frac: float = 0.05,
) -> List[EquivalencePoint]:
    """結合一階導數峰值偵測與二階導數過零內插法，自動精準定位當量點。"""
    v = np.asarray(v, dtype=float)
    ph = np.asarray(ph, dtype=float)
    d1 = np.asarray(dph_dv, dtype=float)
    d2 = np.asarray(d2ph_dv2, dtype=float)

    # 強鹼滴定取 +dpH/dV 峰值；強酸滴定取 -dpH/dV 峰值
    signal = d1 if titrant_type == "base" else -d1
    min_dist = max(3, int(v.size * min_distance_frac))

    peaks, _ = find_peaks(signal, prominence=min_prominence, distance=min_dist)

    # 濾除過度貼近起點 (V ≈ 0) 或終點的邊界假峰
    v_span = float(v[-1] - v[0])
    valid_peaks = [
        p for p in peaks
        if (v[p] - v[0]) > 0.025 * v_span and (v[-1] - v[p]) > 0.015 * v_span
    ]

    eq_points: List[EquivalencePoint] = []
    for k, idx in enumerate(valid_peaks, start=1):
        # 在一階導數峰鄰域內尋找二階導數由正轉負（強鹼）或由負轉正（強酸）的過零點
        s2 = d2 if titrant_type == "base" else -d2
        lo = max(1, idx - 2)
        hi = min(v.size - 2, idx + 2)

        v_eq = float(v[idx])
        ph_eq = float(ph[idx])

        for j in range(lo, hi + 1):
            if s2[j] >= 0.0 and s2[j + 1] <= 0.0 and (s2[j] != s2[j + 1]):
                frac = s2[j] / (s2[j] - s2[j + 1])
                v_eq = float(v[j] + frac * (v[j + 1] - v[j]))
                ph_eq = float(ph[j] + frac * (ph[j + 1] - ph[j]))
                break

        eq_points.append(
            EquivalencePoint(
                index=k,
                volume_ml=v_eq,
                ph=ph_eq,
                slope_dph_dv=float(d1[idx]),
            )
        )

    return eq_points


def _predict_curve_for_fit(
    v_exp: np.ndarray,
    c_a: float,
    pkas: Sequence[float],
    v_a_ml: float,
    c_t: float,
    z0: int,
    z_init: int,
    titrant_type: str,
    kw: float,
) -> np.ndarray:
    """針對給定 (C_a, pKa_1..n) 預測實驗體積點上的理論 pH 陣列。"""
    v_tot = v_a_ml + v_exp
    ca_dil = c_a * v_a_ml / v_tot
    ct_dil = c_t * v_exp / v_tot

    ph_pred = np.empty_like(v_exp, dtype=float)
    prev_ph: Optional[float] = None
    for i in range(v_exp.size):
        res = solve_hybrid_ph(
            c_a=float(ca_dil[i]),
            c_t=float(ct_dil[i]),
            pka_list=pkas,
            z0=z0,
            z_init=z_init,
            titrant_type=titrant_type,
            kw=kw,
            tol=1e-10,
            initial_guess=prev_ph,
        )
        ph_pred[i] = res.ph
        prev_ph = res.ph
    return ph_pred


def _unpack_params(theta: np.ndarray) -> Tuple[float, List[float]]:
    """將優化變數 [C_a, pKa1, delta2, ..., deltan] 還原為嚴格遞增之 (C_a, pKa 列表)。"""
    c_a = float(theta[0])
    pkas = [float(theta[1])]
    for d in theta[2:]:
        pkas.append(pkas[-1] + float(d))
    return c_a, pkas


def _pack_params(c_a: float, pkas: Sequence[float]) -> np.ndarray:
    """將 (C_a, 排序後之 pKa 列表) 轉換為優化變數向量。"""
    sp = sorted(float(x) for x in pkas)
    deltas = [max(0.15, sp[k] - sp[k - 1]) for k in range(1, len(sp))]
    return np.array([float(c_a), sp[0]] + deltas, dtype=float)


def _generate_initial_guesses(
    v_exp: np.ndarray,
    ph_exp: np.ndarray,
    v_a_ml: float,
    c_t: float,
    n_protons: int,
    titrant_type: str,
) -> List[Tuple[float, List[float]]]:
    """自動從實驗數據估算多組初始猜測值（多起點策略，防止陷入局部極小值）。"""
    # 估算斜率最大值位置作為候選當量點體積
    dv = np.diff(v_exp)
    dph = np.diff(ph_exp)
    valid = dv > 1e-9
    slopes = np.zeros_like(dv)
    slopes[valid] = dph[valid] / dv[valid]
    signed_slopes = slopes if titrant_type == "base" else -slopes

    # 忽略最頭尾 1 點尋找最顯著突躍體積
    if signed_slopes.size >= 4:
        peak_idx = int(np.argmax(signed_slopes[1:-1])) + 1
    else:
        peak_idx = int(np.argmax(signed_slopes))
    v_jump = float(0.5 * (v_exp[peak_idx] + v_exp[peak_idx + 1]))

    # 根據該最顯著突躍可能對應第 k 個當量點 (k = 1 .. n_protons) 產生候選 C_a
    ca_candidates: List[float] = []
    for k in range(1, n_protons + 1):
        ca_est = float(np.clip((c_t * v_jump) / (k * v_a_ml), 1e-4, 5.0))
        ca_candidates.append(ca_est)
    # 額外加入保守中位猜測
    ca_mid = float(np.clip((c_t * 0.5 * float(v_exp[-1])) / (n_protons * v_a_ml), 1e-4, 5.0))
    ca_candidates.append(ca_mid)

    # 根據候選 C_a 從半當量點內插估計 pKa，並加上典型分散猜測
    guesses: List[Tuple[float, List[float]]] = []
    for ca in ca_candidates:
        veq1 = ca * v_a_ml / c_t
        pka_est: List[float] = []
        for k in range(1, n_protons + 1):
            v_half = (k - 0.5) * veq1
            if v_exp[0] <= v_half <= v_exp[-1]:
                pka_est.append(float(np.interp(v_half, v_exp, ph_exp)))
            else:
                # 若該當量點超出量測範圍，給予高 pKa 合理猜測（如 H3PO4 的 pKa3 ≈ 12）
                pka_est.append(min(12.5, (pka_est[-1] + 4.0) if pka_est else 4.5))
        pka_est = sorted(float(np.clip(x, 0.8, 13.0)) for x in pka_est)
        # 確保相鄰間距至少 0.5
        for j in range(1, len(pka_est)):
            if pka_est[j] - pka_est[j - 1] < 0.5:
                pka_est[j] = min(13.2, pka_est[j - 1] + 1.2)
        guesses.append((ca, pka_est))

    return guesses


def fit_experimental_data(
    v_exp: np.ndarray,
    ph_exp: np.ndarray,
    v_a_ml: float,
    c_t: float,
    n_protons: int,
    z0: int = 0,
    z_init: int = 0,
    titrant_type: str = "base",
    kw: float = KW_25C,
    initial_ca: Optional[float] = None,
    initial_pkas: Optional[Sequence[float]] = None,
) -> FitResult:
    """以非線性最小平方法 (Trust Region Reflective) 反推未知樣品濃度 C_a 與各階 pKa。

    採用單調重參數化：
        θ = [C_a, pKa1, Δ2, ..., Δn], 其中 pKa_k = pKa_{k-1} + Δk (Δk >= 0.05)
    確保最佳化過程中 pKa1 < pKa2 < ... < pKan 恆成立；並由收斂點 Jacobian 矩陣
    計算協方差矩陣，透過線性誤差傳播給出各參數之 95% 信賴區間。
    """
    v_arr = np.asarray(v_exp, dtype=float)
    ph_arr = np.asarray(ph_exp, dtype=float)

    # 依體積升冪排序並去除 NaN
    mask = np.isfinite(v_arr) & np.isfinite(ph_arr)
    v_arr = v_arr[mask]
    ph_arr = ph_arr[mask]
    order = np.argsort(v_arr)
    v_arr = v_arr[order]
    ph_arr = ph_arr[order]

    n_params = 1 + int(n_protons)
    if v_arr.size <= n_params:
        raise ValueError(f"數據點數 ({v_arr.size}) 必須大於待估參數個數 ({n_params})。")

    lb = np.array([1e-5, 0.2] + [0.05] * (n_protons - 1), dtype=float)
    ub = np.array([10.0, 13.5] + [10.0] * (n_protons - 1), dtype=float)

    def residual_fn(theta: np.ndarray) -> np.ndarray:
        ca, pkas = _unpack_params(theta)
        pred = _predict_curve_for_fit(
            v_arr, ca, pkas, v_a_ml, c_t, z0, z_init, titrant_type, kw
        )
        return pred - ph_arr

    # 建構初始猜測清單
    candidates: List[Tuple[float, List[float]]] = []
    if initial_ca is not None and initial_pkas is not None and len(initial_pkas) == n_protons:
        candidates.append((float(initial_ca), list(initial_pkas)))
    candidates.extend(
        _generate_initial_guesses(v_arr, ph_arr, v_a_ml, c_t, n_protons, titrant_type)
    )

    best_opt = None
    for ca0, pkas0 in candidates:
        x0 = _pack_params(ca0, pkas0)
        x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
        opt = least_squares(
            residual_fn,
            x0,
            bounds=(lb, ub),
            method="trf",
            xtol=1e-9,
            ftol=1e-9,
            max_nfev=300,
        )
        if best_opt is None or opt.cost < best_opt.cost:
            best_opt = opt
        # 若 RMSE 已極小（< 0.08 pH），可提早停止多起點搜尋以加速
        rmse_curr = float(np.sqrt(np.mean(opt.fun ** 2)))
        if opt.success and rmse_curr < 0.08 and initial_ca is not None:
            break

    assert best_opt is not None
    ca_fit, pka_fit = _unpack_params(best_opt.x)
    ph_pred = _predict_curve_for_fit(
        v_arr, ca_fit, pka_fit, v_a_ml, c_t, z0, z_init, titrant_type, kw
    )
    residuals = ph_arr - ph_pred

    # 計算統計指標 R²、RMSE、MAE
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((ph_arr - np.mean(ph_arr)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(ss_res / v_arr.size))
    mae = float(np.mean(np.abs(residuals)))

    # 透過 Jacobian 估計參數共變異數與 95% 信賴區間
    dof = max(1, v_arr.size - n_params)
    s2 = ss_res / dof
    J = best_opt.jac
    try:
        cov_theta = s2 * np.linalg.pinv(J.T @ J)
        # 轉換矩陣 A 將 [C_a, pKa1, Δ2, ..., Δn] 映至 [C_a, pKa1, pKa2, ..., pKan]
        A = np.zeros((n_params, n_params), dtype=float)
        A[0, 0] = 1.0
        for row in range(1, n_params):
            A[row, 1 : row + 1] = 1.0
        cov_phys = A @ cov_theta @ A.T
        se_phys = np.sqrt(np.maximum(np.diag(cov_phys), 0.0))
        ci95 = 1.96 * se_phys
    except np.linalg.LinAlgError:
        ci95 = np.full(n_params, np.nan)

    # 產生平滑理論擬合曲線以供繪圖
    v_smooth = np.linspace(float(v_arr[0]), float(v_arr[-1]), 400)
    ph_smooth = _predict_curve_for_fit(
        v_smooth, ca_fit, pka_fit, v_a_ml, c_t, z0, z_init, titrant_type, kw
    )

    return FitResult(
        c_a_fit=ca_fit,
        c_a_ci95=float(ci95[0]),
        pka_fit=pka_fit,
        pka_ci95=[float(x) for x in ci95[1:]],
        v_smooth=v_smooth,
        ph_smooth=ph_smooth,
        ph_pred_at_exp=ph_pred,
        residuals=residuals,
        r_squared=r_squared,
        rmse=rmse,
        mae=mae,
        success=bool(best_opt.success),
        message=str(best_opt.message),
    )
