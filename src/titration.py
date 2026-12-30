"""完整滴定曲線模擬與傳統課本分段近似法對照模組。"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from .database import AcidBaseSystem
from .equilibrium import KW_25C, alpha_fractions, buffer_capacity_analytical
from .solver import solve_hybrid_ph


@dataclass
class TitrationResult:
    """嚴謹數值滴定模擬結果容器。"""

    volumes_ml: np.ndarray
    ph: np.ndarray
    ca_diluted: np.ndarray
    ct_diluted: np.ndarray
    alphas: np.ndarray               # shape (N, n+1)
    buffer_capacity: np.ndarray      # β(V), 單位 M / pH
    theoretical_veq_ml: List[float]  # 理論化學計量當量體積
    iterations: np.ndarray           # 每點求解迭代次數
    titrant_type: str
    kw: float


@dataclass
class ApproximationResult:
    """傳統課本分段近似法與嚴謹解之誤差比較結果。"""

    volumes_ml: np.ndarray
    ph_approx: np.ndarray
    abs_error: np.ndarray
    mae: float
    max_error: float
    max_error_volume_ml: float
    pct_exceeding_01: float  # 誤差超過 0.1 pH 單位之數據點比例 (%)


def _active_stoichiometry(system: AcidBaseSystem, titrant_type: str) -> Tuple[int, List[float]]:
    """依滴定方向回傳可參與反應之當量數 m 及對應順序的 pKa 列表。"""
    n = system.n_protons
    if titrant_type == "base":
        # 由 z_init 逐步去質子化至 z0 - n
        start_j = system.z0 - system.z_init
        m = n - start_j
        active_pkas = list(system.pka_list[start_j:])
    else:
        # 由 z_init 逐步質子化至 z0（從高 pKa 往低 pKa 進行）
        start_j = system.z0 - system.z_init
        m = start_j
        active_pkas = list(reversed(system.pka_list[:start_j]))
    return max(0, m), active_pkas


def simulate_titration(
    system: AcidBaseSystem,
    c_a: float,
    v_a_ml: float,
    c_t: float,
    v_t_max_ml: float,
    n_points: int = 600,
    titrant_type: Optional[str] = None,
    kw: float = KW_25C,
    tol: float = 1e-12,
) -> TitrationResult:
    """執行完整多質子酸鹼滴定曲線嚴謹數值模擬（計入稀釋效應與水自解離）。

    Args:
        system: 酸鹼系統定義 (AcidBaseSystem)。
        c_a: 初始待測物濃度 (M)。
        v_a_ml: 初始待測物體積 (mL)。
        c_t: 滴定劑濃度 (M)。
        v_t_max_ml: 最大滴定劑加入體積 (mL)。
        n_points: 模擬網格點數。
        titrant_type: "base" (NaOH) 或 "acid" (HCl)；None 時採用系統預設值。
        kw: 水的離子積常數 Kw。
        tol: 數值求解容許誤差 (pH 單位)。
    """
    if c_a <= 0 or v_a_ml <= 0 or c_t <= 0 or v_t_max_ml <= 0:
        raise ValueError("濃度與體積參數皆須嚴格大於 0。")

    t_type = titrant_type or system.default_titrant
    volumes = np.linspace(0.0, float(v_t_max_ml), int(n_points))
    v_total = float(v_a_ml) + volumes
    ca_dil = float(c_a) * float(v_a_ml) / v_total
    ct_dil = float(c_t) * volumes / v_total

    ph_arr = np.empty_like(volumes)
    iter_arr = np.empty(volumes.size, dtype=int)

    prev_ph: Optional[float] = None
    for i in range(volumes.size):
        res = solve_hybrid_ph(
            c_a=float(ca_dil[i]),
            c_t=float(ct_dil[i]),
            pka_list=system.pka_list,
            z0=system.z0,
            z_init=system.z_init,
            titrant_type=t_type,
            kw=kw,
            tol=tol,
            initial_guess=prev_ph,
        )
        ph_arr[i] = res.ph
        iter_arr[i] = res.iterations
        prev_ph = res.ph

    alphas = alpha_fractions(ph_arr, system.pka_list)
    beta = np.asarray(
        buffer_capacity_analytical(ph_arr, ca_dil, system.pka_list, kw=kw),
        dtype=float,
    )

    m_eq, _ = _active_stoichiometry(system, t_type)
    veq_1 = float(c_a) * float(v_a_ml) / float(c_t)
    theoretical_veq = [k * veq_1 for k in range(1, m_eq + 1) if k * veq_1 <= v_t_max_ml * 1.0001]

    return TitrationResult(
        volumes_ml=volumes,
        ph=ph_arr,
        ca_diluted=ca_dil,
        ct_diluted=ct_dil,
        alphas=alphas,
        buffer_capacity=beta,
        theoretical_veq_ml=theoretical_veq,
        iterations=iter_arr,
        titrant_type=t_type,
        kw=kw,
    )


def textbook_approx_titration(
    system: AcidBaseSystem,
    c_a: float,
    v_a_ml: float,
    c_t: float,
    result: TitrationResult,
) -> ApproximationResult:
    """以普通化學／分析化學課本常見「分段近似公式」計算滴定曲線並評估誤差。

    包含之課本近似：
    1. 初始點 (f ≈ 0)：一元弱酸 [H+] = sqrt(Ka1 * Ca) 或一元弱鹼 [OH-] = sqrt(Kb1 * Ca)（忽略水與解離消耗）。
    2. 緩衝區 (k-1 < f < k)：Henderson-Hasselbalch 方程式 pH = pKa_k + log10(共軛鹼 / 共軛酸)。
    3. 中間當量點 (f ≈ k < m)：兩性物質近似 pH = 0.5 * (pKa_k + pKa_{k+1})。
    4. 最終當量點 (f ≈ m)：單一水解簡化公式 [OH-] = sqrt((Kw/Ka_m) * Ca') 或 [H+] = sqrt(Ka_m * Ca')。
    5. 過量滴定區 (f > m)：僅計過量強鹼或強酸濃度（忽略共軛酸鹼與水自解離）。
    """
    t_type = result.titrant_type
    volumes = result.volumes_ml
    ca_dil = result.ca_diluted
    kw = result.kw
    pkw = -float(np.log10(kw))

    m_eq, active_pkas = _active_stoichiometry(system, t_type)
    ph_approx = np.full_like(volumes, np.nan, dtype=float)

    if m_eq == 0:
        # 無法進一步反應時僅計算過量滴定劑
        for i, vt in enumerate(volumes):
            if vt <= 0:
                ph_approx[i] = 0.5 * pkw
            else:
                conc = result.ct_diluted[i]
                ph_approx[i] = (pkw + np.log10(conc)) if t_type == "base" else (-np.log10(conc))
    else:
        veq_1 = float(c_a) * float(v_a_ml) / float(c_t)
        f_arr = volumes / veq_1  # 滴定當量比 f = Ct * Vt / (Ca * Va)
        eps = 0.01  # 判定「位於初始點或當量點附近」的容差寬度

        for i, f in enumerate(f_arr):
            ca_i = ca_dil[i]
            if t_type == "base":
                if f < eps:
                    # 初始點：弱酸簡化式 [H+] = sqrt(Ka1 * Ca)
                    ka1 = 10.0 ** (-active_pkas[0])
                    h_est = np.sqrt(ka1 * ca_i)
                    ph_approx[i] = -np.log10(h_est)
                elif f > m_eq + eps:
                    # 過量強鹼區
                    oh_excess = (c_t * volumes[i] - m_eq * c_a * v_a_ml) / (v_a_ml + volumes[i])
                    ph_approx[i] = pkw + np.log10(max(oh_excess, 1e-16))
                else:
                    # 檢查是否落在某個整數當量點 k 附近
                    nearest_k = int(np.rint(f))
                    if 1 <= nearest_k <= m_eq and abs(f - nearest_k) <= eps:
                        if nearest_k < m_eq:
                            # 中間兩性當量點近似
                            ph_approx[i] = 0.5 * (active_pkas[nearest_k - 1] + active_pkas[nearest_k])
                        else:
                            # 最終當量點：共軛鹼水解簡化式
                            kb = kw / (10.0 ** (-active_pkas[-1]))
                            oh_est = np.sqrt(kb * ca_i)
                            ph_approx[i] = pkw + np.log10(max(oh_est, 1e-16))
                    else:
                        # 第 k 緩衝區：Henderson-Hasselbalch
                        k = min(int(np.floor(f)) + 1, m_eq)
                        frac = np.clip(f - (k - 1), 1e-6, 1.0 - 1e-6)
                        ph_approx[i] = active_pkas[k - 1] + np.log10(frac / (1.0 - frac))
            else:
                # 強酸滴定鹼
                if f < eps:
                    kb1 = kw / (10.0 ** (-active_pkas[0]))
                    oh_est = np.sqrt(kb1 * ca_i)
                    ph_approx[i] = pkw + np.log10(max(oh_est, 1e-16))
                elif f > m_eq + eps:
                    h_excess = (c_t * volumes[i] - m_eq * c_a * v_a_ml) / (v_a_ml + volumes[i])
                    ph_approx[i] = -np.log10(max(h_excess, 1e-16))
                else:
                    nearest_k = int(np.rint(f))
                    if 1 <= nearest_k <= m_eq and abs(f - nearest_k) <= eps:
                        if nearest_k < m_eq:
                            ph_approx[i] = 0.5 * (active_pkas[nearest_k - 1] + active_pkas[nearest_k])
                        else:
                            ka_last = 10.0 ** (-active_pkas[-1])
                            h_est = np.sqrt(ka_last * ca_i)
                            ph_approx[i] = -np.log10(max(h_est, 1e-16))
                    else:
                        k = min(int(np.floor(f)) + 1, m_eq)
                        frac = np.clip(f - (k - 1), 1e-6, 1.0 - 1e-6)
                        ph_approx[i] = active_pkas[k - 1] + np.log10((1.0 - frac) / frac)

    abs_err = np.abs(result.ph - ph_approx)
    max_idx = int(np.argmax(abs_err))
    return ApproximationResult(
        volumes_ml=volumes,
        ph_approx=ph_approx,
        abs_error=abs_err,
        mae=float(np.mean(abs_err)),
        max_error=float(abs_err[max_idx]),
        max_error_volume_ml=float(volumes[max_idx]),
        pct_exceeding_01=float(100.0 * np.mean(abs_err > 0.1)),
    )
