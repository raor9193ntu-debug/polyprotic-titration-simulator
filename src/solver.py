"""自主實作之多質子酸鹼平衡數值解根演算法模組。

提供四種解根器以進行精度與收斂性對照：
1. solve_hybrid_ph: 【主力推薦】pH 空間安全守護混合法（Newton-Raphson + 二分法備援），
   利用嚴謹解析導數達到二次收斂，且 100% 保證不發散。
2. solve_bisection: pH 空間純二分法，穩定但僅線性收斂（約需 45–50 次迭代）。
3. solve_newton_ph: pH 空間純牛頓法（搭配步長阻尼限制避免指數溢位）。
4. solve_newton_h_space: 直接於 [H+] 濃度空間執行牛頓法，用以驗證在橫跨 14 個數量級下
   直接求解 [H+] 容易越界至負濃度或停滯發散的數值困難。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import time
import numpy as np

from .equilibrium import (
    KW_25C,
    LN10,
    charge_balance_derivative,
    charge_balance_residual,
)


@dataclass
class SolveResult:
    """單點 pH 求解結果與收斂歷程紀錄。"""

    ph: float
    iterations: int
    residual: float
    converged: bool
    method: str
    history: List[Tuple[int, float, float]] = field(default_factory=list)


def _find_valid_bracket(
    c_a: float,
    c_t: float,
    pka_list: Sequence[float],
    z0: int,
    z_init: int,
    titrant_type: str,
    kw: float,
    ph_low: float = -2.0,
    ph_high: float = 16.0,
) -> Tuple[float, float, float, float]:
    """自動確保區間 [ph_low, ph_high] 滿足 F(ph_low) > 0 > F(ph_high)。"""
    low, high = float(ph_low), float(ph_high)
    f_low = charge_balance_residual(low, c_a, c_t, pka_list, z0, z_init, titrant_type, kw)
    f_high = charge_balance_residual(high, c_a, c_t, pka_list, z0, z_init, titrant_type, kw)

    for _ in range(10):
        if f_low >= 0.0 and f_high <= 0.0:
            return low, high, float(f_low), float(f_high)
        if f_low < 0.0:
            low -= 2.0
            f_low = charge_balance_residual(low, c_a, c_t, pka_list, z0, z_init, titrant_type, kw)
        if f_high > 0.0:
            high += 2.0
            f_high = charge_balance_residual(high, c_a, c_t, pka_list, z0, z_init, titrant_type, kw)

    raise RuntimeError("無法在合理 pH 區間內鎖定異號根區間，請檢查輸入濃度參數。")


def solve_bisection(
    c_a: float,
    c_t: float,
    pka_list: Sequence[float],
    z0: int = 0,
    z_init: int = 0,
    titrant_type: str = "base",
    kw: float = KW_25C,
    tol: float = 1e-12,
    max_iter: int = 120,
    record_history: bool = False,
) -> SolveResult:
    """於 pH 空間以純二分法求解 F(pH) = 0。"""
    low, high, f_low, f_high = _find_valid_bracket(
        c_a, c_t, pka_list, z0, z_init, titrant_type, kw
    )
    history: List[Tuple[int, float, float]] = []

    if f_low == 0.0:
        return SolveResult(low, 0, 0.0, True, "Bisection (pH)", history)
    if f_high == 0.0:
        return SolveResult(high, 0, 0.0, True, "Bisection (pH)", history)

    mid = 0.5 * (low + high)
    f_mid = 0.0
    for it in range(1, max_iter + 1):
        mid = 0.5 * (low + high)
        f_mid = float(
            charge_balance_residual(mid, c_a, c_t, pka_list, z0, z_init, titrant_type, kw)
        )
        if record_history:
            history.append((it, mid, abs(f_mid)))

        if f_mid == 0.0 or (high - low) * 0.5 < tol:
            return SolveResult(mid, it, abs(f_mid), True, "Bisection (pH)", history)

        # F(pH) 嚴格單調遞減：F(low) > 0, F(high) < 0
        if f_mid > 0.0:
            low = mid
        else:
            high = mid

    return SolveResult(mid, max_iter, abs(f_mid), False, "Bisection (pH)", history)


def solve_hybrid_ph(
    c_a: float,
    c_t: float,
    pka_list: Sequence[float],
    z0: int = 0,
    z_init: int = 0,
    titrant_type: str = "base",
    kw: float = KW_25C,
    tol: float = 1e-12,
    max_iter: int = 100,
    initial_guess: Optional[float] = None,
    record_history: bool = False,
) -> SolveResult:
    """【核心求解器】pH 空間安全守護混合法（Newton-Raphson + Bisection）。

    演算法邏輯：
    1. 維持嚴格包夾真根的區間 [low, high]（F(low) > 0 > F(high)）。
    2. 優先採用解析導數計算牛頓步長 delta = F(x) / F'(x)。
    3. 若牛頓候選點 x_cand = x - delta 落於嚴格開區間 (low, high) 內，則採納牛頓步；
       否則退回二分中點 (low + high) / 2，確保每步必有效收縮區間。
    4. 以「pH 步長估計 |F(x) / F'(x)| < tol」或「區間半寬 < tol」作為收斂準則，
       避免在當量點（F'(pH) 極小）僅看 |F(x)| 而過早停止導致 pH 誤差。
    """
    low, high, f_low, f_high = _find_valid_bracket(
        c_a, c_t, pka_list, z0, z_init, titrant_type, kw
    )
    history: List[Tuple[int, float, float]] = []

    if initial_guess is not None and low < initial_guess < high:
        x = float(initial_guess)
    else:
        x = 0.5 * (low + high)

    f_val = float(charge_balance_residual(x, c_a, c_t, pka_list, z0, z_init, titrant_type, kw))
    df_val = float(charge_balance_derivative(x, c_a, pka_list, kw))

    for it in range(1, max_iter + 1):
        if record_history:
            history.append((it, x, abs(f_val)))

        # 以目前點更新包夾區間
        if f_val > 0.0:
            low = max(low, x)
        elif f_val < 0.0:
            high = min(high, x)
        else:
            return SolveResult(x, it, 0.0, True, "Hybrid Newton-Bisection (pH)", history)

        # 計算牛頓步長估計量 |delta_pH|
        if df_val != 0.0 and np.isfinite(df_val):
            step = f_val / df_val  # 注意 F'(x) < 0
            x_newton = x - step
        else:
            step = np.inf
            x_newton = np.nan

        # 檢查收斂（同時考量步長精度與區間寬度）
        if abs(step) < tol or 0.5 * (high - low) < tol:
            final_x = x_newton if (low <= x_newton <= high) else x
            final_f = float(
                charge_balance_residual(final_x, c_a, c_t, pka_list, z0, z_init, titrant_type, kw)
            )
            return SolveResult(final_x, it, abs(final_f), True, "Hybrid Newton-Bisection (pH)", history)

        # 檢查牛頓候選點是否安全落於區間內部（保留極小安全邊界）
        margin = 1e-12 * (high - low)
        if np.isfinite(x_newton) and (low + margin < x_newton < high - margin):
            x = x_newton
        else:
            x = 0.5 * (low + high)

        f_val = float(charge_balance_residual(x, c_a, c_t, pka_list, z0, z_init, titrant_type, kw))
        df_val = float(charge_balance_derivative(x, c_a, pka_list, kw))

    return SolveResult(x, max_iter, abs(f_val), False, "Hybrid Newton-Bisection (pH)", history)


def solve_newton_ph(
    c_a: float,
    c_t: float,
    pka_list: Sequence[float],
    z0: int = 0,
    z_init: int = 0,
    titrant_type: str = "base",
    kw: float = KW_25C,
    tol: float = 1e-12,
    max_iter: int = 100,
    initial_guess: float = 7.0,
    record_history: bool = False,
) -> SolveResult:
    """於 pH 空間執行純牛頓法（搭配最大單步限制 ±2.0 pH 防止指數項溢位）。"""
    x = float(initial_guess)
    history: List[Tuple[int, float, float]] = []
    f_val = 0.0

    for it in range(1, max_iter + 1):
        f_val = float(charge_balance_residual(x, c_a, c_t, pka_list, z0, z_init, titrant_type, kw))
        df_val = float(charge_balance_derivative(x, c_a, pka_list, kw))
        if record_history:
            history.append((it, x, abs(f_val)))

        if df_val == 0.0 or not np.isfinite(f_val) or not np.isfinite(df_val):
            return SolveResult(x, it, abs(f_val), False, "Damped Newton (pH)", history)

        step = f_val / df_val
        if abs(step) < tol:
            x_next = x - step
            f_next = float(
                charge_balance_residual(x_next, c_a, c_t, pka_list, z0, z_init, titrant_type, kw)
            )
            return SolveResult(x_next, it, abs(f_next), True, "Damped Newton (pH)", history)

        # 阻尼限幅避免遠離根時 10^pH 暴衝
        step_clamped = float(np.clip(step, -2.0, 2.0))
        x = float(np.clip(x - step_clamped, -3.0, 17.0))

    return SolveResult(x, max_iter, abs(f_val), False, "Damped Newton (pH)", history)


def solve_newton_h_space(
    c_a: float,
    c_t: float,
    pka_list: Sequence[float],
    z0: int = 0,
    z_init: int = 0,
    titrant_type: str = "base",
    kw: float = KW_25C,
    tol: float = 1e-12,
    max_iter: int = 60,
    initial_h: float = 1e-7,
    record_history: bool = False,
) -> SolveResult:
    """【對照組】直接於 [H+] 線性濃度空間執行傳統牛頓法。

    推導：
        dF / d[H+] = (dF / dpH) * (dpH / d[H+]) = -F'(pH) / (ln(10) * [H+])
    由於 [H+] 橫跨 10^0 至 10^-14，未經對數轉換直接線性更新極易步進至負濃度而失敗，
    此函數專門用於演算法對照實驗，凸顯 pH 空間轉換的必要性。
    """
    h = float(initial_h)
    history: List[Tuple[int, float, float]] = []

    for it in range(1, max_iter + 1):
        if h <= 0.0 or not np.isfinite(h):
            return SolveResult(np.nan, it, np.inf, False, "Naive Newton ([H+] space)", history)

        ph = -float(np.log10(h))
        f_val = float(charge_balance_residual(ph, c_a, c_t, pka_list, z0, z_init, titrant_type, kw))
        df_dph = float(charge_balance_derivative(ph, c_a, pka_list, kw))
        df_dh = -df_dph / (LN10 * h)

        if record_history:
            history.append((it, ph, abs(f_val)))

        if df_dh == 0.0 or not np.isfinite(df_dh):
            return SolveResult(ph, it, abs(f_val), False, "Naive Newton ([H+] space)", history)

        dh = f_val / df_dh
        h_next = h - dh

        # 若相對步長收斂且殘差足夠小
        if h_next > 0.0 and abs(dh) / max(h, 1e-30) < tol:
            ph_final = -float(np.log10(h_next))
            f_final = float(
                charge_balance_residual(ph_final, c_a, c_t, pka_list, z0, z_init, titrant_type, kw)
            )
            return SolveResult(ph_final, it, abs(f_final), True, "Naive Newton ([H+] space)", history)

        if h_next <= 0.0:
            # 越界至非物理負濃度，記錄發散失敗
            return SolveResult(np.nan, it, abs(f_val), False, "Naive Newton ([H+] space)", history)

        h = h_next

    ph = -float(np.log10(h)) if h > 0 else np.nan
    return SolveResult(ph, max_iter, np.inf, False, "Naive Newton ([H+] space)", history)


def benchmark_solvers(
    c_a: float,
    v_a_ml: float,
    c_t: float,
    v_grid_ml: np.ndarray,
    pka_list: Sequence[float],
    z0: int = 0,
    z_init: int = 0,
    titrant_type: str = "base",
    kw: float = KW_25C,
) -> Dict[str, Dict[str, object]]:
    """於整條滴定曲線網格上比較四種求解器的收斂率、迭代次數、殘差與耗時。"""
    methods = {
        "Hybrid Newton-Bisection (pH)": lambda ca, ct, prev: solve_hybrid_ph(
            ca, ct, pka_list, z0, z_init, titrant_type, kw, initial_guess=prev
        ),
        "Hybrid (Cold Start, pH=7)": lambda ca, ct, prev: solve_hybrid_ph(
            ca, ct, pka_list, z0, z_init, titrant_type, kw, initial_guess=7.0
        ),
        "Damped Newton (pH)": lambda ca, ct, prev: solve_newton_ph(
            ca, ct, pka_list, z0, z_init, titrant_type, kw, initial_guess=7.0
        ),
        "Bisection (pH)": lambda ca, ct, prev: solve_bisection(
            ca, ct, pka_list, z0, z_init, titrant_type, kw
        ),
        "Naive Newton ([H+] space)": lambda ca, ct, prev: solve_newton_h_space(
            ca, ct, pka_list, z0, z_init, titrant_type, kw, initial_h=1e-7
        ),
    }

    summary: Dict[str, Dict[str, object]] = {}
    for name, fn in methods.items():
        iters: List[int] = []
        residuals: List[float] = []
        successes = 0
        prev_ph: Optional[float] = None

        t0 = time.perf_counter()
        for vt in v_grid_ml:
            v_tot = v_a_ml + float(vt)
            ca_dil = c_a * v_a_ml / v_tot
            ct_dil = c_t * float(vt) / v_tot
            res = fn(ca_dil, ct_dil, prev_ph)
            iters.append(res.iterations)
            if res.converged:
                successes += 1
                residuals.append(res.residual)
                prev_ph = res.ph
            else:
                prev_ph = None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        summary[name] = {
            "converged_count": successes,
            "total_points": len(v_grid_ml),
            "success_rate_pct": 100.0 * successes / max(len(v_grid_ml), 1),
            "avg_iterations": float(np.mean(iters)),
            "max_iterations": int(np.max(iters)),
            "max_residual": float(np.max(residuals)) if residuals else float("inf"),
            "elapsed_ms": elapsed_ms,
            "iter_per_point": np.array(iters, dtype=int),
        }

    return summary
