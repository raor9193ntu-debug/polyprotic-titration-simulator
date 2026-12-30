"""科學出版級 Matplotlib 視覺化繪圖模組。

所有圖表皆採用清晰之國際分析化學英文／IUPAC 座標標註，確保在 Windows、macOS、
Linux 與 GitHub 環境下皆無缺字方框，並直接回傳 Figure 物件以支援 Streamlit 與 PNG 匯出。
"""

from typing import Dict, Optional, Sequence
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from .analysis import EquivalencePoint, FitResult
from .database import AcidBaseSystem
from .equilibrium import KW_25C, alpha_fractions, buffer_capacity_analytical
from .solver import SolveResult
from .titration import ApproximationResult, TitrationResult

# 色盲友善之科學論文配色 (Okabe-Ito / Tableau 混合)
PALETTE = [
    "#1f77b4",  # 深藍
    "#d62728",  # 磚紅
    "#2ca02c",  # 森林綠
    "#9467bd",  # 紫
    "#ff7f0e",  # 橘
    "#17becf",  # 青
    "#8c564b",  # 棕
]


def _style_axis(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", labelsize=9.5)


def plot_titration_and_derivatives(
    result: TitrationResult,
    dph_dv: np.ndarray,
    d2ph_dv2: np.ndarray,
    eq_points: Sequence[EquivalencePoint],
    system: AcidBaseSystem,
) -> Figure:
    """繪製三合一滴定分析圖：滴定曲線、一階導數 (dpH/dV)、二階導數 (d²pH/dV²)。"""
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(9.0, 9.2), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.1, 1.1]},
    )

    v = result.volumes_ml
    titrant_lbl = "NaOH" if result.titrant_type == "base" else "HCl"

    # --- Panel 1: Titration Curve ---
    ax1.plot(v, result.ph, color="#1f77b4", linewidth=2.2, label="Rigorous Numerical pH")
    for idx, veq in enumerate(result.theoretical_veq_ml, start=1):
        ax1.axvline(
            veq, color="#7f7f7f", linestyle=":", linewidth=1.2,
            label="Theoretical $V_{eq}$" if idx == 1 else None,
        )
    for eq in eq_points:
        ax1.scatter(
            [eq.volume_ml], [eq.ph], color="#d62728", s=55, zorder=5,
            label="Detected $V_{eq}$ ($d^2\\mathrm{pH}/dV^2 = 0$)" if eq.index == 1 else None,
        )
        ax1.annotate(
            f"$V_{{eq,{eq.index}}} = {eq.volume_ml:.2f}$ mL\npH = {eq.ph:.2f}",
            xy=(eq.volume_ml, eq.ph),
            xytext=(8, -18 if eq.ph > 7 else 10),
            textcoords="offset points",
            fontsize=8.5,
            color="#b2182b",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", alpha=0.88),
        )

    # 標示各 pKa 參考線
    for k, pka in enumerate(system.pka_list, start=1):
        if 0.0 <= pka <= 14.0:
            ax1.axhline(pka, color="#2ca02c", linestyle="-.", linewidth=0.8, alpha=0.55)
            ax1.text(
                v[-1] * 0.99, pka + 0.15, f"$pK_{{a{k}}} = {pka:.2f}$",
                ha="right", va="bottom", fontsize=8, color="#2ca02c",
            )

    ax1.set_ylabel("pH", fontsize=11, fontweight="bold")
    ax1.set_ylim(-0.3, 14.3)
    ax1.set_title(
        f"Rigorous Titration Curve & Derivative Analysis: {system.formula} + {titrant_lbl}",
        fontsize=12.5, fontweight="bold", pad=10,
    )
    ax1.legend(loc="best", fontsize=8.8, framealpha=0.92)
    _style_axis(ax1)

    # --- Panel 2: First Derivative dpH/dV ---
    ax2.plot(v, dph_dv, color="#ff7f0e", linewidth=1.8, label=r"$d\mathrm{pH}/dV$")
    ax2.axhline(0.0, color="#444444", linewidth=0.7, alpha=0.6)
    for eq in eq_points:
        ax2.axvline(eq.volume_ml, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.7)
        ax2.scatter([eq.volume_ml], [eq.slope_dph_dv], color="#d62728", s=38, zorder=5)
    ax2.set_ylabel(r"$d\mathrm{pH}/dV$ ($\mathrm{mL^{-1}}$)", fontsize=10, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.8)
    _style_axis(ax2)

    # --- Panel 3: Second Derivative d²pH/dV² ---
    ax3.plot(v, d2ph_dv2, color="#9467bd", linewidth=1.6, label=r"$d^2\mathrm{pH}/dV^2$")
    ax3.axhline(0.0, color="#222222", linewidth=0.9, linestyle="-", alpha=0.7)
    for eq in eq_points:
        ax3.axvline(eq.volume_ml, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.7)
        ax3.scatter([eq.volume_ml], [0.0], color="#d62728", s=38, zorder=5)
    ax3.set_xlabel(f"Volume of {titrant_lbl} Added, $V$ (mL)", fontsize=11, fontweight="bold")
    ax3.set_ylabel(r"$d^2\mathrm{pH}/dV^2$ ($\mathrm{mL^{-2}}$)", fontsize=10, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=8.8)
    _style_axis(ax3)

    fig.tight_layout()
    return fig


def plot_species_distribution(
    system: AcidBaseSystem,
    c_a: float,
    kw: float = KW_25C,
) -> Figure:
    """繪製雙面板物種分布圖：(上) 分率圖 α-fraction；(下) 對數濃度圖 (Sillén / Hägg Diagram)。"""
    ph_grid = np.linspace(0.0, 14.0, 700)
    alphas = alpha_fractions(ph_grid, system.pka_list)
    concs = np.maximum(alphas * float(c_a), 1e-30)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 7.6), sharex=True)

    # --- Panel 1: Alpha Fractions ---
    for j in range(system.n_protons + 1):
        color = PALETTE[j % len(PALETTE)]
        ax1.plot(ph_grid, alphas[:, j], color=color, linewidth=2.2, label=system.species_labels[j])

    for k, pka in enumerate(system.pka_list, start=1):
        ax1.axvline(pka, color="#666666", linestyle=":", linewidth=1.1)
        ax1.text(
            pka, 1.03, f"$pK_{{a{k}}}={pka:.2f}$",
            ha="center", va="bottom", fontsize=8.2, color="#333333",
        )

    ax1.set_ylabel(r"Fractional Composition ($\alpha_j$)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(-0.03, 1.12)
    ax1.set_title(
        f"Species Distribution & Logarithmic Concentration Diagram: {system.formula} ($C_a = {c_a:g}$ M)",
        fontsize=12, fontweight="bold", pad=12,
    )
    ax1.legend(loc="center right", fontsize=9.2, framealpha=0.92)
    _style_axis(ax1)

    # --- Panel 2: Log C Diagram (Sillén Diagram) ---
    for j in range(system.n_protons + 1):
        color = PALETTE[j % len(PALETTE)]
        ax2.plot(ph_grid, np.log10(concs[:, j]), color=color, linewidth=2.0, label=system.species_labels[j])

    log_h = -ph_grid
    log_oh = np.log10(kw) + ph_grid
    ax2.plot(ph_grid, log_h, color="#333333", linestyle="--", linewidth=1.2, alpha=0.75, label=r"$\mathrm{H^+}$")
    ax2.plot(ph_grid, log_oh, color="#888888", linestyle="-.", linewidth=1.2, alpha=0.75, label=r"$\mathrm{OH^-}$")

    log_ca = float(np.log10(max(c_a, 1e-12)))
    ax2.set_ylim(log_ca - 8.0, max(0.2, log_ca + 1.0))
    ax2.set_xlim(0.0, 14.0)
    ax2.set_xlabel("pH", fontsize=11, fontweight="bold")
    ax2.set_ylabel(r"$\log_{10}(\mathrm{Concentration / M})$", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower center", ncol=min(4, system.n_protons + 3), fontsize=8.5, framealpha=0.92)
    _style_axis(ax2)

    fig.tight_layout()
    return fig


def plot_buffer_capacity(
    result: TitrationResult,
    system: AcidBaseSystem,
    c_a_init: float,
) -> Figure:
    """繪製雙面板緩衝容量圖：(左) 固定濃度下 β(pH) 與最佳緩衝區；(右) 滴定過程中含稀釋之 β(V)。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    # --- Left: β vs pH (constant C_a) ---
    ph_grid = np.linspace(1.0, 13.0, 600)
    beta_ph = np.asarray(
        buffer_capacity_analytical(ph_grid, c_a_init, system.pka_list, kw=result.kw),
        dtype=float,
    )
    ax1.plot(ph_grid, beta_ph, color="#1f77b4", linewidth=2.2, label=r"Van Slyke $\beta(\mathrm{pH})$")

    mid_mask = (ph_grid >= 2.0) & (ph_grid <= 12.0)
    y_cap = max(float(np.max(beta_ph[mid_mask])) * 1.35, 0.05)
    y_top = min(y_cap, float(np.max(beta_ph)) * 1.1)
    ax1.set_ylim(0.0, y_top)

    for k, pka in enumerate(system.pka_list, start=1):
        if 1.0 <= pka <= 13.0:
            ax1.axvspan(
                max(1.0, pka - 1.0), min(13.0, pka + 1.0),
                color="#2ca02c", alpha=0.12,
                label="Optimal Buffer Zone ($pK_a \\pm 1$)" if k == 1 else None,
            )
            ax1.axvline(pka, color="#2ca02c", linestyle="--", linewidth=1.0)
            beta_at_pka = float(
                buffer_capacity_analytical(pka, c_a_init, system.pka_list, kw=result.kw)
            )
            if beta_at_pka <= y_top * 0.92:
                ax1.scatter([pka], [beta_at_pka], color="#d62728", s=36, zorder=5)
                ax1.text(pka, beta_at_pka + y_top * 0.03, f"$pK_{{a{k}}}$", ha="center", fontsize=8.5, color="#b2182b")
            else:
                ax1.text(pka - 0.15, y_top * 0.92, f"$pK_{{a{k}}}$", ha="right", va="top", fontsize=8.5, color="#b2182b")
    ax1.set_xlim(1.0, 13.0)
    ax1.set_xlabel("pH", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel(r"Buffer Capacity $\beta$ ($\mathrm{M \cdot pH^{-1}}$)", fontsize=10.5, fontweight="bold")
    ax1.set_title(f"Buffer Capacity vs. pH ($C_a = {c_a_init:g}$ M)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper center", fontsize=8.5, framealpha=0.9)
    _style_axis(ax1)

    # --- Right: β vs Volume (with dilution) ---
    titrant_lbl = "NaOH" if result.titrant_type == "base" else "HCl"
    ax2.plot(result.volumes_ml, result.buffer_capacity, color="#ff7f0e", linewidth=2.2, label=r"$\beta(V)$ (with dilution)")
    for idx, veq in enumerate(result.theoretical_veq_ml, start=1):
        ax2.axvline(
            veq, color="#d62728", linestyle=":", linewidth=1.2,
            label="Equivalence Point (min $\\beta$)" if idx == 1 else None,
        )
    ax2.set_ylim(0.0, min(y_cap * 1.2, float(np.max(result.buffer_capacity)) * 1.15))
    ax2.set_xlabel(f"Volume of {titrant_lbl} Added, $V$ (mL)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel(r"Buffer Capacity $\beta$ ($\mathrm{M \cdot pH^{-1}}$)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Buffer Capacity During Titration (Diluted)", fontsize=11, fontweight="bold")
    ax2.legend(loc="best", fontsize=8.5, framealpha=0.9)
    _style_axis(ax2)

    fig.tight_layout()
    return fig


def plot_approximation_comparison(
    result: TitrationResult,
    approx: ApproximationResult,
    system: AcidBaseSystem,
    c_a_init: float,
) -> Figure:
    """繪製「嚴謹數值解 vs. 課本分段近似法」對照圖與絕對誤差分布圖。"""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.0, 6.8), sharex=True,
        gridspec_kw={"height_ratios": [1.8, 1.0]},
    )

    v = result.volumes_ml
    titrant_lbl = "NaOH" if result.titrant_type == "base" else "HCl"

    ax1.plot(v, result.ph, color="#1f77b4", linewidth=2.4, label="Exact Charge-Balance Solution")
    ax1.plot(
        v, approx.ph_approx, color="#d62728", linestyle="--", linewidth=1.8,
        label="Textbook Piecewise Approximation",
    )
    ax1.set_ylabel("pH", fontsize=11, fontweight="bold")
    ax1.set_title(
        f"Exact vs. Textbook Approximation: {system.formula} ($C_a = {c_a_init:g}$ M)",
        fontsize=12, fontweight="bold", pad=8,
    )
    ax1.legend(loc="best", fontsize=9.2, framealpha=0.92)
    _style_axis(ax1)

    ax2.plot(v, approx.abs_error, color="#d62728", linewidth=1.8, label=r"$|\mathrm{pH}_{exact} - \mathrm{pH}_{approx}|$")
    ax2.fill_between(v, 0.0, approx.abs_error, color="#d62728", alpha=0.15)
    ax2.axhline(0.1, color="#2ca02c", linestyle="--", linewidth=1.2, label="0.10 pH Error Threshold")
    ax2.set_xlabel(f"Volume of {titrant_lbl} Added, $V$ (mL)", fontsize=11, fontweight="bold")
    ax2.set_ylabel(r"Absolute Error $|\Delta\mathrm{pH}|$", fontsize=10.5, fontweight="bold")
    ax2.text(
        0.98, 0.92,
        f"Max Error = {approx.max_error:.3f} pH  |  MAE = {approx.mae:.3f} pH  |  >0.1 pH: {approx.pct_exceeding_01:.1f}%",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax2.legend(loc="upper left", fontsize=8.8)
    _style_axis(ax2)

    fig.tight_layout()
    return fig


def plot_experimental_fit(
    v_exp: np.ndarray,
    ph_exp: np.ndarray,
    fit_res: FitResult,
    titrant_type: str = "base",
    title: str = "Experimental Data Nonlinear Least-Squares Fit",
) -> Figure:
    """繪製實驗點、非線性擬合曲線與殘差分布圖。"""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.0, 7.0), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0]},
    )

    titrant_lbl = "NaOH" if titrant_type == "base" else "HCl"

    ax1.scatter(v_exp, ph_exp, color="#1f77b4", s=34, alpha=0.82, zorder=4, label="Experimental Data")
    ax1.plot(fit_res.v_smooth, fit_res.ph_smooth, color="#d62728", linewidth=2.2, zorder=3, label="Fitted Rigorous Model")

    pka_lines = "\n".join(
        f"$pK_{{a{k}}} = {val:.3f} \\pm {ci:.3f}$"
        for k, (val, ci) in enumerate(zip(fit_res.pka_fit, fit_res.pka_ci95), start=1)
    )
    info_text = (
        f"$C_a = {fit_res.c_a_fit:.5f} \\pm {fit_res.c_a_ci95:.5f}$ M\n"
        f"{pka_lines}\n"
        f"$R^2 = {fit_res.r_squared:.5f}$, RMSE = {fit_res.rmse:.4f} pH"
    )
    ax1.text(
        0.03, 0.95, info_text,
        transform=ax1.transAxes, ha="left", va="top", fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#888888", alpha=0.93),
    )
    ax1.set_ylabel("pH", fontsize=11, fontweight="bold")
    ax1.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=9.2)
    _style_axis(ax1)

    ax2.axhline(0.0, color="#333333", linewidth=1.0)
    sigma = float(np.std(fit_res.residuals))
    ax2.axhspan(-2.0 * sigma, 2.0 * sigma, color="#1f77b4", alpha=0.10, label=r"$\pm 2\sigma$ Band")
    ax2.scatter(v_exp, fit_res.residuals, color="#9467bd", s=28, alpha=0.85, label=r"Residual ($\mathrm{pH}_{exp} - \mathrm{pH}_{fit}$)")
    ax2.set_xlabel(f"Volume of {titrant_lbl} Added, $V$ (mL)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Residual (pH)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.6)
    _style_axis(ax2)

    fig.tight_layout()
    return fig


def plot_solver_benchmark(
    v_grid: np.ndarray,
    bench_summary: Dict[str, Dict[str, object]],
    single_point_histories: Optional[Dict[str, SolveResult]] = None,
) -> Figure:
    """繪製求解器效能比較圖：(左) 各滴定體積迭代次數；(右) 單點收斂殘差下降曲線。"""
    n_cols = 2 if single_point_histories else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(10.5 if n_cols == 2 else 6.5, 4.4))
    ax1 = axes[0] if n_cols == 2 else axes

    styles = {
        "Hybrid Newton-Bisection (pH)": ("#1f77b4", "-", 2.0),
        "Hybrid (Cold Start, pH=7)": ("#2ca02c", "--", 1.7),
        "Damped Newton (pH)": ("#ff7f0e", "-.", 1.6),
        "Bisection (pH)": ("#7f7f7f", ":", 1.8),
    }

    for name, (color, ls, lw) in styles.items():
        if name in bench_summary:
            iters = bench_summary[name]["iter_per_point"]
            ax1.plot(v_grid, iters, color=color, linestyle=ls, linewidth=lw, label=name)

    ax1.set_xlabel("Titrant Volume $V$ (mL)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Iterations to Converge ($\\mathrm{tol} = 10^{-12}$)", fontsize=10, fontweight="bold")
    ax1.set_title("Iterations Across Titration Curve", fontsize=11, fontweight="bold")
    ax1.legend(loc="best", fontsize=8.2, framealpha=0.92)
    _style_axis(ax1)

    if single_point_histories:
        ax2 = axes[1]
        for idx, (label, res) in enumerate(single_point_histories.items()):
            if not res.history:
                continue
            its = [h[0] for h in res.history]
            errs = [max(h[2], 1e-18) for h in res.history]
            status = "OK" if res.converged else "DIVERGED"
            ax2.semilogy(
                its, errs, marker="o", markersize=3.5, linewidth=1.8,
                color=PALETTE[idx % len(PALETTE)], label=f"{label} ({status})",
            )
        ax2.set_xlabel("Iteration Number", fontsize=10.5, fontweight="bold")
        ax2.set_ylabel(r"Charge-Balance Residual $|F(\mathrm{pH})|$ (M)", fontsize=10, fontweight="bold")
        ax2.set_title("Convergence History at Single Point", fontsize=11, fontweight="bold")
        ax2.legend(loc="best", fontsize=8.2, framealpha=0.92)
        _style_axis(ax2)

    fig.tight_layout()
    return fig
