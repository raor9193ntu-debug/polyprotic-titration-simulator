"""命令列完整驗證展示與示範數據／圖表生成腳本。

執行方式：
    python main.py

功能：
1. 於 data/ 目錄產生三組具真實量測雜訊之模擬實驗 CSV 數據（磷酸、檸檬酸、醋酸）。
2. 執行所有核心模組：嚴謹滴定模擬、數值微分與當量點定位、物種分布與緩衝容量、
   課本近似法誤差比較、實驗數據非線性擬合反推、以及數值解根演算法基準測試。
3. 於 assets/ 目錄匯出 6 張高解析度圖表供 README.md 與成果展示使用。
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.database import SYSTEM_DATABASE
from src.equilibrium import KW_25C
from src.solver import (
    benchmark_solvers,
    solve_bisection,
    solve_hybrid_ph,
    solve_newton_h_space,
    solve_newton_ph,
)
from src.titration import simulate_titration, textbook_approx_titration
from src.analysis import (
    detect_equivalence_points,
    fit_experimental_data,
    numerical_derivatives,
)
from src.visualizer import (
    plot_approximation_comparison,
    plot_buffer_capacity,
    plot_experimental_fit,
    plot_solver_benchmark,
    plot_species_distribution,
    plot_titration_and_derivatives,
)


def generate_sample_datasets(data_dir: str = "data", seed: int = 42) -> None:
    """產生具真實 pH 電極量測誤差 (σ ≈ 0.03 pH) 之三組實驗示範 CSV 檔案。"""
    os.makedirs(data_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    datasets = [
        ("sample_phosphoric_acid.csv", "磷酸 (H3PO4)", 0.0985, 25.0, 0.1000, 65.0, 55, 0.03),
        ("sample_citric_acid.csv", "檸檬酸 (Citric Acid)", 0.0520, 25.0, 0.1000, 48.0, 50, 0.025),
        ("sample_acetic_acid.csv", "醋酸 (Acetic Acid)", 0.1040, 25.0, 0.1000, 40.0, 45, 0.025),
    ]

    for fname, key, ca, va, ct, vmax, n_pts, sigma in datasets:
        sys_obj = SYSTEM_DATABASE[key]
        res = simulate_titration(sys_obj, ca, va, ct, vmax, n_points=n_pts)
        ph_noisy = np.clip(res.ph + rng.normal(0.0, sigma, size=res.ph.size), 0.0, 14.0)
        df = pd.DataFrame({
            "volume_mL": np.round(res.volumes_ml, 3),
            "pH": np.round(ph_noisy, 3),
        })
        out_path = os.path.join(data_dir, fname)
        df.to_csv(out_path, index=False)
        print(f"[DATA] 已產生實驗示範數據: {out_path} ({len(df)} 筆, 真實 Ca={ca} M)")


def run_all_demos(assets_dir: str = "assets", data_dir: str = "data") -> None:
    """執行五大分析示範並輸出高解析度圖表。"""
    os.makedirs(assets_dir, exist_ok=True)
    generate_sample_datasets(data_dir=data_dir)

    print("\n" + "=" * 72)
    print("1. 多質子酸嚴謹滴定曲線與當量點數值微分分析：0.10 M H3PO4 (25 mL) + 0.10 M NaOH")
    print("=" * 72)
    h3po4 = SYSTEM_DATABASE["磷酸 (H3PO4)"]
    res_h3po4 = simulate_titration(h3po4, c_a=0.10, v_a_ml=25.0, c_t=0.10, v_t_max_ml=85.0, n_points=850)
    d1, d2 = numerical_derivatives(res_h3po4.volumes_ml, res_h3po4.ph)
    eq_pts = detect_equivalence_points(res_h3po4.volumes_ml, res_h3po4.ph, d1, d2, titrant_type="base")

    print(f"理論化學計量當量體積: {[round(x, 2) for x in res_h3po4.theoretical_veq_ml]} mL")
    for eq in eq_pts:
        print(
            f"  偵測第 {eq.index} 當量點: V_eq = {eq.volume_ml:.3f} mL, "
            f"pH = {eq.ph:.3f}, max(dpH/dV) = {eq.slope_dph_dv:.3f} mL^-1"
        )
    print("  註：第 3 當量點 (75 mL) 因 pKa3 = 12.375 過接近 pKw，受水自解離拉平而不具明顯反曲點。")

    fig1 = plot_titration_and_derivatives(res_h3po4, d1, d2, eq_pts, h3po4)
    fig1.savefig(os.path.join(assets_dir, "01_titration_derivatives_H3PO4.png"), dpi=220)
    plt.close(fig1)

    print("\n" + "=" * 72)
    print("2. 物種分布圖 (α-fraction & Log C) 與 Van Slyke 緩衝容量分析")
    print("=" * 72)
    fig2 = plot_species_distribution(h3po4, c_a=0.10, kw=KW_25C)
    fig2.savefig(os.path.join(assets_dir, "02_species_distribution_H3PO4.png"), dpi=220)
    plt.close(fig2)

    fig3 = plot_buffer_capacity(res_h3po4, h3po4, c_a_init=0.10)
    fig3.savefig(os.path.join(assets_dir, "03_buffer_capacity_H3PO4.png"), dpi=220)
    plt.close(fig3)
    print("已輸出物種分布圖與緩衝容量圖。")

    print("\n" + "=" * 72)
    print("3. 嚴謹數值解 vs. 傳統課本近似法誤差比較（案例 A：檸檬酸；案例 B：1e-4 M 稀醋酸）")
    print("=" * 72)
    citric = SYSTEM_DATABASE["檸檬酸 (Citric Acid)"]
    res_cit = simulate_titration(citric, c_a=0.05, v_a_ml=25.0, c_t=0.10, v_t_max_ml=50.0, n_points=600)
    approx_cit = textbook_approx_titration(citric, 0.05, 25.0, 0.10, res_cit)
    print(
        f"[檸檬酸 0.05 M] Max Error = {approx_cit.max_error:.3f} pH "
        f"(at V={approx_cit.max_error_volume_ml:.2f} mL), MAE = {approx_cit.mae:.3f} pH, "
        f"誤差 >0.1 pH 比例 = {approx_cit.pct_exceeding_01:.1f}%"
    )
    fig4 = plot_approximation_comparison(res_cit, approx_cit, citric, c_a_init=0.05)
    fig4.savefig(os.path.join(assets_dir, "04_approx_comparison_citric.png"), dpi=220)
    plt.close(fig4)

    acetic = SYSTEM_DATABASE["醋酸 (Acetic Acid)"]
    res_dil = simulate_titration(acetic, c_a=1e-4, v_a_ml=25.0, c_t=1e-4, v_t_max_ml=40.0, n_points=500)
    approx_dil = textbook_approx_titration(acetic, 1e-4, 25.0, 1e-4, res_dil)
    print(
        f"[稀醋酸 1e-4 M] Max Error = {approx_dil.max_error:.3f} pH "
        f"(at V={approx_dil.max_error_volume_ml:.2f} mL), MAE = {approx_dil.mae:.3f} pH, "
        f"誤差 >0.1 pH 比例 = {approx_dil.pct_exceeding_01:.1f}%"
    )

    print("\n" + "=" * 72)
    print("4. 實驗數據匯入與非線性最小平方反推未知濃度與 pKa（以檸檬酸實驗數據測試）")
    print("=" * 72)
    df_cit = pd.read_csv(os.path.join(data_dir, "sample_citric_acid.csv"))
    fit_cit = fit_experimental_data(
        df_cit["volume_mL"].to_numpy(),
        df_cit["pH"].to_numpy(),
        v_a_ml=25.0,
        c_t=0.10,
        n_protons=3,
    )
    print(f"[檸檬酸擬合] 真實 Ca=0.0520 M -> 擬合 Ca = {fit_cit.c_a_fit:.5f} ± {fit_cit.c_a_ci95:.5f} M")
    print("  真實 pKa = (3.128, 4.761, 6.396)")
    print(
        "  擬合 pKa = "
        + ", ".join(f"{v:.3f}±{c:.3f}" for v, c in zip(fit_cit.pka_fit, fit_cit.pka_ci95))
    )
    print(f"  R² = {fit_cit.r_squared:.6f}, RMSE = {fit_cit.rmse:.4f} pH")

    fig5 = plot_experimental_fit(
        df_cit["volume_mL"].to_numpy(),
        df_cit["pH"].to_numpy(),
        fit_cit,
        titrant_type="base",
        title="Nonlinear Least-Squares Fit: Citric Acid Experimental Data (n = 3)",
    )
    fig5.savefig(os.path.join(assets_dir, "05_experimental_fit_citric.png"), dpi=220)
    plt.close(fig5)

    print("\n" + "=" * 72)
    print("5. 數值解根演算法效能與收斂性基準測試（pH 空間混合法 vs 二分法 vs [H+] 空間牛頓法）")
    print("=" * 72)
    v_bench = np.linspace(0.0, 85.0, 200)
    bench = benchmark_solvers(
        c_a=0.10, v_a_ml=25.0, c_t=0.10, v_grid_ml=v_bench,
        pka_list=h3po4.pka_list, z0=0, z_init=0, titrant_type="base",
    )
    print(f"{'Solver':<30} | {'Success':>8} | {'Avg Iter':>8} | {'Max Iter':>8} | {'Max |F|':>10} | {'Time(ms)':>8}")
    print("-" * 86)
    for name, stats in bench.items():
        print(
            f"{name:<30} | {stats['success_rate_pct']:>7.1f}% | {stats['avg_iterations']:>8.2f} | "
            f"{stats['max_iterations']:>8d} | {stats['max_residual']:>10.2e} | {stats['elapsed_ms']:>8.2f}"
        )

    ca_pt = 0.10 * 25.0 / 50.0
    ct_pt = 0.10 * 25.0 / 50.0
    histories = {
        "Hybrid (pH)": solve_hybrid_ph(ca_pt, ct_pt, h3po4.pka_list, initial_guess=7.0, record_history=True),
        "Damped Newton (pH)": solve_newton_ph(ca_pt, ct_pt, h3po4.pka_list, initial_guess=7.0, record_history=True),
        "Bisection (pH)": solve_bisection(ca_pt, ct_pt, h3po4.pka_list, record_history=True),
        "Naive Newton ([H+])": solve_newton_h_space(ca_pt, ct_pt, h3po4.pka_list, initial_h=1e-7, record_history=True),
    }
    fig6 = plot_solver_benchmark(v_bench, bench, single_point_histories=histories)
    fig6.savefig(os.path.join(assets_dir, "06_solver_benchmark.png"), dpi=220)
    plt.close(fig6)
    print(f"\n所有圖表已輸出至 {assets_dir}/ 目錄。")


if __name__ == "__main__":
    run_all_demos()
