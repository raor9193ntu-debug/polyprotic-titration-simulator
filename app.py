"""多質子酸鹼滴定曲線與物種分布數值模擬暨實驗數據擬合系統 — Streamlit 互動介面。

啟動方式：
    streamlit run app.py
"""

import io
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.database import SYSTEM_DATABASE, create_custom_system
from src.equilibrium import alpha_fractions, buffer_capacity_analytical, water_kw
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


def _fig_to_png_bytes(fig: plt.Figure, dpi: int = 250) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="多質子酸鹼滴定數值模擬與實驗擬合系統",
        page_icon="🧪",
        layout="wide",
    )

    st.title("🧪 多質子酸鹼滴定曲線與物種分布數值模擬暨實驗數據擬合系統")
    st.caption(
        "基於嚴謹電荷平衡 (Charge Balance)、質量平衡 (Mass Balance) 與 pH 空間混合牛頓–二分演算法，"
        "提供任意 n 元酸鹼模擬、當量點自動定位、物種分布、近似誤差評估與實驗數據反推。"
    )

    # =========================================================================
    # Sidebar: 化學體系與滴定條件設定
    # =========================================================================
    st.sidebar.header("⚙️ 滴定體系參數設定")

    mode = st.sidebar.radio("選擇酸鹼系統來源", ["內建化學資料庫", "自訂 n 元酸鹼系統"])

    if mode == "內建化學資料庫":
        sys_key = st.sidebar.selectbox("選擇待測物體系", list(SYSTEM_DATABASE.keys()), index=0)
        system = SYSTEM_DATABASE[sys_key]
        st.sidebar.info(
            f"**{system.name}**\n\n"
            f"- $pK_a$: `{', '.join(f'{x:.3f}' for x in system.pka_list)}`\n"
            f"- 初始／完全質子化電荷: $z_{{init}}={system.z_init},\\ z_0={system.z0}$\n"
            f"- {system.description}"
        )
    else:
        custom_name = st.sidebar.text_input("系統名稱", value="自訂三元酸")
        pka_str = st.sidebar.text_input("輸入各階 pKa（以逗號分隔）", value="2.5, 6.8, 11.2")
        try:
            pka_vals = [float(s.strip()) for s in pka_str.split(",") if s.strip()]
            n_c = len(pka_vals)
        except ValueError:
            st.sidebar.error("pKa 格式錯誤，請輸入以逗號分隔的數字。")
            return
        z0 = st.sidebar.number_input("完全質子化電荷 z₀", min_value=-2, max_value=4, value=0, step=1)
        z_init = st.sidebar.number_input(
            "初始物種電荷 z_init", min_value=int(z0 - n_c), max_value=int(z0), value=0, step=1
        )
        default_t = st.sidebar.selectbox(
            "預設滴定劑", ["base", "acid"],
            format_func=lambda x: "強鹼 (NaOH)" if x == "base" else "強酸 (HCl)",
        )
        try:
            system = create_custom_system(
                custom_name, pka_vals, z0=int(z0), z_init=int(z_init), default_titrant=default_t
            )
        except ValueError as err:
            st.sidebar.error(str(err))
            return

    st.sidebar.markdown("---")
    titrant_idx = 0 if system.default_titrant == "base" else 1
    titrant_type = st.sidebar.selectbox(
        "滴定劑種類",
        ["base", "acid"],
        index=titrant_idx,
        format_func=lambda x: "強鹼 (NaOH)" if x == "base" else "強酸 (HCl)",
    )

    col_s1, col_s2 = st.sidebar.columns(2)
    c_a = col_s1.number_input("待測物濃度 Ca (M)", min_value=1e-6, max_value=5.0, value=0.10, format="%.5f")
    v_a = col_s2.number_input("待測物體積 Va (mL)", min_value=1.0, max_value=500.0, value=25.0, step=5.0)

    col_s3, col_s4 = st.sidebar.columns(2)
    c_t = col_s3.number_input("滴定劑濃度 Ct (M)", min_value=1e-6, max_value=5.0, value=0.10, format="%.5f")

    suggested_vmax = max(20.0, round(c_a * v_a / c_t * (system.stoichiometric_equivalents + 0.6), 1))
    v_max = col_s4.number_input("最大滴定體積 (mL)", min_value=1.0, max_value=500.0, value=float(suggested_vmax), step=5.0)

    temp_c = st.sidebar.slider("溶液溫度 (°C，自動修正 Kw)", min_value=0.0, max_value=80.0, value=25.0, step=1.0)
    kw = water_kw(temp_c)
    st.sidebar.caption(f"當前 $K_w = {kw:.3e}$ ($\\mathrm{{p}}K_w = {-np.log10(kw):.3f}$)")
    n_points = st.sidebar.slider("模擬網格解析度 (點數)", min_value=200, max_value=1500, value=600, step=100)

    # 執行主力滴定模擬
    result = simulate_titration(
        system=system,
        c_a=c_a,
        v_a_ml=v_a,
        c_t=c_t,
        v_t_max_ml=v_max,
        n_points=n_points,
        titrant_type=titrant_type,
        kw=kw,
    )
    d1, d2 = numerical_derivatives(result.volumes_ml, result.ph)
    eq_points = detect_equivalence_points(result.volumes_ml, result.ph, d1, d2, titrant_type=titrant_type)

    # =========================================================================
    # 五大功能分頁
    # =========================================================================
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 滴定曲線與當量點",
        "🧬 物種分布與緩衝容量",
        "⚖️ 嚴謹解 vs. 課本近似",
        "🔬 實驗數據非線性擬合",
        "⚡ 數值演算法基準驗證",
    ])

    # -------------------------------------------------------------------------
    # Tab 1: 滴定曲線與當量點分析
    # -------------------------------------------------------------------------
    with tab1:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("初始 pH (V = 0)", f"{result.ph[0]:.3f}")
        m2.metric("終點 pH", f"{result.ph[-1]:.3f}")
        m3.metric("偵測當量點數", f"{len(eq_points)} / {len(result.theoretical_veq_ml)}")
        m4.metric("平均求解迭代次數", f"{np.mean(result.iterations):.2f} 次")

        fig_tit = plot_titration_and_derivatives(result, d1, d2, eq_points, system)
        st.pyplot(fig_tit)
        png_tit = _fig_to_png_bytes(fig_tit)
        plt.close(fig_tit)

        c_dl1, c_dl2 = st.columns(2)
        c_dl1.download_button(
            "📥 下載高解析度圖表 (PNG)",
            data=png_tit,
            file_name=f"titration_{system.formula}.png",
            mime="image/png",
        )
        export_df = pd.DataFrame({
            "volume_mL": result.volumes_ml,
            "pH": result.ph,
            "dpH_dV": d1,
            "d2pH_dV2": d2,
            "buffer_capacity_M_per_pH": result.buffer_capacity,
        })
        c_dl2.download_button(
            "📥 下載模擬數據表 (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"titration_data_{system.formula}.csv",
            mime="text/csv",
        )

        st.subheader("自動定位當量點摘要")
        if eq_points:
            eq_df = pd.DataFrame([
                {
                    "當量點序號": f"V_eq,{eq.index}",
                    "數值偵測體積 (mL)": round(eq.volume_ml, 3),
                    "當量點 pH": round(eq.ph, 3),
                    "最大斜率 dpH/dV (mL⁻¹)": round(eq.slope_dph_dv, 3),
                }
                for eq in eq_points
            ])
            st.dataframe(eq_df, hide_index=True, use_container_width=True)
        else:
            st.warning("在目前體積範圍與靈敏度下未偵測到明顯反曲突躍點（可能濃度極稀、滴定體積不足或 pKa 過於接近）。")

        if result.theoretical_veq_ml:
            st.caption(
                "理論化學計量當量體積："
                + "、".join(f"$V_{{eq,{k}}} = {v:.2f}$ mL" for k, v in enumerate(result.theoretical_veq_ml, start=1))
            )

    # -------------------------------------------------------------------------
    # Tab 2: 物種分布與緩衝容量
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader("物種分布圖 (α-fraction) 與對數濃度圖 (Sillén Diagram)")
        fig_sp = plot_species_distribution(system, c_a=c_a, kw=kw)
        st.pyplot(fig_sp)
        png_sp = _fig_to_png_bytes(fig_sp)
        plt.close(fig_sp)
        st.download_button(
            "📥 下載物種分布圖 (PNG)",
            data=png_sp,
            file_name=f"species_distribution_{system.formula}.png",
            mime="image/png",
        )

        st.markdown("---")
        st.subheader("互動式單點 pH 物種比例查詢")
        query_ph = st.slider("拖曳選擇指定 pH 值", min_value=0.0, max_value=14.0, value=7.0, step=0.05)
        alphas_q = alpha_fractions(query_ph, system.pka_list)
        beta_q = float(buffer_capacity_analytical(query_ph, c_a, system.pka_list, kw=kw))
        q_df = pd.DataFrame({
            "物種": [lbl.replace("$", "").replace("\\mathrm{", "").replace("}", "") for lbl in system.species_labels],
            "莫耳分率 α_j": [f"{a:.5f}" for a in alphas_q],
            "百分比 (%)": [f"{100.0 * a:.2f}%" for a in alphas_q],
            "濃度 (M)": [f"{a * c_a:.4e}" for a in alphas_q],
        })
        st.dataframe(q_df, hide_index=True, use_container_width=True)
        st.info(f"在 **pH = {query_ph:.2f}** 時，精確 Van Slyke 緩衝容量 $\\beta = {beta_q:.5f}\\ \\mathrm{{M\\cdot pH^{{-1}}}}$。")

        st.markdown("---")
        st.subheader("緩衝容量曲線 (Buffer Capacity, β)")
        fig_buf = plot_buffer_capacity(result, system, c_a_init=c_a)
        st.pyplot(fig_buf)
        png_buf = _fig_to_png_bytes(fig_buf)
        plt.close(fig_buf)
        st.download_button(
            "📥 下載緩衝容量圖 (PNG)",
            data=png_buf,
            file_name=f"buffer_capacity_{system.formula}.png",
            mime="image/png",
        )

    # -------------------------------------------------------------------------
    # Tab 3: 嚴謹數值解 vs. 傳統課本近似法誤差比較
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader("嚴謹電荷平衡數值解 vs. 課本分段近似公式")
        st.write(
            "本模式檢驗傳統課本簡化公式（弱酸 $\\sqrt{K_a C_a}$、Henderson-Hasselbalch 緩衝公式、"
            "兩性中間點 $\\frac{1}{2}(pK_{a,k}+pK_{a,k+1})$）在低濃度、相鄰 $pK_a$ 過近或當量點附近的誤差失效區間。"
        )
        approx_res = textbook_approx_titration(system, c_a, v_a, c_t, result)
        a1, a2, a3 = st.columns(3)
        a1.metric("最大絕對誤差 Max |ΔpH|", f"{approx_res.max_error:.3f} pH", f"位於 V = {approx_res.max_error_volume_ml:.2f} mL")
        a2.metric("平均絕對誤差 (MAE)", f"{approx_res.mae:.3f} pH")
        a3.metric("誤差超過 0.1 pH 比例", f"{approx_res.pct_exceeding_01:.1f}%")

        fig_ap = plot_approximation_comparison(result, approx_res, system, c_a_init=c_a)
        st.pyplot(fig_ap)
        png_ap = _fig_to_png_bytes(fig_ap)
        plt.close(fig_ap)
        st.download_button(
            "📥 下載近似誤差比較圖 (PNG)",
            data=png_ap,
            file_name=f"approx_comparison_{system.formula}.png",
            mime="image/png",
        )

    # -------------------------------------------------------------------------
    # Tab 4: 實驗數據匯入與非線性迴歸反推
    # -------------------------------------------------------------------------
    with tab4:
        st.subheader("實驗滴定數據匯入與非線性最小平方擬合")
        st.write(
            "上傳包含滴定體積 (`volume_mL`) 與實測 pH (`pH`) 之 CSV 檔案，或直接載入內建示範實驗數據，"
            "程式將自動反推未知樣品的準確濃度 $C_a$ 與各階 $pK_a$（含 95% 信賴區間與殘差分析）。"
        )

        data_src = st.radio(
            "數據來源",
            ["載入內建示範實驗 CSV", "上傳自行量測之 CSV 檔案"],
            horizontal=True,
        )

        exp_df = None
        default_n = 3
        default_va_fit = 25.0
        default_ct_fit = 0.10

        if data_src == "載入內建示範實驗 CSV":
            sample_map = {
                "檸檬酸實驗數據 (三質子酸, 真實 Ca=0.0520 M)": ("data/sample_citric_acid.csv", 3),
                "磷酸實驗數據 (三質子酸, 真實 Ca=0.0985 M)": ("data/sample_phosphoric_acid.csv", 3),
                "醋酸實驗數據 (單質子酸, 真實 Ca=0.1040 M)": ("data/sample_acetic_acid.csv", 1),
            }
            chosen_sample = st.selectbox("選擇內建實驗數據組", list(sample_map.keys()))
            sample_path, default_n = sample_map[chosen_sample]
            if os.path.exists(sample_path):
                exp_df = pd.read_csv(sample_path)
            else:
                st.error(f"找不到示範檔案 `{sample_path}`，請先執行 `python main.py` 生成示範數據。")
        else:
            uploaded = st.file_uploader("上傳實驗 CSV 檔（需含 volume_mL 與 pH 欄位）", type=["csv"])
            if uploaded is not None:
                exp_df = pd.read_csv(uploaded)

        if exp_df is not None:
            with st.expander("檢視原始實驗數據表", expanded=False):
                st.dataframe(exp_df, use_container_width=True)

            cols = list(exp_df.columns)
            fc1, fc2, fc3, fc4, fc5 = st.columns(5)
            v_col = fc1.selectbox("體積欄位 (mL)", cols, index=0)
            ph_col = fc2.selectbox("pH 欄位", cols, index=min(1, len(cols) - 1))
            fit_va = fc3.number_input("實驗樣品體積 Va (mL)", min_value=0.5, max_value=500.0, value=default_va_fit)
            fit_ct = fc4.number_input("滴定劑濃度 Ct (M)", min_value=1e-4, max_value=5.0, value=default_ct_fit, format="%.4f")
            fit_n = fc5.number_input("未知酸質子數 n", min_value=1, max_value=4, value=default_n, step=1)

            if st.button("🚀 執行非線性最小平方擬合", type="primary"):
                with st.spinner("正在透過多起點 Trust-Region Reflective 演算法擬合嚴謹平衡模型..."):
                    fit_res = fit_experimental_data(
                        v_exp=exp_df[v_col].to_numpy(dtype=float),
                        ph_exp=exp_df[ph_col].to_numpy(dtype=float),
                        v_a_ml=fit_va,
                        c_t=fit_ct,
                        n_protons=int(fit_n),
                        kw=kw,
                    )

                r1, r2, r3 = st.columns(3)
                r1.metric("推估樣品濃度 Ca", f"{fit_res.c_a_fit:.5f} M", f"± {fit_res.c_a_ci95:.5f} M (95% CI)")
                r2.metric("判定係數 R²", f"{fit_res.r_squared:.6f}")
                r3.metric("均方根誤差 RMSE", f"{fit_res.rmse:.4f} pH")

                pka_rows = [
                    {
                        "參數": f"pKa{k}",
                        "擬合估計值": f"{val:.3f}",
                        "95% 信賴區間 (±)": f"{ci:.3f}",
                    }
                    for k, (val, ci) in enumerate(zip(fit_res.pka_fit, fit_res.pka_ci95), start=1)
                ]
                st.dataframe(pd.DataFrame(pka_rows), hide_index=True, use_container_width=True)

                fig_fit = plot_experimental_fit(
                    exp_df[v_col].to_numpy(dtype=float),
                    exp_df[ph_col].to_numpy(dtype=float),
                    fit_res,
                    titrant_type="base",
                )
                st.pyplot(fig_fit)
                png_fit = _fig_to_png_bytes(fig_fit)
                plt.close(fig_fit)
                st.download_button(
                    "📥 下載實驗擬合與殘差圖 (PNG)",
                    data=png_fit,
                    file_name="experimental_fit_result.png",
                    mime="image/png",
                )

    # -------------------------------------------------------------------------
    # Tab 5: 數值演算法效能與收斂性驗證
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader("解根演算法基準測試：pH 空間混合法 vs. 二分法 vs. [H⁺] 空間牛頓法")
        st.write(
            "驗證為何將變數轉換為 $x = \\mathrm{pH}$ 並搭配解析導數 $F'(\\mathrm{pH}) = -\\beta < 0$ "
            "能同時兼具 **100% 收斂保證** 與 **二次收斂速度**；相對地，直接對 $[\\mathrm{H}^+]$ "
            "執行牛頓法因橫跨 14 個數量級而極易越界至負濃度發散。"
        )
        v_bench = np.linspace(0.0, v_max, 180)
        bench = benchmark_solvers(
            c_a=c_a, v_a_ml=v_a, c_t=c_t, v_grid_ml=v_bench,
            pka_list=system.pka_list, z0=system.z0, z_init=system.z_init,
            titrant_type=titrant_type, kw=kw,
        )

        bench_rows = [
            {
                "演算法": name,
                "收斂成功率": f"{stats['success_rate_pct']:.1f}% ({stats['converged_count']}/{stats['total_points']})",
                "平均迭代次數": f"{stats['avg_iterations']:.2f}",
                "最大迭代次數": stats["max_iterations"],
                "最大電荷殘差 |F| (M)": f"{stats['max_residual']:.2e}" if np.isfinite(stats["max_residual"]) else "N/A",
                "總耗時 (ms)": f"{stats['elapsed_ms']:.2f}",
            }
            for name, stats in bench.items()
        ]
        st.dataframe(pd.DataFrame(bench_rows), hide_index=True, use_container_width=True)

        v_probe = result.theoretical_veq_ml[0] if result.theoretical_veq_ml else 0.5 * v_max
        ca_p = c_a * v_a / (v_a + v_probe)
        ct_p = c_t * v_probe / (v_a + v_probe)
        histories = {
            "Hybrid (pH)": solve_hybrid_ph(ca_p, ct_p, system.pka_list, system.z0, system.z_init, titrant_type, kw, initial_guess=7.0, record_history=True),
            "Damped Newton (pH)": solve_newton_ph(ca_p, ct_p, system.pka_list, system.z0, system.z_init, titrant_type, kw, initial_guess=7.0, record_history=True),
            "Bisection (pH)": solve_bisection(ca_p, ct_p, system.pka_list, system.z0, system.z_init, titrant_type, kw, record_history=True),
            "Naive Newton ([H+])": solve_newton_h_space(ca_p, ct_p, system.pka_list, system.z0, system.z_init, titrant_type, kw, initial_h=1e-7, record_history=True),
        }
        fig_bench = plot_solver_benchmark(v_bench, bench, single_point_histories=histories)
        st.pyplot(fig_bench)
        plt.close(fig_bench)


if __name__ == "__main__":
    main()
