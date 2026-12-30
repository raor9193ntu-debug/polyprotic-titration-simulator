"""自動化單元測試與物理／數學嚴謹性驗證套件。

執行方式：
    python -m unittest discover -s tests -v
"""

import unittest
import numpy as np
from scipy.optimize import brentq

from src.database import SYSTEM_DATABASE, create_custom_system
from src.equilibrium import (
    KW_25C,
    alpha_fractions,
    buffer_capacity_analytical,
    charge_balance_derivative,
    charge_balance_residual,
    water_kw,
)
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class TestEquilibriumPhysics(unittest.TestCase):
    """驗證熱力學與平衡方程式之數學性質。"""

    def test_alpha_fractions_sum_to_one_and_cross_at_pka(self):
        h3po4 = SYSTEM_DATABASE["磷酸 (H3PO4)"]
        phs = np.linspace(-2.0, 16.0, 200)
        alphas = alpha_fractions(phs, h3po4.pka_list)
        # 任意 pH 下分率總和必須精確等於 1，且無 NaN/Inf
        self.assertTrue(np.all(np.isfinite(alphas)))
        np.testing.assert_allclose(np.sum(alphas, axis=1), 1.0, atol=1e-14)

        # 在 pH = pKa_k 時，相鄰兩物種分率必須精確相等 (α_{k-1} == α_k)
        for k, pka in enumerate(h3po4.pka_list, start=1):
            a = alpha_fractions(pka, h3po4.pka_list)
            self.assertAlmostEqual(a[k - 1], a[k], places=12)

    def test_alpha_fractions_no_overflow_high_order(self):
        # 測試高元酸 (n = 8) 在極端 pH = -10 與 pH = 25 下仍無溢位
        pkas = [1.0, 2.5, 4.0, 5.5, 7.0, 8.5, 10.0, 12.0]
        for ph in [-10.0, 0.0, 7.0, 14.0, 25.0]:
            a = alpha_fractions(ph, pkas)
            self.assertTrue(np.all(np.isfinite(a)))
            self.assertAlmostEqual(float(np.sum(a)), 1.0, places=13)

    def test_analytical_derivative_matches_finite_difference(self):
        h3po4 = SYSTEM_DATABASE["磷酸 (H3PO4)"]
        eps = 1e-6
        for ph in [1.5, 2.148, 4.7, 7.198, 10.0, 12.375]:
            f_plus = charge_balance_residual(ph + eps, 0.1, 0.05, h3po4.pka_list)
            f_minus = charge_balance_residual(ph - eps, 0.1, 0.05, h3po4.pka_list)
            fd = (f_plus - f_minus) / (2.0 * eps)
            exact = charge_balance_derivative(ph, 0.1, h3po4.pka_list)
            self.assertLess(exact, 0.0)  # 嚴格單調遞減
            self.assertAlmostEqual(exact, fd, delta=max(1e-7, abs(exact) * 1e-6))

    def test_monoprotic_van_slyke_buffer_capacity(self):
        # 對一元酸在 pH = pKa 處，Van Slyke 緩衝容量 = 2.302585 * ([H+] + [OH-] + C_a / 4)
        pka = 4.757
        ca = 0.10
        beta = buffer_capacity_analytical(pka, ca, [pka], kw=KW_25C)
        h = 10.0 ** (-pka)
        expected = np.log(10.0) * (h + KW_25C / h + ca * 0.25)
        self.assertAlmostEqual(beta, expected, places=12)

    def test_water_kw_temperature(self):
        self.assertEqual(water_kw(25.0), 1.0e-14)
        self.assertGreater(water_kw(37.0), water_kw(25.0))
        self.assertLess(water_kw(10.0), water_kw(25.0))


class TestSolversAndCrossValidation(unittest.TestCase):
    """驗證自主求解器與 SciPy brentq、經典教科書解析解之一致性。"""

    def test_hybrid_matches_scipy_brentq_across_all_systems(self):
        for name, sys_obj in SYSTEM_DATABASE.items():
            for ct in [0.0, 0.03, 0.05, 0.10, 0.18]:
                res_hyb = solve_hybrid_ph(
                    0.05, ct, sys_obj.pka_list, sys_obj.z0, sys_obj.z_init, sys_obj.default_titrant
                )
                res_bis = solve_bisection(
                    0.05, ct, sys_obj.pka_list, sys_obj.z0, sys_obj.z_init, sys_obj.default_titrant
                )
                ref_ph = brentq(
                    lambda x: charge_balance_residual(
                        x, 0.05, ct, sys_obj.pka_list, sys_obj.z0, sys_obj.z_init, sys_obj.default_titrant
                    ),
                    -2.0, 16.0, xtol=1e-13,
                )
                self.assertTrue(res_hyb.converged, f"{name} hybrid failed at ct={ct}")
                self.assertTrue(res_bis.converged, f"{name} bisection failed at ct={ct}")
                self.assertAlmostEqual(res_hyb.ph, ref_ph, places=10, msg=f"{name} mismatch")
                self.assertAlmostEqual(res_bis.ph, ref_ph, places=10, msg=f"{name} bis mismatch")
                # 混合法迭代次數遠少於純二分法
                self.assertLess(res_hyb.iterations, res_bis.iterations)

    def test_classic_textbook_benchmark_values(self):
        # 1) 0.10 M 醋酸 (pKa=4.757) 初始 pH 精確值約 2.881
        acetic = SYSTEM_DATABASE["醋酸 (Acetic Acid)"]
        r0 = solve_hybrid_ph(0.10, 0.0, acetic.pka_list)
        self.assertAlmostEqual(r0.ph, 2.881, places=2)

        # 2) 0.10 M 醋酸 + 等量 0.10 M NaOH (稀釋至 0.05 M CH3COONa) 當量點 pH 約 8.728
        r_eq = solve_hybrid_ph(0.05, 0.05, acetic.pka_list)
        self.assertAlmostEqual(r_eq.ph, 8.728, places=2)

        # 3) 0.10 M 氨水 (pKa=9.245) 初始 pH 約 11.12
        nh3 = SYSTEM_DATABASE["氨水 (NH3, 強酸滴定)"]
        r_nh3 = solve_hybrid_ph(0.10, 0.0, nh3.pka_list, z0=nh3.z0, z_init=nh3.z_init, titrant_type="acid")
        self.assertAlmostEqual(r_nh3.ph, 11.12, places=2)

        # 4) 甘胺酸兩性離子：在 0.05 M 時因 Ka1/C ≈ 0.089 不可忽略，
        # 嚴謹值應精確吻合完整兩性公式 [H+] = sqrt((Ka1*Ka2*C + Ka1*Kw)/(Ka1 + C)) ≈ 6.082，
        # 而高濃度極限下才收斂至簡化等電點 pI = (2.350 + 9.778) / 2 = 6.064
        gly = SYSTEM_DATABASE["甘胺酸鹽酸鹽 (Glycine·HCl)"]
        r_pi_005 = solve_hybrid_ph(0.05, 0.05, gly.pka_list, z0=gly.z0, z_init=gly.z_init, titrant_type="base")
        ka1, ka2 = 10.0 ** (-2.350), 10.0 ** (-9.778)
        h_ampholyte_exact = np.sqrt((ka1 * ka2 * 0.05 + ka1 * KW_25C) / (ka1 + 0.05))
        self.assertAlmostEqual(r_pi_005.ph, -np.log10(h_ampholyte_exact), places=3)
        r_pi_high = solve_hybrid_ph(10.0, 10.0, gly.pka_list, z0=gly.z0, z_init=gly.z_init, titrant_type="base")
        self.assertAlmostEqual(r_pi_high.ph, 6.064, places=3)

        # 5) 0.10 M 碳酸鈉 (Na2CO3) 初始 pH 約 11.654
        na2co3 = SYSTEM_DATABASE["碳酸鈉 (Na2CO3, 強酸滴定)"]
        r_co3 = solve_hybrid_ph(0.10, 0.0, na2co3.pka_list, z0=na2co3.z0, z_init=na2co3.z_init, titrant_type="acid")
        self.assertAlmostEqual(r_co3.ph, 11.654, places=2)

    def test_benchmark_shows_hybrid_superiority(self):
        h3po4 = SYSTEM_DATABASE["磷酸 (H3PO4)"]
        v = np.linspace(0.0, 80.0, 60)
        bench = benchmark_solvers(0.10, 25.0, 0.10, v, h3po4.pka_list)
        self.assertEqual(bench["Hybrid Newton-Bisection (pH)"]["success_rate_pct"], 100.0)
        self.assertLess(
            bench["Hybrid Newton-Bisection (pH)"]["avg_iterations"],
            bench["Bisection (pH)"]["avg_iterations"] * 0.3,
        )
        # 對照組：線性 [H+] 空間牛頓法預期無法 100% 收斂
        self.assertLess(bench["Naive Newton ([H+] space)"]["success_rate_pct"], 100.0)


class TestAnalysisAndFitting(unittest.TestCase):
    """驗證數值微分、當量點偵測、近似比較與實驗數據擬合反推。"""

    def test_equivalence_point_detection_h3po4_and_na2co3(self):
        # 磷酸：應精準偵測到 V_eq1 = 25.0 mL 與 V_eq2 = 50.0 mL
        h3po4 = SYSTEM_DATABASE["磷酸 (H3PO4)"]
        res = simulate_titration(h3po4, 0.10, 25.0, 0.10, 80.0, n_points=800)
        d1, d2 = numerical_derivatives(res.volumes_ml, res.ph)
        eqs = detect_equivalence_points(res.volumes_ml, res.ph, d1, d2, titrant_type="base")
        self.assertEqual(len(eqs), 2)
        self.assertAlmostEqual(eqs[0].volume_ml, 25.0, delta=0.15)
        self.assertAlmostEqual(eqs[1].volume_ml, 50.0, delta=0.15)

        # 碳酸鈉 (強酸滴定)：應偵測到 V_eq1 = 25.0 mL 與 V_eq2 = 50.0 mL
        na2co3 = SYSTEM_DATABASE["碳酸鈉 (Na2CO3, 強酸滴定)"]
        res_b = simulate_titration(na2co3, 0.10, 25.0, 0.10, 65.0, n_points=650)
        d1_b, d2_b = numerical_derivatives(res_b.volumes_ml, res_b.ph)
        eqs_b = detect_equivalence_points(res_b.volumes_ml, res_b.ph, d1_b, d2_b, titrant_type="acid")
        self.assertEqual(len(eqs_b), 2)
        self.assertAlmostEqual(eqs_b[0].volume_ml, 25.0, delta=0.15)
        self.assertAlmostEqual(eqs_b[1].volume_ml, 50.0, delta=0.15)

    def test_textbook_approx_error_on_dilute_acid(self):
        acetic = SYSTEM_DATABASE["醋酸 (Acetic Acid)"]
        res = simulate_titration(acetic, 1e-5, 25.0, 1e-5, 40.0, n_points=300)
        approx = textbook_approx_titration(acetic, 1e-5, 25.0, 1e-5, res)
        # 極稀醋酸 (1e-5 M) 傳統近似必出現大誤差 (> 0.5 pH)
        self.assertGreater(approx.max_error, 0.5)

    def test_experimental_fitting_recovers_true_parameters(self):
        rng = np.random.default_rng(123)
        # 案例 1：三元檸檬酸（無提供初始猜測，全自動反推！）
        citric = SYSTEM_DATABASE["檸檬酸 (Citric Acid)"]
        true_ca = 0.052
        sim = simulate_titration(citric, true_ca, 25.0, 0.10, 48.0, n_points=50)
        ph_noisy = sim.ph + rng.normal(0.0, 0.02, size=sim.ph.size)
        fit = fit_experimental_data(sim.volumes_ml, ph_noisy, v_a_ml=25.0, c_t=0.10, n_protons=3)
        self.assertTrue(fit.success)
        self.assertGreater(fit.r_squared, 0.998)
        self.assertAlmostEqual(fit.c_a_fit, true_ca, delta=0.002)
        for est, true_val in zip(fit.pka_fit, citric.pka_list):
            self.assertAlmostEqual(est, true_val, delta=0.15)

        # 案例 2：一元醋酸
        acetic = SYSTEM_DATABASE["醋酸 (Acetic Acid)"]
        sim_a = simulate_titration(acetic, 0.105, 25.0, 0.10, 40.0, n_points=45)
        ph_noisy_a = sim_a.ph + rng.normal(0.0, 0.02, size=sim_a.ph.size)
        fit_a = fit_experimental_data(sim_a.volumes_ml, ph_noisy_a, v_a_ml=25.0, c_t=0.10, n_protons=1)
        self.assertTrue(fit_a.success)
        self.assertAlmostEqual(fit_a.c_a_fit, 0.105, delta=0.002)
        self.assertAlmostEqual(fit_a.pka_fit[0], 4.757, delta=0.08)

    def test_custom_system_and_all_visualizers_run_cleanly(self):
        custom = create_custom_system("Test Acid", [3.0, 7.5])
        res = simulate_titration(custom, 0.08, 25.0, 0.10, 50.0, n_points=200)
        d1, d2 = numerical_derivatives(res.volumes_ml, res.ph)
        eqs = detect_equivalence_points(res.volumes_ml, res.ph, d1, d2)
        approx = textbook_approx_titration(custom, 0.08, 25.0, 0.10, res)

        figs = [
            plot_titration_and_derivatives(res, d1, d2, eqs, custom),
            plot_species_distribution(custom, 0.08),
            plot_buffer_capacity(res, custom, 0.08),
            plot_approximation_comparison(res, approx, custom, 0.08),
        ]
        for fig in figs:
            self.assertIsNotNone(fig)
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
