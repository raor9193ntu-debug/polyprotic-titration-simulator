"""多質子酸鹼滴定曲線與物種分布數值模擬暨實驗數據擬合系統核心套件。"""

from .database import AcidBaseSystem, SYSTEM_DATABASE, create_custom_system
from .equilibrium import (
    KW_25C,
    water_kw,
    alpha_fractions,
    mean_charge_and_variance,
    charge_balance_residual,
    charge_balance_derivative,
    buffer_capacity_analytical,
)
from .solver import (
    SolveResult,
    solve_bisection,
    solve_newton_ph,
    solve_hybrid_ph,
    solve_newton_h_space,
    benchmark_solvers,
)
from .titration import (
    TitrationResult,
    ApproximationResult,
    simulate_titration,
    textbook_approx_titration,
)
from .analysis import (
    EquivalencePoint,
    FitResult,
    numerical_derivatives,
    detect_equivalence_points,
    fit_experimental_data,
)

__all__ = [
    "AcidBaseSystem",
    "SYSTEM_DATABASE",
    "create_custom_system",
    "KW_25C",
    "water_kw",
    "alpha_fractions",
    "mean_charge_and_variance",
    "charge_balance_residual",
    "charge_balance_derivative",
    "buffer_capacity_analytical",
    "SolveResult",
    "solve_bisection",
    "solve_newton_ph",
    "solve_hybrid_ph",
    "solve_newton_h_space",
    "benchmark_solvers",
    "TitrationResult",
    "ApproximationResult",
    "simulate_titration",
    "textbook_approx_titration",
    "EquivalencePoint",
    "FitResult",
    "numerical_derivatives",
    "detect_equivalence_points",
    "fit_experimental_data",
]
