"""분석: lift · bootstrap 신뢰구간 · 가설(H1~H5)별 비교표."""
from .lift import (
    BASELINE, broadcast_s0, budget_table, lift_table, model_contrast, noise_trend, sign_stability,
)
from .report import TABLES, analyze_frame, analyze_run, render_markdown
from .stats import N_BOOT, SEED, bootstrap_mean_ci, mcnemar_exact, sign_of

__all__ = [
    "BASELINE", "N_BOOT", "SEED", "TABLES", "analyze_frame", "analyze_run", "bootstrap_mean_ci", "broadcast_s0",
    "budget_table", "lift_table", "mcnemar_exact", "model_contrast", "noise_trend", "render_markdown",
    "sign_of", "sign_stability",
]
