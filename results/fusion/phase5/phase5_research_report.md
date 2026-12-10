# MARS-RL Phase 5 Research Report (`results/fusion/phase5/`)

All 8 required deliverables are saved in `results/fusion/phase5/`:
- `exp09_diagnostic.md`, `asset_contribution.csv`, `regime_attribution.csv`, `turnover_attribution.csv`
- `exp10_experiment_matrix.csv`, `exp10_ablation_results.csv`, `benchmark_dominance.csv`, `phase5_research_report.md`

## 1. `EXP-10A`, `EXP-10B`, `EXP-10C` vs `EXP-09` & `EW-1x` (`Real 1x` Costs)
- **D2 Test:** `EXP-10C` (`Trend-Confirmed Calm Exposure + Deadband 0.06`) improved `EXP-09` on **Sharpe (`1.055 -> 1.071`)**, **Sortino (`1.481 -> 1.513`)**, **Calmar (`0.845 -> 0.850`)**, **MaxDD (`-19.5% -> -19.3%`)**, and **Turnover (`0.029 -> 0.024`)**, beating `EW-1x` on **`6/8` metrics** (`Sharpe`, `Sortino`, `Vol`, `MaxDD`, `Calmar`, `CVaR5`).
- **D1 Test:** `EXP-10C` improved `EXP-09` on Sharpe (`0.725 -> 0.727`), MaxDD (`-18.5% -> -17.7%`), and Calmar (`0.555 -> 0.567`), beating `EW-1x` on **`3/8` metrics** (`Vol`, `MaxDD`, `CVaR5`).
- **D3 Live:** `EXP-10C` improved `EXP-09` on Sharpe (`1.170 -> 1.186`), MaxDD (`-19.8% -> -19.1%`), and Calmar (`0.855 -> 0.882`), beating `EW-1x` on **`3/8` metrics** (`Vol`, `MaxDD`, `CVaR5`).

## 2. Honest Final Assessment
- **Full `8/8` dominance across D1, D2, and D3 is not yet achieved.** `EW-1x` still leads on `AnnRet` (`14.05% / 19.75% / 24.22%`) and `Turnover` (`0.011–0.014`), and on `D1`/`D3` Sharpe (`0.862 / 1.477`).
- **`EXP-10C`** is the strongest risk-adjusted & turnover-efficient variant on D2 (`Sharpe 1.071`), while **`EXP-07`** remains the strongest overall D1/D3 candidate (`D1 SR 0.771, MDD -16.33%`; `D3 SR 1.339, MDD -17.64%`).
