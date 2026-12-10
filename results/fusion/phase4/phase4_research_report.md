# MARS-RL Phase 4 Research Report (`results/fusion/phase4/`)

## 1. Summary of All Required Outputs
All 10 required deliverables are saved in `results/fusion/phase4/`:
1. `diagnostic_audit.md`
2. `benchmark_metric_definitions.md`
3. `asset_selection_analysis.csv`
4. `regime_performance.csv`
5. `exposure_analysis.csv`
6. `reward_component_analysis.csv`
7. `controlled_experiment_matrix.csv`
8. `experiment_comparison.csv`
9. `pareto_analysis.csv`
10. `phase4_research_report.md`

## 2. Pareto & Benchmark-Dominance Results vs `EW-1x` (`Real 1x` Costs)
- **D1 Test:** `EXP-07` beats `EW-1x` on `3/8` metrics (`Vol 14.47% vs 16.92%`, `MaxDD -16.33% vs -21.09%`, `CVaR5`). `EW-1x` leads on `AnnRet` (`14.05% vs 10.63%`) and `Sharpe` (`0.862 vs 0.771`).
- **D2 Test:** `EXP-09` beats `EW-1x` on **`6/8` metrics** (`Sharpe 1.055 vs 0.994`, `Sortino 1.481 vs 1.443`, `MaxDD -19.5% vs -25.5%`, `Calmar 0.845 vs 0.774`, `Vol`, `CVaR5`). `EW-1x` leads on `AnnRet` (`19.75% vs 16.54%`) and `Turnover` (`0.014 vs 0.029`).
- **D3 Live:** `EXP-07` beats `EW-1x` on `3/8` metrics (`Vol 12.09% vs 15.50%`, `MaxDD -17.64% vs -20.09%`, `CVaR5`). `EW-1x` leads on `AnnRet` (`24.22% vs 16.72%`) and `Sharpe` (`1.477 vs 1.339`).

## 3. Honest Final Selection & Remaining Gaps
- **No model beats `EW-1x` on ALL 8 metrics simultaneously across D1, D2, and D3.**
- **`EXP-07` (`FastCrash + TurnoverDB`)** remains the most consistent overall MARS-RL candidate across all three datasets (`0` margin calls, `-16.3% to -20.0%` MaxDD, `0.022–0.026` turnover, `1x/2x/3x` cost resilience, and `-20.7% / -22.7%` Twin Crash generalization).
- **`EXP-09` (`Core-Anchored + Calm +0.18x`)** achieves `6/8` metric dominance on D2 Test (`Sharpe 1.055, Calmar 0.845`) but does not generalize uniformly to D1/D3.
- **Remaining Gap:** Closing the `3.4–7.5%` annualized return gap vs `EW-1x` while preserving `-16% to -19%` MaxDD requires either a non-equity hedge sleeve (e.g., `TLT`/`GLD`) or an explicit equity-index trend overlay.
