# MARS-RL Phase 6 Research Report (`results/fusion/phase6/`)

All Phase 6 deliverables are saved in `results/fusion/phase6/`:
- `asset_attribution.csv`, `alpha_signal_analysis.csv`, `exp11_comparison.csv`, `benchmark_dominance.csv`, `phase6_report.md`

## Key Results (`Real 1x` Costs)
- **D2 Test:** **`EXP-11B` (Risk-Adjusted Momentum)** achieved **`Sharpe = 1.226`** (vs `EW-1x` `0.994`), **`Calmar = 0.926`** (vs `0.774`), **`MaxDD = -20.88%`** (vs `-25.50%`), and **`AnnRet = 19.34%`** (vs `19.75%`), beating `EW-1x` on **`6/8` metrics** with `0` margin calls.
- **D3 Live:** **`EXP-11C` (Trend-Aware Core)** achieved **`AnnRet = 21.83%`**, **`Sharpe = 1.380`**, **`Calmar = 1.143`**, **`MaxDD = -19.10%`**, and **`Turnover = 0.014`** (matching `EW-1x`), with `0` margin calls.
- **D1 Test:** `EXP-11A` (`0.752` Sharpe, `-19.50%` MaxDD) and `EXP-07` (`0.771` Sharpe, `-16.33%` MaxDD) beat `EW-1x` on **`3/8` metrics** (`Vol`, `MaxDD`, `CVaR5`).
- **Honest Conclusion:** Full `8/8` dominance across all three datasets simultaneously is not yet achieved; `EW-1x` remains ahead on D1/D3 Sharpe (`0.862 / 1.477`) and raw `AnnRet` (`14.05% / 24.22%`).
