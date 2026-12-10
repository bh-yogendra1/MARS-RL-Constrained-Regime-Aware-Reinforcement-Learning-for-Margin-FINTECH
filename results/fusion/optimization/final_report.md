# MARS-Fusion Optimization Final Report (`results/fusion/optimization/`)

## 1. What Was Wrong With the Original Model (`EXP-00`)
Phase 1 & Phase 2 diagnostics (`exposure_diagnostics.csv`, `turnover_diagnostics.csv`, `crash_diagnostics.csv`) identified five concrete bottlenecks:
1. **CVaR Key Mismatch:** `MarsMetaEnv.step()` read `info.get("port_ret", 0.0)`, whereas `MarginTradingEnv` emits `info["lr"]`, causing the CVaR tail penalty to receive `0.0` on every step.
2. **Reward Scale Mismatch:** `MarginTradingEnv` scaled returns by `100.0 * lr` (`~+0.05/day`) and drawdown excess by `mu_dd * 100.0 * dd_ex` (`-6.0/day`), keeping `ppo_raw_lev` flat at `1.05x–1.11x` across all regimes.
3. **Bull-Market Over-Throttling:** `_apply_regime_risk_controls` intervened on `16.3%` of D2 Bull days and `19.6%` of D3 Bull days.
4. **Excessive Daily Rebalancing:** Rebalanced `94%–99%` of trading days (`766/775` D1, `731/775` D2, `849/875` D3) due to daily EMA micro-changes, costing `$3,340–$4,639` in frictions.
5. **Slow Crash Detection:** Twin Crash detection delay ranged from `32` to `121` days, allowing `~20%` losses before defensive scaling triggered.

## 2. Which Changes Were Implemented
- **EXP-02 (Adaptive Exposure):** Removed Bull-regime throttling when `b200 > 0` and `vol_ratio < 1.20`.
- **EXP-03 (Turnover Deadband):** Added a `0.04` weight-change deadband between 15-day sleeve rebalances (never blocking risk-reducing cuts `> 10%`).
- **EXP-04 (Reward Fix):** Fixed `info["lr"]` for CVaR and capped `mu_dd` at `0.5` with balanced `100.0 * (port_lr - 0.5 * ew_lr)`.
- **EXP-05 (Fast Crash Controller):** Lowered early-crash thresholds (`vol_accel > 0.55 & vol_ratio > 1.25`, `dd_vel > 0.025`, `turb > 2.00`) with `lev <= 0.40x`.
- **EXP-06 (Combined):** 5-seed ensemble (`s0..s4`) combining `EXP-02 + EXP-03 + EXP-04 + EXP-05`.

## 3. Which Changes Improved Performance
- **EXP-05 (Fast Crash Controller)** delivered the strongest all-around gains: D1 (`SR 0.736 -> 0.750`, `MDD -17.25% -> -16.48%`), D2 (`SR 0.882 -> 0.947`, `MDD -20.10% -> -19.89%`), D3 (`Ann 14.80% -> 16.64%`, `SR 1.182 -> 1.327`, `MDD -20.99% -> -17.76%`, `Calmar 0.705 -> 0.937`), and Twin Crash (`-22.72% -> -20.84%`).
- **EXP-03 (Turnover Deadband)** cut turnover by `35%–37%` (`0.028 -> 0.018` D1, `0.035 -> 0.022` D2, `0.029 -> 0.019` D3) while improving Sharpe and Return on all 3 datasets.
- **EXP-04 (Reward Fix)** improved Return and Sharpe on all 3 datasets (`D1 0.757`, `D2 0.897`, `D3 1.199`).

## 4. Which Changes Failed or Reduced Performance
- **EXP-02 (Adaptive Exposure)** raised raw returns (`10.71% / 14.53% / 15.88%`) but slightly reduced Sharpe on D1 (`0.736 -> 0.717`) and D3 (`1.182 -> 1.156`) and widened MaxDD (`-17.90% / -22.18%`). In `EXP-06`, this also slightly pulled D1 Sharpe down (`0.723` vs `EXP-05` `0.750`).

## 5. Comparison Against `EW-1x`
- `EW-1x` remains ahead on raw annualized return (`14.05% / 19.75% / 24.22%`) and Sharpe (`0.862 / 0.994 / 1.477`) under `Real 1x` costs.
- `EXP-05` and `EXP-06` **beat `EW-1x` on Max Drawdown across ALL 3 datasets** (`D1 -16.48%` vs `-21.09%`; `D2 -18.96%` vs `-25.50%`; `D3 -17.76%` vs `-20.09%`) with `0` margin calls.

## 6. Crash Resilience, Turnover, & Train–Val Gap
- **Crash Resilience:** Improved from `-22.72%` (`EXP-00`) to `-20.84%` (`EXP-05`) / `-20.88%` (`EXP-06`) vs `EW-1x` `-24.95%`, with `0` margin calls.
- **Turnover:** Decreased by `35%–37%` under `EXP-03` (`0.018–0.022`).
- **D2 Train–Val Gap:** Explained by `D2 Val` containing the 2020 COVID-19 crash (`EW-1x` `SR 0.494, MDD -35.60%` vs `D2 Train` `SR 1.098`); `MARS-Fusion` cut Val MaxDD nearly in half (`-19.82%`).

## 7. Seed Consistency & Remaining Limitations
- All 5 seeds (`seed_comparison.csv`) and `1x/2x/3x` cost stress (`cost_stress_comparison.csv`) completed with `0` margin calls.
- **Remaining Limitations:** Equity-only long-only sleeves cannot match `EW-1x` bull-market beta without accepting higher drawdown; adding a dedicated non-equity hedge sleeve (e.g., `TLT`/`GLD`) in future work could further decouple crash protection from bull-market beta.
