# Phase 4A: Diagnostic Audit — Why `EXP-07` Underperforms `EW-1x`

All diagnostic CSVs are saved in `results/fusion/phase4/`:
- `asset_selection_analysis.csv`
- `exposure_analysis.csv`
- `regime_performance.csv`
- `reward_component_analysis.csv`

## Root-Cause Answers to the 10 Phase A Questions
1. **Why does `EW-1x` generate higher annual returns?** `EW-1x` maintains `1.00x` full market beta (`0.011–0.014` turnover, `0%` loan interest), whereas `EXP-07` averages `0.84x` gross on D2 and dilutes `Sleeve_Core` with lower-return `Sleeve_Alpha` & `Sleeve_Def`.
2. **Is MARS selecting the wrong assets?** **Yes, partly:** `Sleeve_Core(1x)` **beats `EW-1x` on Sharpe and MaxDD across all 3 datasets** (`D1: 0.891 vs 0.862`, `D2: 1.039 vs 0.994`, `D3: 1.489 vs 1.477`), whereas `Sleeve_Alpha(1x)` (`12.20% / 17.49% / 18.71%`) and `Sleeve_Def(1x)` (`10.64% / 16.22% / 17.69%`) drag returns down.
3. **Is the policy underexposing the portfolio?** Yes on D2 (`0.84x` avg gross), and on D1/D3 `1.03x` avg gross pays `4%/yr` margin loan interest on levered days without matching `EW-1x` beta.
4. **Regime & Exposure:** `_apply_regime_risk_controls` throttles exposure during normal volatile pullbacks, reducing bull-market capture.
5. **Reward Components (`reward_component_analysis.csv`):** `Mean_Abs_Return_Term = 0.607`, `Mean_Abs_EW_Sub = 0.035`, `Mean_Abs_Downside_Pen = 0.004`.
6. **Turnover:** `EXP-07` (`0.022–0.026`) is still ~2x `EW-1x` (`0.011–0.014`), whereas `Sleeve_Core(1x)` is only `0.014–0.016`.
7. **Key Conclusion for Phase C–E:** Anchoring the portfolio on **`Sleeve_Core`** (which already beats `EW-1x` on Sharpe & MaxDD across D1, D2, and D3!) with **fast crash-only protection** and **calm-regime `1.12x–1.20x` scaling** is the clearest path to beating `EW-1x` on both Return and Sharpe simultaneously.
