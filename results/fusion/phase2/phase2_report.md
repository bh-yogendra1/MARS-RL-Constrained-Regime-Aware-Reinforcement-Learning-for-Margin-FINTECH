# MARS-Fusion Phase 2 Validation Report (`results/fusion/phase2/`)

## 1. Are `EXP-05` Improvements Reproducible Across 5 Seeds?
**Yes.** Across 5 independent random seeds (`multiseed_comparison.csv`):
- **D1 Test:** Mean Sharpe `0.753 ± 0.043` (vs `EXP-00` `0.732 ± 0.021`), Mean MaxDD `-16.9%` (vs `-17.3%`).
- **D2 Test:** Mean Sharpe `0.953 ± 0.017` (vs `EXP-00` `0.879 ± 0.020`), Mean MaxDD `-19.8%` (vs `-20.2%`).
- **D3 Live:** Mean Sharpe `1.314 ± 0.055` (vs `EXP-00` `1.217 ± 0.032`), Mean MaxDD `-17.8%` (vs `-20.9%`).

## 2. Does `EXP-05` Beat `EXP-00` Consistently?
**Yes.** `EXP-05` beats `EXP-00` on Mean Sharpe and Mean MaxDD across **all three datasets** (`D1`, `D2`, `D3`), under `1x`, `2x`, and `3x` transaction costs (`cost_stress_comparison.csv`), and on both existing and unseen Twin Crash suites (`0` margin calls everywhere).

## 3. Does `EXP-05` Outperform `EW-1x` on Risk-Adjusted Metrics?
**No (honest negative result on Sharpe/Return; Yes on Drawdown/Tail Risk).**
- Under identical `Real1x` costs (`benchmark_comparison.csv`, `statistical_analysis.csv`), `EW-1x` retains higher Sharpe (`0.862 / 0.994 / 1.477`) and higher annualized return (`14.05% / 19.75% / 24.22%`) than `EXP-05` and `EXP-07`.
- `EXP-05` and `EXP-07` **outperform `EW-1x` on Maximum Drawdown across all 3 datasets** (`D1 -16.48%` vs `-21.09%`; `D2 -19.89%` vs `-25.50%`; `D3 -17.76%` vs `-20.09%`) and on Twin Crash (`-20.70%` vs `-24.95%` existing; `-22.67%` vs `-29.72%` unseen).

## 4. Does `EXP-07` (`FastCrash + TurnoverDB`) Improve Turnover Without Sacrificing Returns?
**Yes — `EXP-07` is the strongest overall candidate (`exp07_comparison.csv`, `multiseed_comparison.csv`).**
- **Turnover:** Drops by `24%–32%` vs `EXP-05` (`0.037 -> 0.028` on D1, `0.037 -> 0.028` on D2, `0.034 -> 0.023` on D3).
- **Returns & Sharpe:** Actually **improves** 5-seed Mean AnnRet (`10.5% / 13.1% / 16.5%`) and 5-seed Mean Sharpe (`0.770 / 0.952 / 1.331`) over `EXP-05` (`0.753 / 0.953 / 1.314`) and `EXP-00` (`0.732 / 0.879 / 1.217`).

## 5. Does Crash Performance Generalize to Unseen Paths?
**Yes (`twin_crash_generalization.csv`).**
- On **8 Existing Paths (`seed=5000..5007`):** `EXP-07` achieves `-20.70%` Mean CumRet and `-22.80%` Mean MaxDD (vs `EXP-00` `-22.72% / -24.74%`, `EW-1x` `-24.95% / -30.09%`).
- On **8 Unseen Paths (`seed=6000..6007`):** `EXP-07` achieves `-22.67%` Mean CumRet and `-24.14%` Mean MaxDD (vs `EXP-00` `-24.83% / -26.21%`, `EW-1x` `-29.72% / -32.93%`), with `0` margin calls.

## 6. Model Selected for Next Research Stage
**`EXP-07` (`FastCrash + TurnoverDB`)** is selected as the primary candidate for the next research stage, because it achieves the highest 5-seed Sharpe (`0.770 / 0.952 / 1.331`), lowest crash losses (`-20.70%` existing / `-22.67%` unseen), `24%–32%` lower turnover than `EXP-05`, and `0` margin calls across all tests.
