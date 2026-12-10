# Phase 4B: Benchmark Metric Definitions & Fairness Verification

All strategies (`EW-1x`, `EXP-00` through `EXP-07`, and new Phase 4 candidates) are evaluated under **identical** conditions in `MarginTradingEnv`:
- **Execution:** Decisions at close `t`, executed at `open[t+1]`, marked-to-market at `close[t+1]`.
- **Frictions (`CostConfig`):** `0.1%` commission + `2 bps` slippage per side, `0.5%/yr` short borrow fee, `4.0%/yr` margin loan interest.
- **Margin Rules:** `40%` maintenance warning, `30%` strict margin call -> forced liquidation to `50%` equity (`0.1%` fee).
- **Metrics:** Annualized Return (CAGR), Annualized Volatility (`std * sqrt(252)`), Sharpe (`mean/std * sqrt(252)`), Sortino, Max Drawdown, Calmar (`CAGR / |MaxDD|`), CVaR5%, Avg Gross Exposure, Avg Turnover, Margin Calls.
