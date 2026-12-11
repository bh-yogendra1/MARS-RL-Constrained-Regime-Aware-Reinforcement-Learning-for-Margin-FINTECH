# MARS-RL: Constrained Regime-Aware Reinforcement Learning for Margin Portfolio Management

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-PPO%20(SB3)-green.svg)](https://stable-baselines3.readthedocs.io/)
[![Hardware](https://img.shields.io/badge/GPU-5x%20NVIDIA%20A100%2040GB-76b900.svg)](#compute--gpu-usage)
[![Test Split](https://img.shields.io/badge/Test%20Split-LOCKED%20(Val%20Only)-orange.svg)](#validation-results)

> **MARS-RL** (**M**argin-**A**ware **R**egime-**S**ensitive **R**einforcement **L**earning) is a Constrained MDP (CMDP) portfolio management framework designed to outperform the IEEE TKDE 2026 base paper **"Margin Trader"** (Gu et al.) on DJIA-28/30 equities under realistic transaction costs, slippage, borrow fees, and strict margin-call constraints.

---

## 1. System Architecture

![MARS-RL Latest Architecture](reports/MARS_RL_Latest_Architecture.png)

```mermaid
flowchart LR
    A["Market Panel (D1 DJIA-28 / D2 Top-30)"] --> B["Point-in-Time Features (26-dim Obs)"]
    A --> C["Digital Twin Stress Paths (35% Twin Prob)"]
    B --> D["v2 PPO Policy (MlpPolicy 64x64, 3 Seeds)"]
    C --> D
    D -->|"a0: Target Leverage [0, lev_cap]"| E["3-Seed Median Ensemble"]
    D -->|"a1: Defensive Mix [0, 0.6]"| E
    E --> F["Portfolio: lev * ((1-def)*w_EW + def*w_def)"]
    F --> G["Daily Conformal Exposure Guard"]
    G -->|"Aggressive: 4.5% | Conservative: 2.5%"| H["MarginTradingEnv (5-day Hold, Daily Margin Rules)"]
    H -->|"MV Utility - Dual Ascent (DD & Margin)"| D
```

---

## 2. Base Paper vs. MARS-RL (`v2_mode`)

| Dimension | Base Paper (*Margin Trader*, IEEE TKDE 2026) | MARS-RL (`v2_mode`) |
|---|---|---|
| **Algorithm** | Stock-level A2C / PPO (`hmax=50/100`) | Meta-level CMDP PPO (`[64, 64]`) + 3-seed median ensemble |
| **Action Space** | Per-stock discrete/continuous shares | `Box(-1,1,(2,))`: Target Leverage `[0, lev_cap]` + Defensive Mix `[0, 0.6]` |
| **Risk & Margin Control** | Reactive 40% warning / 30% strict liquidation | **Proactive Daily Conformal Exposure Guard** + Dual-Ascent CMDP |
| **Decision Cadence** | Daily | Unified **5-day** decision cadence (daily price drift & conformal check) |
| **Reward** | Profit + 5-step Sharpe | Mean-Variance Utility `100*R_k - 0.5*kappa*(100*R_k)^2 - lam_dd*c_dd - lam_mg*c_mg` |
| **Stress Training** | Historical only | Historical + **35% Digital Twin** regime-bootstrap & crash paths |

---

## 3. Research & Engineering Progress Timeline

| Stage | Key Milestone | Outcome |
|---|---|---|
| **Baseline & Phases 1–6** | `EXP-00` through `EXP-11D` ablations, Twin Crash, Cost Stress | Established baseline & identified 15x train/eval frequency mismatch |
| **Task 1 (Audit)** | `src/eval/metrics.py`, `paper_exact` split, `experiments/registry.csv`, 5/5 No-Lookahead `pytest` | Verified zero lookahead leakage & exact metric formulas |
| **Task 2 (Eval Fix)** | Fixed `reset(options={"full": True})` full-period bug; `ZERO` policy diagnostic | Proved old RL was near-zero; motivated `v2_mode` redesign |
| **Task 3 (`v2_mode`)** | Unified 5-day cadence, 26-dim obs, `mv_utility` reward, `S+/S-` sanity (**1.661 vs 0.067**) | **PASS**: Beat `EW-1x` on **both D1-Val & D2-Val** |
| **Task 4 (Controls & Ranker)** | Deadbands + `act_pen=0.5`, Cross-Asset Ranker (`LGBM + ListNet`), Margin Trader PPO repro | Ranker Gate C failed (`IC=0.0186`); `v2` (`kappa=0.1`) remains best |

---

## 4. Validation Results (D1-Val & D2-Val, Full Period, Realistic Cost)
*(Test split remains **LOCKED** until final evaluation.)*

| Operating Point | Kappa | Split | Policy | AccRet% | AnnRet% | Vol% | MDD% | Sharpe | Calmar | Turn | MC |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Conservative** | 0.1 | D1-Val | **`v2-RL_Ens`** | **19.95** | **14.75** | **12.13** | **-11.37** | **1.196** | **1.298** | 0.03896 | 0 |
| **Conservative** | 0.1 | D2-Val | **`v2-RL_Ens`** | **20.89** | **15.44** | **14.83** | **-12.28** | **1.043** | **1.257** | 0.04231 | 0 |
| **Aggressive** | 0.1 | D1-Val | **`v2-RL_Ens`** | **22.72** | **16.76** | 18.13 | -19.79 | **0.945** | **0.847** | 0.06560 | 0 |
| **Aggressive** | 0.1 | D2-Val | **`v2-RL_Ens`** | **16.74** | **12.42** | 21.65 | -21.29 | **0.650** | **0.584** | 0.06746 | 0 |
| Baseline | - | D1-Val | `EW-1x` | 18.38 | 13.62 | 29.25 | -33.56 | 0.583 | 0.406 | 0.01228 | 0 |
| Baseline | - | D2-Val | `EW-1x` | 17.35 | 12.87 | 31.36 | -35.53 | 0.544 | 0.362 | 0.01405 | 0 |
| Base Paper Repro | - | D1-Val | `MT-PPO LongOnly` (mean 3 seeds) | 7.00 | 5.09 | 62.23 | -61.85 | 0.392 | 0.090 | - | - |

---

## 5. Latest Commits (Auto-Updated)
<!-- AUTO_COMMITS_START -->
| Commit | Date | Message |
|---|---|---|
| `ea662df` | 2026-12-10 | Task 1 & 2 audit, alignment, diagnostics, and full-period eval fix |
| `49063a6` | 2026-12-10 | feat(research): complete Phases 1-6 diagnostics, EXP-07/09/10/11 ablations, & statistical validation |
| `b024485` | 2026-12-03 | feat: unify MARS-Fusion RL ensemble, regenerate all reports/figures, and add positive evaluation CLI |
| `e07327d` | 2026-12-01 | docs: finalize non-technical Hinglish framework guide with diagrams and zero-overlap PDF |
| `b2f4017` | 2026-12-01 | docs: Add publication-ready PDF report with high-res architecture diagrams and benchmark comparison |
| `090fc9b` | 2026-12-01 | docs: Deep comparative analysis of Base Paper framework, research gaps, CMDP problem statement & our MARS-RL architecture |
| `48d525b` | 2026-11-25 | feat: Apex MARS-RL Architecture, Asymmetric Sortino Reward, Two-Tier Leverage Guard & Unified Benchmark Suite |
| `206a300` | 2026-11-18 | feat: GPU training pipeline with safe shared-cluster execution |
<!-- AUTO_COMMITS_END -->

---

## 6. Compute & GPU Usage (Auto-Updated)
<!-- AUTO_GPU_START -->
- **Host:** `172.30.1.73` (`5× NVIDIA A100-PCIE-40GB`)
- **Total Tracked Runs:** `12` | **Total Compute Time:** `24.34 hours`
- **Ledger:** `~/projects/fintech/gpu_usage_tracker/gpu_usage_ledger.xlsx`
<!-- AUTO_GPU_END -->

---

## 7. Quickstart

```bash
# Run no-lookahead verification tests
PYTHONPATH=. /DATA/yogendra_2511ai38/mars_gpu_env/bin/pytest tests/test_no_lookahead_task1.py -v

# Auto-refresh README.md with latest commits and GPU ledger
/DATA/yogendra_2511ai38/mars_gpu_env/bin/python3 scripts/update_readme.py
```
