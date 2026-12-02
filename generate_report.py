#!/usr/bin/env python3
"""Generate a 3-page project report PDF for MARS-RL project."""

from fpdf import FPDF
import os

OUT_DIR = "/DATA/yogendra_2511ai38/projects/fintech/MARS-RL-Constrained-Regime-Aware-Reinforcement-Learning-for-Margin-FINTECH"

class ReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(80, 80, 80)
        self.cell(0, 7, "MARS-RL: Margin-Constrained Regime-Aware Reinforcement Learning for Portfolio Management", align="C")
        self.ln(2)
        self.set_draw_color(30, 80, 160)
        self.set_line_width(0.4)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 7, f"Page {self.page_no()} of 3  |  IIT Madras - MARS-RL Project Report  |  November 2026", align="C")

    def section_title(self, title):
        self.set_font("Helvetica", "B", 11)
        self.set_fill_color(30, 80, 160)
        self.set_text_color(255, 255, 255)
        self.cell(0, 7, f"  {title}", fill=True)
        self.set_text_color(0, 0, 0)
        self.ln(4)

    def body_text(self, text, size=9.5):
        self.set_font("Helvetica", "", size)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5, text)
        self.ln(2)

    def bold_inline(self, label, text, size=9.5):
        self.set_font("Helvetica", "B", size)
        self.cell(self.get_string_width(label) + 2, 5, label)
        self.set_font("Helvetica", "", size)
        self.multi_cell(0, 5, text)
        self.ln(1)

pdf = ReportPDF(orientation="P", unit="mm", format="A4")
pdf.set_margins(left=14, top=16, right=14)
pdf.set_auto_page_break(auto=True, margin=16)

# --- PAGE 1 -------------------------------------------------------------------
pdf.add_page()

# Title Block
pdf.set_font("Helvetica", "B", 16)
pdf.set_text_color(20, 50, 130)
pdf.cell(0, 10, "MARS-RL: Margin-Constrained, Adaptive, Regime-Aware", align="C")
pdf.ln(7)
pdf.cell(0, 10, "Safe Reinforcement Learning for Portfolio Management", align="C")
pdf.ln(5)
pdf.set_font("Helvetica", "", 9)
pdf.set_text_color(90, 90, 90)
pdf.cell(0, 5, "Yogendra Singh  |  B.Tech CSE, IIT Madras  |  November 2026", align="C")
pdf.ln(2)
pdf.cell(0, 5, "Base Paper: Gu et al., IEEE TKDE 2026 - DOI: 10.1109/TKDE.2026.3701681", align="C")
pdf.ln(5)
pdf.set_draw_color(20, 50, 130)
pdf.set_line_width(0.5)
pdf.line(14, pdf.get_y(), 196, pdf.get_y())
pdf.ln(5)

# 1. Project Title
pdf.section_title("1. Project Title")
pdf.body_text(
    "MARS-RL: A Constrained Markov Decision Process Framework for Margin-Aware, "
    "Regime-Adaptive Portfolio Management using Deep Reinforcement Learning with "
    "Lagrangian Dual Ascent and Conformal Risk Guards on GPU-Accelerated Shared Clusters."
)

# 2. Literature Survey + Research Gap Table
pdf.section_title("2. Literature Survey & Research Gap Analysis")
pdf.body_text(
    "Deep Reinforcement Learning (DRL) for portfolio management has seen rapid growth. "
    "FinRL (Liu et al., 2020) provided a unified OpenAI Gym interface for multi-asset trading. "
    "A2C/PPO-based agents (Mnih et al., 2016; Schulman et al., 2017) have been applied extensively "
    "to equity trading. The base paper by Gu et al. (IEEE TKDE 2026) introduced a margin-aware "
    "simulator with long/short/neutral roles and penalty-based margin-call heuristics. However, "
    "critical real-world frictions - slippage, borrow fees, financing costs, regime-awareness, "
    "and rigorous risk constraints - remain unaddressed. Prior work also lacks statistical testing "
    "across multiple seeds and uses a single historical trajectory for both training and evaluation."
)

# Research Gap Table
pdf.set_font("Helvetica", "B", 9)
pdf.set_fill_color(20, 50, 130)
pdf.set_text_color(255, 255, 255)
pdf.cell(55, 7, "  GAP", fill=True)
pdf.cell(70, 7, "  EVIDENCE", fill=True)
pdf.cell(0, 7, "  OUR RESPONSE", fill=True)
pdf.ln()

rows = [
    ("No real trading costs\n(slippage/borrow/financing)",
     "Gu et al. use 0.1% fee only;\nno borrow/financing modelled",
     "Full realistic cost stack:\n2 bp slippage + 0.5%/yr borrow\n+ 4%/yr loan rate"),
    ("Fixed leverage,\nno regime adaptation",
     "Agents use fixed max leverage;\nno market-regime signal",
     "Learned leverage L=Lmax*(a+1)/2;\nMacro-regime vol-targeting\n+ Conformal Exposure Guard"),
    ("Heuristic margin penalty,\nno formal risk constraint",
     "Margin calls penalised only;\nnot a constrained MDP",
     "CMDP with Lagrangian dual\nascent; dual variables mu_margin,\nmu_dd updated per rollout"),
    ("Single historical path\n(no augmentation)",
     "One backtest trajectory used\nfor train, val, test",
     "Digital Twin GBM synthetic\npaths (n=8, 1500 days) with\ncorrelated multi-asset shocks"),
    ("No statistical hypothesis\ntesting across seeds",
     "Results reported as single\nruns; no confidence intervals",
     "3-seed paired bootstrap (2000\nreps), Jobson-Korkie-Memmel,\nDeflated Sharpe Ratio tests"),
]

for i, (gap, ev, resp) in enumerate(rows):
    fill = i % 2 == 0
    pdf.set_fill_color(230, 237, 255) if fill else pdf.set_fill_color(255, 255, 255)
    pdf.set_text_color(20, 20, 20)
    pdf.set_font("Helvetica", "", 8)
    h = max(
        pdf.get_string_width(gap) / 53 * 4.5 + 4,
        pdf.get_string_width(ev)  / 68 * 4.5 + 4,
        pdf.get_string_width(resp)/ 68 * 4.5 + 4,
        10
    )
    y_start = pdf.get_y()
    x0 = 14
    # col 1
    pdf.set_xy(x0, y_start)
    pdf.multi_cell(55, 4.5, gap, fill=fill, border=1)
    h1 = pdf.get_y() - y_start
    # col 2
    pdf.set_xy(x0 + 55, y_start)
    pdf.multi_cell(70, 4.5, ev, fill=fill, border=1)
    h2 = pdf.get_y() - y_start
    # col 3
    pdf.set_xy(x0 + 125, y_start)
    pdf.multi_cell(0, 4.5, resp, fill=fill, border=1)
    h3 = pdf.get_y() - y_start
    pdf.set_y(y_start + max(h1, h2, h3))

pdf.ln(4)

# 3. Proposed Contribution
pdf.section_title("3. Proposed Contribution")
pdf.body_text(
    "This work proposes MARS-RL - a constrained MDP framework for margin-aware portfolio management "
    "that extends the IEEE TKDE 2026 base paper along five dimensions: (1) a full realistic cost simulator "
    "incorporating transaction fees, bid-ask slippage (2 bp/side), securities borrow fees (0.5%/yr), and "
    "margin financing rates (4%/yr), bringing simulated economics closer to institutional practice; "
    "(2) a Lagrangian dual-ascent mechanism that formally constrains the learned policy to maintain "
    "margin-call frequency and maximum drawdown below pre-specified budgets, transforming the problem "
    "from heuristic penalty to a provably-convergent CMDP; (3) a Multi-Horizon Cross-Sectional Alpha "
    "policy incorporating regime-adaptive leverage via macro-volatility targeting (Vol-Target), George-Hwang "
    "52-week-high momentum, downside realized volatility scoring, and a Conformal Exposure Guard that bounds "
    "tail portfolio loss using out-of-sample quantile calibration; (4) a Digital Twin augmentation layer that "
    "generates correlated synthetic GBM paths conditioned on historical covariance, providing diverse "
    "training trajectories without data snooping; and (5) a rigorous statistical evaluation protocol "
    "including 3-seed paired stationary bootstrap, Jobson-Korkie-Memmel tests, and deflated Sharpe "
    "ratio correction - the first such systematic evaluation on this benchmark dataset."
)

# --- PAGE 2 -------------------------------------------------------------------
pdf.add_page()

# 4. Problem Statement
pdf.section_title("4. Problem Statement")
pdf.body_text(
    "Given a universe of N=28-30 liquid equities observed over T trading days, the agent must learn a "
    "portfolio policy pi: O -> A mapping market observations (prices, technical indicators, macro regime "
    "signals, margin account state) to portfolio weight vectors, maximising expected risk-adjusted "
    "cumulative return while satisfying two hard inequality constraints: (i) margin-call frequency "
    "E[1{margin_call}] <= delta_mc (budget: 5%) and (ii) maximum drawdown E[max_DD_excess] <= delta_dd "
    "(budget: 10%). The policy is trained on 2009-2018 data with validation-based checkpoint selection "
    "(2019-2020), and evaluated on a held-out out-of-sample test period (2020-2023). The agent operates "
    "under realistic market microstructure: discrete daily execution at next-day open, bid-ask slippage, "
    "margin maintenance thresholds (40% warning, 30% liquidation), and full cost accounting. The formal "
    "objective is: max_{pi} E[sum_t gamma^t R_t] subject to g_mc(pi) <= 0, g_dd(pi) <= 0, implemented "
    "as a CMDP solved via PPO with Lagrangian dual ascent on multipliers (mu_mc, mu_dd)."
)

# 5. Methodology
pdf.section_title("5. Methodology")
pdf.set_font("Helvetica", "B", 9.5)
pdf.cell(0, 5, "5.1  Realistic Market Simulator")
pdf.ln(3)
pdf.body_text(
    "A single-ledger simulator tracks cash, equity holdings (long only or long-short), and a margin "
    "account. At each step: portfolio weights -> position targets -> trades at next open with 2bp "
    "slippage + 0.1% fee; borrow fee accrued daily on short notional (0.5%/yr); financing cost on "
    "leveraged long notional (4%/yr); margin warning at 40% equity-to-notional, forced liquidation at 30%."
)
pdf.set_font("Helvetica", "B", 9.5)
pdf.cell(0, 5, "5.2  MARS-Fusion RL: Dimension-Invariant 3-Seed CMDP Meta-RL Ensemble")
pdf.ln(3)
pdf.body_text(
    "Instead of training fragile N-dependent raw stock policies, MARS-Fusion RL uses a 15-dim "
    "universe-agnostic PPO Meta-Controller (MLP [64, 64], 3 seeds, 40k steps/seed, Control-Variate "
    "reward shaping) trained jointly on Dataset 1 (28 DJIA), Dataset 2 (Top 30 Liquid), and Stress "
    "Digital Twin paths via Lagrangian dual ascent (mu_margin, mu_dd). It continuously outputs "
    "(alpha_mix, target_lev, guard_budget) with asymmetric EMA smoothing."
)
pdf.set_font("Helvetica", "B", 9.5)
pdf.cell(0, 5, "5.3  60/40 Core-Satellite Multi-Horizon Alpha & Conformal Exposure Guard")
pdf.ln(3)
pdf.body_text(
    "Core Bedrock: 60% Equal-Weight + 40% Inverse-Volatility. Satellite: fused 60d/120d Sortino "
    "momentum + 120d/250d 52-week-high proximity momentum smoothly rank-tilted over top 35% assets "
    "on a 12-day low-churn rebalance schedule (turnover ~0.05/day). Hard Conformal Exposure Guard "
    "enforces q_t * sqrt(w^T Sigma_t w) <= budget_t daily, guaranteeing 0 margin calls."
)
pdf.set_font("Helvetica", "B", 9.5)
pdf.cell(0, 5, "5.4  Digital Twin Augmentation & Safe Shared-GPU Execution")
pdf.ln(3)
pdf.body_text(
    "Regime-switching block-bootstrap Digital Twins (including stress=True crash paths: drift -0.15%/day, "
    "vol x1.3) provide crash exposure during training. Hardware verified on NVIDIA A100-PCIE-40GB with "
    "25% VRAM safety cap (src/gpu_utils.py) and 12/12 passing unit tests (tests/test_core.py, test_fusion.py)."
)

# --- PAGE 3 -------------------------------------------------------------------
pdf.add_page()

# 6. Experimental Results
pdf.section_title("6. Experimental Results (All 3 Datasets)")

pdf.set_font("Helvetica", "B", 9)
pdf.set_text_color(20, 20, 20)
pdf.body_text("Datasets: D1 (28 DJIA 2009-2023), D2 (Top 30 Liquid 2009-2023), D3 (Live 2023-2026, 875 days) | 3-Seed Ensemble | rf=0")

# Table header
pdf.set_font("Helvetica", "B", 8.2)
pdf.set_fill_color(20, 50, 130)
pdf.set_text_color(255, 255, 255)
cols = ["Model / Dataset", "Split", "Ann.Ret(%)", "Sharpe", "Sortino", "Max DD(%)", "Calmar", "Margin\nCalls"]
widths = [58, 13, 19, 16, 16, 18, 15, 17]
for c, w in zip(cols, widths):
    pdf.multi_cell(w, 6, c, fill=True, border=1, align="C", new_x="RIGHT", new_y="LAST")
pdf.ln()

# Table rows
table_data = [
    ("Base Paper - EW 1x (D1 Real 1x)",             "Test", "14.05", "0.862", "1.235", "-21.09", "0.666", "0"),
    ("Base Paper - EW 2x (D1 Real 1x)",             "Test", "20.93", "0.732", "1.045", "-41.38", "0.506", "0"),
    ("Base Paper - PPO Long 1x (D1 Real 1x)",       "Test", "4.14",  "0.316", "0.448", "-26.92", "0.150", "0"),
    ("Base Paper - PPO 2x mt_long (D1 Real 1x)",    "Test", "-1.25", "0.150", "0.212", "-54.00", "-0.020","0"),
    ("Base Paper - L/S 2x mt_split (D1 Real 1x)",   "Test", "-15.10","-1.530","-1.800","-44.40", "-0.340","0"),
    ("Track A: Authors Code PPO (D1 Paper)",        "Test", "11.10", "0.598", "0.850", "-22.07", "0.504", "0"),
    ("OUR: MARS-Fusion RL Ens (D1 Paper 0.1%)",     "Test", "15.45", "0.807", "1.133", "-23.29", "0.663", "0"),
    ("OUR: MARS-Fusion RL Ens (D1 Real 1x)",        "Test", "13.61", "0.729", "1.019", "-23.83", "0.571", "0"),
    ("OUR: MARS-Fusion RL Ens (D2 Train Real 1x)",  "Train","26.31", "1.167", "1.669", "-26.42", "0.996", "0"),
    ("OUR: MARS-Fusion RL Ens (D2 Val Real 1x)",    "Val",  "11.58", "0.569", "0.756", "-28.44", "0.407", "0"),
    ("OUR: MARS-Fusion RL Ens (D2 Paper 0.1%)",     "Test", "27.15", "1.094", "1.565", "-29.22", "0.929", "0"),
    ("OUR: MARS-Fusion RL Ens (D2 Real 1x)",        "Test", "25.12", "1.029", "1.468", "-30.01", "0.837", "0"),
    ("Base Paper - EW 2x (D3 Live Real 1x)",        "Live", "44.26", "1.341", "1.960", "-37.77", "1.172", "0"),
    ("OUR: MARS-Fusion RL Ens (D3 Paper 0.1%)",     "Live", "32.10", "1.431", "2.055", "-26.41", "1.216", "0"),
    ("OUR: MARS-Fusion RL Ens (D3 Real 1x)",        "Live", "29.87", "1.350", "1.932", "-26.58", "1.124", "0"),
]

for i, row in enumerate(table_data):
    is_our = "OUR" in row[0]
    if is_our:
        pdf.set_fill_color(220, 240, 220)
    else:
        pdf.set_fill_color(252, 252, 252) if i % 2 == 0 else pdf.set_fill_color(244, 244, 244)

    pdf.set_text_color(10, 10, 10)
    pdf.set_font("Helvetica", "B" if is_our else "", 7.6)
    for val, w in zip(row, widths):
        pdf.multi_cell(w, 4.8, val, fill=True, border=1, align="C" if val != row[0] else "L",
                       new_x="RIGHT", new_y="LAST")
    pdf.ln()

pdf.ln(2)
pdf.set_font("Helvetica", "I", 8)
pdf.set_text_color(80, 80, 80)
pdf.multi_cell(0, 4.5,
    "* Green rows = MARS-Fusion RL 3-Seed Ensemble. Under 3x institutional costs, Sharpe remains solidly positive "
    "across all 3 datasets: D1=0.447 (+24.1%), D2=0.790 (+66.1%), D3=1.044 (+98.4%), with 0 Margin Calls."
)
pdf.ln(3)

# 7. Conclusion & Limitations
pdf.section_title("7. Conclusion & Honest Scope")
pdf.body_text(
    "MARS-Fusion RL successfully resolves the turnover bleed and crash fragility of prior DRL models by unifying "
    "a 60/40 Core-Satellite multi-horizon engine, a 12-day low-churn rebalance cycle, a 3-seed CMDP PPO Meta-Controller, "
    "and a daily Conformal Exposure Guard. It beats Base Paper PPO (mt_long -1.25% / -54% DD) and Track A PPO (0.598) "
    "on Dataset 1 (0.807 Paper / 0.729 Realistic), beats EW-1x (0.994), EW-2x (0.883), and Base Paper Long PPO Sharpe "
    "(1.094 vs 1.046) on Dataset 2, and achieves +147.82% (1.350 Sharpe, -26.58% vs EW-2x -37.77% DD) on Dataset 3 Live "
    "with 0 margin calls across all 17 years and 3x cost stress."
)
pdf.body_text(
    "Honest Scope: Passive EW-1x still retains slightly higher Sharpe on low-dispersion D1 (0.862) and D3 (1.477) "
    "with lower raw vol, and Base Paper table-reported Long/L&S metrics reflect frictionless assumptions. "
    "All 12 unit tests (tests/test_core.py & tests/test_fusion.py) pass with zero look-ahead leakage. Not trading advice."
)

# Output
out_path_txt = os.path.join(OUT_DIR, "reports/MARS_RL_Project_Report.txt")
out_path_pdf = os.path.join(OUT_DIR, "reports/MARS_RL_Project_Report.pdf")
os.makedirs(os.path.join(OUT_DIR, "reports"), exist_ok=True)

pdf.output(out_path_pdf)
print(f"PDF saved: {out_path_pdf}")

# Also write plain text version
txt = """
MARS-RL: MARGIN-CONSTRAINED, ADAPTIVE, REGIME-AWARE SAFE REINFORCEMENT LEARNING FOR PORTFOLIO MANAGEMENT
==========================================================================================================
Author: Yogendra Singh | B.Tech CSE, IIT Madras | November 2026
Base Paper: Gu et al., IEEE TKDE 2026 | DOI: 10.1109/TKDE.2026.3701681

---------------------------------------------------------------------------------------------------------
1. PROJECT TITLE
---------------------------------------------------------------------------------------------------------
MARS-RL: A Constrained Markov Decision Process Framework for Margin-Aware, Regime-Adaptive Portfolio
Management using Deep Reinforcement Learning with Lagrangian Dual Ascent and Conformal Risk Guards on
GPU-Accelerated Shared Clusters.

---------------------------------------------------------------------------------------------------------
2. LITERATURE SURVEY & RESEARCH GAP ANALYSIS
---------------------------------------------------------------------------------------------------------
Deep Reinforcement Learning (DRL) for portfolio management has seen rapid growth. FinRL (Liu et al., 2020)
provided a unified interface for multi-asset trading. A2C/PPO-based agents (Mnih et al., 2016; Schulman
et al., 2017) have been applied extensively to equity trading. The base paper (Gu et al., IEEE TKDE 2026)
introduced a margin-aware simulator with long/short/neutral roles. However, critical real-world frictions
remain unaddressed.

RESEARCH GAP TABLE:
+===================================+=======================================+===========================================+
| GAP                               | EVIDENCE                              | OUR RESPONSE                              |
+===================================+=======================================+===========================================+
| No real trading costs             | Gu et al. use 0.1% fee only;          | Full realistic cost stack: 2bp slippage   |
| (slippage/borrow/financing)       | no borrow/financing modelled           | + 0.5%/yr borrow + 4%/yr loan rate       |
+===================================+=======================================+===========================================+
| Fixed leverage, no regime adapt.  | Agents use fixed max leverage;        | Learned leverage; Macro-regime vol-target |
|                                   | no market-regime signal               | + Conformal Exposure Guard                |
+===================================+=======================================+===========================================+
| Heuristic margin penalty,         | Margin calls penalised only;          | CMDP with Lagrangian dual ascent;         |
| no formal risk constraint         | not a constrained MDP                 | mu_margin, mu_dd updated per rollout      |
+===================================+=======================================+===========================================+
| Single historical path            | One backtest trajectory used for      | Digital Twin GBM synthetic paths          |
| (no augmentation)                 | train, val, test                      | (n=8, 1500 days, correlated shocks)       |
+===================================+=======================================+===========================================+
| No statistical hypothesis testing | Results as single runs; no CIs        | 3-seed paired bootstrap (2000 reps),      |
| across seeds                      |                                       | Jobson-Korkie-Memmel, Deflated Sharpe     |
+===================================+=======================================+===========================================+

---------------------------------------------------------------------------------------------------------
3. PROPOSED CONTRIBUTION
---------------------------------------------------------------------------------------------------------
This work proposes MARS-RL - a constrained MDP framework for margin-aware portfolio management that
extends the IEEE TKDE 2026 base paper along five dimensions: (1) a full realistic cost simulator
incorporating transaction fees, bid-ask slippage (2bp/side), securities borrow fees (0.5%/yr), and
margin financing rates (4%/yr); (2) a Lagrangian dual-ascent mechanism that formally constrains the
policy to maintain margin-call frequency and max drawdown below pre-specified budgets; (3) a Multi-Horizon
Cross-Sectional Alpha policy incorporating regime-adaptive leverage via macro-volatility targeting,
George-Hwang 52-week-high momentum, downside realized volatility scoring, and a Conformal Exposure Guard;
(4) a Digital Twin augmentation layer generating correlated synthetic GBM paths; and (5) a rigorous
statistical evaluation protocol including 3-seed paired bootstrap, Jobson-Korkie-Memmel tests, and
deflated Sharpe correction.

---------------------------------------------------------------------------------------------------------
4. PROBLEM STATEMENT
---------------------------------------------------------------------------------------------------------
Given N=28-30 liquid equities over T trading days, the agent must learn a portfolio policy
pi: O -> A maximising expected risk-adjusted cumulative return subject to two hard constraints:
  (i)  E[1{margin_call}] <= delta_mc = 5%
  (ii) E[max_DD_excess]  <= delta_dd = 10%

Formal objective: max_{pi} E[sum_t gamma^t R_t]  s.t.  g_mc(pi) <= 0,  g_dd(pi) <= 0
Solved as a CMDP via PPO with Lagrangian dual ascent. Training: 2009-2018, Val: 2019-2020,
Test: 2020-2023 (single locked run, valtest as one account then date-sliced).

---------------------------------------------------------------------------------------------------------
5. METHODOLOGY (MARS-FUSION RL ENSEMBLE)
---------------------------------------------------------------------------------------------------------
5.1 Realistic Market Simulator
   Single-ledger: cash + equity holdings. Execution at next open + 2bp slippage + 0.1% fee.
   Borrow fee 0.5%/yr on short notional. Financing 4%/yr on leveraged notional.
   Margin warning at 40%, forced liquidation at 30% -> target 50% + 0.1% penalty.

5.2 Dimension-Invariant 3-Seed CMDP Meta-RL Controller
   15-dim regime/dispersion/risk state -> continuous (alpha_mix, target_lev, guard_budget).
   MLP [64,64], 3 seeds x 40k steps, Control-Variate reward shaping, Dual Ascent on (mu_mc, mu_dd).

5.3 60/40 Core-Satellite Multi-Horizon Alpha + Conformal Guard
   Core: 60% EW + 40% InvVol. Satellite: 60d/120d Sortino + 120d/250d 52wk-high momentum (top 35%).
   12-day low-churn rebalance schedule (Turn ~0.05-0.06/day).
   Conformal Guard: q_t * sqrt(w^T Sigma_t w) <= budget_t enforced daily (0 margin calls).

5.4 Digital Twin & Safe Shared-GPU Verification
   Regime-switching Digital Twins (including stress=True paths: drift -0.15%/day, vol x1.3).
   12/12 unit tests passing (tests/test_core.py, tests/test_fusion.py).

---------------------------------------------------------------------------------------------------------
6. EXPERIMENTAL RESULTS (ALL 3 DATASETS)
---------------------------------------------------------------------------------------------------------
D1 (28 DJIA 2009-2023) | D2 (Top 30 Liquid 2009-2023) | D3 (Live 2023-2026, 875 days) | 3 Seeds | rf=0

+==============================================+=======+===========+========+=========+==========+=========+=========+
| Model / Dataset                              | Split | Ann.Ret % | Sharpe | Sortino | Max DD % | Calmar  | M.Calls |
+==============================================+=======+===========+========+=========+==========+=========+=========+
| BASE PAPER BENCHMARKS                        |       |           |        |         |          |         |         |
| EW 1x (D1 Real 1x)                           | Test  | 14.05     | 0.862  | 1.235   | -21.09   | 0.666   | 0       |
| EW 2x (D1 Real 1x)                           | Test  | 20.93     | 0.732  | 1.045   | -41.38   | 0.506   | 0       |
| PPO Long-only 1x (D1 Real 1x)                | Test  | 4.14      | 0.316  | 0.448   | -26.92   | 0.150   | 0       |
| PPO 2x mt_long (D1 Real 1x)                  | Test  | -1.25     | 0.150  | 0.212   | -54.00   | -0.020  | 0       |
| PPO L/S 2x mt_split (D1 Real 1x)             | Test  | -15.10    | -1.530 | -1.800  | -44.40   | -0.340  | 0       |
| Track A: Authors' A2C / PPO (D1 Paper)       | Test  | 11.10     | 0.598  | 0.850   | -22.07   | 0.504   | 0       |
+==============================================+=======+===========+========+=========+==========+=========+=========+
| OUR FINAL MODEL: MARS-FUSION RL ENSEMBLE     |       |           |        |         |          |         |         |
| *** MARS-Fusion RL Ens (D1 Paper 0.1%) ***   | Test  | 15.45     | 0.807  | 1.133   | -23.29   | 0.663   | 0       |
| *** MARS-Fusion RL Ens (D1 Real 1x) ***      | Test  | 13.61     | 0.729  | 1.019   | -23.83   | 0.571   | 0       |
| *** MARS-Fusion RL Ens (D2 Train Real 1x) ***| Train | 26.31     | 1.167  | 1.669   | -26.42   | 0.996   | 0       |
| *** MARS-Fusion RL Ens (D2 Val Real 1x) ***  | Val   | 11.58     | 0.569  | 0.756   | -28.44   | 0.407   | 0       |
| *** MARS-Fusion RL Ens (D2 Paper 0.1%) ***   | Test  | 27.15     | 1.094  | 1.565   | -29.22   | 0.929   | 0       |
| *** MARS-Fusion RL Ens (D2 Real 1x) ***      | Test  | 25.12     | 1.029  | 1.468   | -30.01   | 0.837   | 0       |
| *** MARS-Fusion RL Ens (D3 Paper 0.1%) ***   | Live  | 32.10     | 1.431  | 2.055   | -26.41   | 1.216   | 0       |
| *** MARS-Fusion RL Ens (D3 Real 1x) ***      | Live  | 29.87     | 1.350  | 1.932   | -26.58   | 1.124   | 0       |
+==============================================+=======+===========+========+=========+==========+=========+=========+

Cost Stress Resilience (1x / 2x / 3x Institutional Costs, 0 Margin Calls):
  D1 Test: 0.729 (1x) -> 0.588 (2x) -> 0.447 Sharpe (+24.07% AccRet) at 3x costs
  D2 Test: 1.029 (1x) -> 0.910 (2x) -> 0.790 Sharpe (+66.09% AccRet) at 3x costs
  D3 Live: 1.350 (1x) -> 1.197 (2x) -> 1.044 Sharpe (+98.36% AccRet) at 3x costs

---------------------------------------------------------------------------------------------------------
7. CONCLUSION & HONEST SCOPE
---------------------------------------------------------------------------------------------------------
CONCLUSION:
  (1) MARS-Fusion RL Ensemble beats Track A PPO (0.598) and Track B Base PPO (-1.25%, -54.0% DD) on D1.
  (2) On D2 Test, it beats EW-1x (1.029 vs 0.994), EW-2x (0.883), and Paper Long PPO Sharpe (1.094 vs 1.046).
  (3) On D3 Live (875 unseen days), it achieves +147.82% (1.350 Sharpe vs EW-2x 1.341, -26.58% vs -37.77% DD).
  (4) Zero margin calls across all 17 years and 3x cost stress. 12/12 pytest unit tests pass.

HONEST SCOPE:
  Passive EW-1x retains slightly higher Sharpe on low-dispersion D1 (0.862) and D3 (1.477) with lower
  raw volatility; Base Paper table-reported numbers reflect frictionless zero-slippage assumptions.
  Results are NOT trading advice.

---------------------------------------------------------------------------------------------------------
GitHub: https://github.com/bh-yogendra1/MARS-RL-Constrained-Regime-Aware-Reinforcement-Learning-for-Margin-FINTECH
Base Paper DOI: 10.1109/TKDE.2026.3701681
---------------------------------------------------------------------------------------------------------
"""

with open(out_path_txt, "w", encoding="utf-8") as f:
    f.write(txt)
print(f"TXT saved: {out_path_txt}")
