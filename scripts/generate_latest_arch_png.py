"""Generate reports/MARS_RL_Latest_Architecture.png in broad vertical layered style with full latest details."""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _box(
    ax, x, y, w, h, title, lines=None,
    fc="#FFFFFF", ec="#94A3B8", lw=1.4, ls="-",
    title_color="#0F172A", body_color="#334155",
    title_fs=10.5, body_fs=8.4, zorder=2,
):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    ax.text(
        x + 0.18, y + h - 0.18, title,
        ha="left", va="top", fontsize=title_fs, fontweight="bold",
        color=title_color, zorder=zorder + 1,
    )
    if lines:
        ax.text(
            x + 0.18, y + h - 0.45, "\n".join(lines),
            ha="left", va="top", fontsize=body_fs,
            color=body_color, linespacing=1.35, zorder=zorder + 1,
        )


def _arrow(ax, x1, y1, x2, y2, color="#64748B", lw=1.6):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=color, lw=lw),
        zorder=5,
    )


def generate_latest_broad_png(out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(18.0, 13.5), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 18.0)
    ax.set_ylim(0, 13.5)
    ax.axis("off")

    ax.text(
        0.55, 13.18,
        "MARS-RL LATEST ARCHITECTURE: COMPLETE NESTED COMPONENT & META-INFO BLUEPRINT",
        ha="left", va="top", fontsize=16.2, fontweight="bold", color="#0F172A",
    )
    ax.text(
        0.55, 12.78,
        "Causal Data -> Digital Twin -> 3-Sleeve HRP/Alpha/Def -> 22-Dim State -> 5-Seed CMDP PPO (EXP-07/10C/11B) -> Conformal Guard -> MarginTradingEnv",
        ha="left", va="top", fontsize=9.8, color="#475569",
    )

    # LAYER 1: DATA & DIGITAL TWIN
    _box(
        ax, 0.55, 10.65, 16.90, 1.85,
        "LAYER 1: POINT-IN-TIME CAUSAL DATA & REGIME-SWITCHING DIGITAL TWIN",
        fc="#FFFFFF", ec="#64748B", lw=1.6, title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 10.82, 8.15, 1.28,
        "1A. Point-in-Time Market Panel (src/data.py)",
        [
            "• Multi-Universe: D1 (28 DJIA, 3627d, N=12), D2 (Top 30, 3627d, N=20), & Unseen Live D3 (2023-2026, 4502d, N=10)",
            "• Strict zero-lookahead causal slicing (Train <= 2018-12, Val 2019-2020, Test 2020-2023, Live 2023-2026)",
            "• Precomputes 9 market features (panel.mkt[t]), EWMA covariance (lambda=0.94), & 250d 95% conformal quantile q_t",
        ],
        fc="#F8FAFC", ec="#CBD5E1", zorder=2,
    )
    _box(
        ax, 9.13, 10.82, 8.10, 1.28,
        "1B. Regime-Switching Digital Twin (src/twin.py)",
        [
            "• Classifies Bull, Sideways, & High-Vol Crisis regimes; generates synthetic paths via Markov block-bootstrap",
            "• Augments PPO training (twin_prob = 0.35, 1200-day paths) to prevent overfitting to historical bull markets",
            "• Independent Crash Stress Suite: 8 Existing (seed=5000..5007) + 8 Unseen (seed=6000..6007) paths (T=310)",
        ],
        fc="#F8FAFC", ec="#CBD5E1", zorder=2,
    )

    _arrow(ax, 4.85, 10.65, 4.85, 10.22)
    _arrow(ax, 13.18, 10.65, 13.18, 10.22)

    # LAYER 2: 3-SLEEVE PORTFOLIO & STATE ENCODER
    _box(
        ax, 0.55, 8.22, 16.90, 2.00,
        "LAYER 2: CAUSAL 3-SLEEVE PORTFOLIO ENGINE & 22-DIM STATE ENCODER (src/fusion_model.py, hold_days=15)",
        fc="#FFFFFF", ec="#0284C7", lw=1.7, title_color="#0369A1", title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 8.38, 5.35, 1.42,
        "2A. Correlation-Adjusted HRP Core (w_core)",
        [
            "• 45% Equal-Weight + 55% 1/(vol_i * avg_corr_i)",
            "• Smoothed 15-day rebalance -> 0.014-0.016 turnover",
            "• Beats EW-1x Sharpe on D1 (0.891), D2 (1.039), D3 (1.489)",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )
    _box(
        ax, 6.33, 8.38, 5.55, 1.42,
        "2B. Residual Alpha & Defensive Shield (w_alpha, w_def)",
        [
            "• Alpha: Beta-neutralized Sortino (60/120d) + 52w-High",
            "  (EXP-11B Risk-Adj Momentum -> D2 Sharpe 1.226)",
            "• Defensive: 1/down_vol^1.5 over lowest-vol assets",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )
    _box(
        ax, 12.08, 8.38, 5.15, 1.42,
        "2C. Shape-Decoupling Encoder (N -> 22)",
        [
            "• Fixed 22-dim vector: 9 market + vol_ratio, vol_accel,",
            "  Mahalanobis Turbulence, tr120, b200, q_t, gross, dd,",
            "  dd_vel, sleeve spreads, & dispersion (N-independent)",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )

    _arrow(ax, 3.45, 8.22, 3.45, 7.78)
    _arrow(ax, 9.10, 8.22, 9.10, 7.78)
    _arrow(ax, 14.65, 8.22, 14.65, 7.78)

    # LAYER 3: 5-SEED CMDP PPO META-CONTROLLER & CONTROLLERS
    _box(
        ax, 0.55, 4.88, 16.90, 2.90,
        "LAYER 3: 5-SEED CMDP PPO META-RL ENSEMBLE, FASTCRASH & TURNOVER DEADBAND (EXP-07 / EXP-10C)",
        fc="#F8FAFC", ec="#334155", lw=1.8, title_color="#0F172A", title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 5.95, 5.35, 1.42,
        "3A. Custom Gymnasium Env (MarsMetaEnv)",
        [
            "• Wraps MarginTradingEnv; 4 parallel DummyVecEnv workers",
            "• observation_space: Box(-5, 5, (22,))",
            "• action_space: Box(-1, 1, (4,)) ->",
            "  (alpha_mix, def_mix, target_lev, guard_budget)",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 6.33, 5.95, 5.35, 1.42,
        "3B. 5-Seed PPO Actor-Critic (s0..s4)",
        [
            "• Stable-Baselines3 PPO (MlpPolicy [64, 64], Adam)",
            "• Clipped Surrogate (0.2), GAE (0.95), Rollout 4x1024",
            "• Best .zip selected strictly on D1-Val + D2-Val",
            "• Deterministic 5-seed mean aggregation at inference",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 11.88, 5.95, 5.35, 1.42,
        "3C. FastCrash & 3-Regime Risk Budget",
        [
            "• Early Crash: turb>2.0 | vol_acc>0.55 | dd_vel>0.025",
            "  -> caps lev <= 0.40x, budget <= 1.2%, def >= 0.45",
            "• EXP-10C: Trend-confirmed calm boost (b200>0 &",
            "  vol_ratio<1.15); Normal / Volatile / Crash budgets",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 0.78, 5.02, 8.15, 0.82,
        "3D. CVaR-Aware CMDP Reward & Lagrangian Dual Ascent",
        [
            "• 100*lr return - EW baseline - CVaR10 tail penalty - Lagrangian Dual (mu_margin, mu_dd)",
            "• SB3 BaseCallback syncs dual multipliers across all 4 parallel workers after each rollout",
        ],
        fc="#FEFCE8", ec="#CA8A04", title_color="#854D0E", body_color="#713F12", zorder=2,
    )
    _box(
        ax, 9.13, 5.02, 8.10, 0.82,
        "3E. Asymmetric EMA & Turnover Deadband (EXP-03 / EXP-07)",
        [
            "• Asymmetric EMA: deleverages faster (0.65) than releveraging (0.25)",
            "• 0.04-0.06 Deadband suppresses noisy micro-trades (~35% lower turnover) without blocking risk cuts",
        ],
        fc="#ECFDF5", ec="#059669", title_color="#065F46", body_color="#064E3B", zorder=2,
    )

    _arrow(ax, 9.00, 4.88, 9.00, 4.42)

    # LAYER 4: DYNAMIC CONFORMAL EXPOSURE GUARD
    _box(
        ax, 0.55, 3.18, 16.90, 1.24,
        "LAYER 4: DYNAMIC CONFORMAL EXPOSURE GUARD (Hard Daily Execution Safety Bound)",
        [
            "• Distribution-free 1-day risk bound: q_t * sqrt(w_target^T Sigma_t w_target) <= guard_budget (q_t = 250d 95% quantile, Sigma_t = EWMA cov lambda=0.94)",
            "• Enforces scale = min(1.0, guard_budget / bound); strictly scales DOWN excess risk in stress regimes and NEVER increases leverage",
        ],
        fc="#EBF5FF", ec="#2563EB", lw=2.0, title_color="#1E3A8A", body_color="#1E40AF", title_fs=11.0, body_fs=8.8, zorder=2,
    )

    _arrow(ax, 9.00, 3.18, 9.00, 2.75)

    # LAYER 5: MARGIN ACCOUNT SIMULATOR
    _box(
        ax, 0.55, 1.48, 16.90, 1.27,
        "LAYER 5: REALISTIC MARGIN ACCOUNT SIMULATOR (src/margin_env.py -> MarginTradingEnv)",
        [
            "• Next-open execution (zero close-fill bias); Frictions: 0.1% commission + 2 bps slippage + 0.5%/yr borrow fee + 4%/yr margin loan interest",
            "• Margin Rules: Equity ratio < 40% blocks risk-increasing trades; < 30% triggers Margin Call & forced liquidation to 50% equity (0 Margin Calls everywhere)",
        ],
        fc="#FFFFFF", ec="#64748B", lw=1.6, title_fs=11.0, body_fs=8.8, zorder=2,
    )

    # Feedback Loop Arrow
    ax.plot([0.55, 0.25, 0.25], [2.11, 2.11, 6.65], color="#2563EB", lw=1.7, zorder=4)
    _arrow(ax, 0.25, 6.65, 0.78, 6.65, color="#2563EB", lw=1.7)
    ax.text(
        0.15, 4.38, "Daily Telemetry Feedback (gross, dd, lr, margin_call)",
        rotation=90, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1D4ED8",
    )

    _arrow(ax, 9.00, 1.48, 9.00, 1.08)

    # LAYER 6: VERIFIED RESULTS
    _box(
        ax, 0.55, 0.18, 16.90, 0.90,
        "LAYER 6: MULTI-DATASET BENCHMARKS, COST STRESS & VERIFICATION (Phases 1-6)",
        [
            "• EXP-07: D1 SR 0.771 (MDD -16.3%), D3 SR 1.339 (-17.6%) | EXP-10C (D2): SR 1.071, Calmar 0.850 (6/8) | EXP-11B (D2): SR 1.226 | Twin Crash (8+8): -20.7%/-22.7% | 12/12 pytest PASS",
        ],
        fc="#F0FDF4", ec="#16A34A", lw=1.6, title_color="#14532D", body_color="#166534", title_fs=10.8, body_fs=8.4, zorder=2,
    )

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout(pad=0.30)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_png = os.path.join(root, "reports", "MARS_RL_Latest_Architecture.png")
    generate_latest_broad_png(out_png)
    print(f"Generated Broad Latest PNG: {out_png}")
