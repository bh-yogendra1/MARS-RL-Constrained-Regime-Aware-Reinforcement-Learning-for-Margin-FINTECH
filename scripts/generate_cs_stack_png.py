"""Generate MARS_Fusion_CS_Stack_Architecture.png in crisp, high-impact research-grade English."""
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
            color=body_color, linespacing=1.38, zorder=zorder + 1,
        )


def _arrow(ax, x1, y1, x2, y2, color="#64748B", lw=1.6):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=color, lw=lw),
        zorder=5,
    )


def generate_cs_stack_png(out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(18.0, 13.5), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 18.0)
    ax.set_ylim(0, 13.5)
    ax.axis("off")

    ax.text(
        0.55, 13.18,
        "MARS-FUSION RL: COMPLETE RESEARCH FRAMEWORK & COMPONENT ARCHITECTURE",
        ha="left", va="top", fontsize=16.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        0.55, 12.78,
        "Constrained Regime-Aware Meta-RL Architecture: Causal Tensor Pipeline | Regime-Switching Digital Twin | CMDP PPO Ensemble | Conformal Risk Guardrail",
        ha="left", va="top", fontsize=10.0, color="#475569",
    )

    # LAYER 1
    _box(
        ax, 0.55, 10.65, 16.90, 1.85,
        "LAYER 1: CAUSAL DATA PIPELINE & SYNTHETIC DIGITAL TWIN",
        fc="#FFFFFF", ec="#64748B", lw=1.6, title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 10.82, 8.15, 1.28,
        "1A. Point-in-Time Market Panel (src/data.py)",
        [
            "• Strict causal temporal indexing enforces zero look-ahead leakage across multi-universe panels",
            "• Precomputes contiguous regime-state, volatility, and covariance tensors for O(1) step access",
            "• Isolates clean chronological Train, Validation, and Out-of-Sample Live evaluation splits",
        ],
        fc="#F8FAFC", ec="#CBD5E1", zorder=2,
    )
    _box(
        ax, 9.13, 10.82, 8.10, 1.28,
        "1B. Regime-Switching Digital Twin (src/twin.py)",
        [
            "• Captures latent Bull, Sideways, and High-Volatility Crisis dynamics via Markov state transitions",
            "• Synthesizes non-stationary regime-bootstrap trajectories to prevent historical overfitting",
            "• Generates adversarial crash-stress scenarios to harden policy tail-risk resilience",
        ],
        fc="#F8FAFC", ec="#CBD5E1", zorder=2,
    )

    _arrow(ax, 4.85, 10.65, 4.85, 10.22)
    _arrow(ax, 13.18, 10.65, 13.18, 10.22)

    # LAYER 2
    _box(
        ax, 0.55, 8.22, 16.90, 2.00,
        "LAYER 2: CAUSAL PORTFOLIO REPRESENTATION & DIMENSION-INVARIANT STATE ENCODER (src/fusion_model.py)",
        fc="#FFFFFF", ec="#0284C7", lw=1.7, title_color="#0369A1", title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 8.38, 5.35, 1.42,
        "2A. Core Bedrock Anchor (Low Turnover)",
        [
            "• Synthesizes a risk-balanced defensive portfolio anchor",
            "• Operates on a periodic low-churn rebalance schedule",
            "• Stabilizes equity curve during turbulent regime shifts",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )
    _box(
        ax, 6.33, 8.38, 5.55, 1.42,
        "2B. Multi-Horizon Alpha Satellite",
        [
            "• Extracts multi-horizon trend & downside-adjusted signals",
            "• Performs cross-sectional rank-tilting over leading assets",
            "• Captures asymmetric bull-regime alpha with bounded churn",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )
    _box(
        ax, 12.08, 8.38, 5.15, 1.42,
        "2C. Dimension-Invariant State Encoder",
        [
            "• Shape-decoupling adapter maps any universe into fixed state",
            "• Encodes macro regime, volatility ratio, dispersion & risk",
            "• Enables zero-shot policy transfer across unseen universes",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )

    _arrow(ax, 3.45, 8.22, 3.45, 7.78)
    _arrow(ax, 9.10, 8.22, 9.10, 7.78)
    _arrow(ax, 14.65, 8.22, 14.65, 7.78)

    # LAYER 3
    _box(
        ax, 0.55, 4.88, 16.90, 2.90,
        "LAYER 3: CONSTRAINED REGIME-AWARE META-RL CONTROLLER (CMDP PPO 3-SEED ENSEMBLE)",
        fc="#F8FAFC", ec="#334155", lw=1.8, title_color="#0F172A", title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 5.95, 5.35, 1.42,
        "3A. Meta-RL Environment (MarsMetaEnv)",
        [
            "• Custom Gymnasium MDP wrapper over margin execution",
            "• Vectorized parallel rollouts across multi-universe envs",
            "• Decouples policy decision space from asset cardinality",
            "• Jointly trains on historical panels & synthetic twin paths",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 6.33, 5.95, 5.35, 1.42,
        "3B. PPO Actor-Critic (3-Seed Ensemble)",
        [
            "• On-policy Proximal Policy Optimization (PyTorch Actor-Critic)",
            "• Clipped surrogate objective + Generalized Advantage Estimation",
            "• Independent multi-seed training selected strictly on Validation",
            "• Deterministic ensemble policy aggregation reduces variance",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 11.88, 5.95, 5.35, 1.42,
        "3C. 3-Dim Meta-Control Action Space",
        [
            "• Continuous bounded action decoder maps policy outputs",
            "• Governs Core-Satellite blend, leverage, & risk budget",
            "• Replaces high-noise per-asset action heads cleanly",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 0.78, 5.02, 8.15, 0.82,
        "3D. Control-Variate Reward & Lagrangian Dual Ascent",
        [
            "• Control-variate baseline subtraction isolates pure regime-timing alpha from market beta noise",
            "• Event-driven rollout callbacks adapt Lagrangian dual multipliers to enforce zero-violation constraints",
        ],
        fc="#FEFCE8", ec="#CA8A04", title_color="#854D0E", body_color="#713F12", zorder=2,
    )
    _box(
        ax, 9.13, 5.02, 8.10, 0.82,
        "3E. Asymmetric EMA Filter & Target Portfolio Synthesis",
        [
            "• Asymmetric recursive EMA filter accelerates deleveraging in drawdowns while smoothing recovery",
            "• Synthesizes final leverage-scaled target allocation vector from smoothed meta-control signals",
        ],
        fc="#ECFDF5", ec="#059669", title_color="#065F46", body_color="#064E3B", zorder=2,
    )

    _arrow(ax, 9.00, 4.88, 9.00, 4.42)

    # LAYER 4
    _box(
        ax, 0.55, 3.18, 16.90, 1.24,
        "LAYER 4: DYNAMIC CONFORMAL EXPOSURE GUARD (Hard Daily Safety Layer)",
        [
            "• Distribution-free Conformal Prediction risk guardrail bounds worst-case 1-day portfolio exposure using adaptive quantile & covariance estimates",
            "• Enforces a deterministic post-policy safety clamp that strictly scales down excess risk in stress regimes without ever amplifying leverage",
        ],
        fc="#EBF5FF", ec="#2563EB", lw=2.0, title_color="#1E3A8A", body_color="#1E40AF", title_fs=11.0, body_fs=8.8, zorder=2,
    )

    _arrow(ax, 9.00, 3.18, 9.00, 2.75)

    # LAYER 5
    _box(
        ax, 0.55, 1.48, 16.90, 1.27,
        "LAYER 5: REALISTIC MARGIN ACCOUNT SIMULATOR (src/margin_env.py -> MarginTradingEnv)",
        [
            "• Discrete-time Finite State Machine modeling next-open execution, institutional transaction friction, short-borrow fees, and margin loan interest",
            "• Enforces hard equity maintenance bands and forced-liquidation mechanics while streaming real-time exposure & drawdown telemetry back to Layer 3",
        ],
        fc="#FFFFFF", ec="#64748B", lw=1.6, title_fs=11.0, body_fs=8.8, zorder=2,
    )

    # Feedback Loop Arrow
    ax.plot([0.55, 0.25, 0.25], [2.11, 2.11, 6.65], color="#2563EB", lw=1.7, zorder=4)
    _arrow(ax, 0.25, 6.65, 0.78, 6.65, color="#2563EB", lw=1.7)
    ax.text(
        0.15, 4.38, "Closed-Loop State Telemetry (exposure, drawdown)",
        rotation=90, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1D4ED8",
    )

    _arrow(ax, 9.00, 1.48, 9.00, 1.08)

    # LAYER 6
    _box(
        ax, 0.55, 0.18, 16.90, 0.90,
        "LAYER 6: MULTI-DATASET BENCHMARKING, STRESS TESTING & VERIFICATION",
        [
            "• Rigorous cross-universe validation across historical, unseen live, multi-tier cost-stress, and adversarial twin crash benchmarks with automated unit-test verification",
        ],
        fc="#F0FDF4", ec="#16A34A", lw=1.6, title_color="#14532D", body_color="#166534", title_fs=10.8, body_fs=8.6, zorder=2,
    )

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout(pad=0.30)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_png = os.path.join(root, "reports", "MARS_Fusion_CS_Stack_Architecture.png")
    generate_cs_stack_png(out_png)
    print(f"Generated CS Stack PNG: {out_png}")
