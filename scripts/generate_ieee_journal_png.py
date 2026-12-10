"""Generate an IEEE Transactions journal-grade, high-density multi-panel architecture figure."""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch


def _rbox(
    ax, x, y, w, h, title=None, lines=None,
    fc="#FFFFFF", ec="#475569", lw=1.4, ls="-",
    title_color="#0F172A", body_color="#334155",
    title_fs=9.8, body_fs=7.9, radius=0.14, zorder=2,
):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    if title:
        ax.text(
            x + 0.16, y + h - 0.14, title,
            ha="left", va="top", fontsize=title_fs, fontweight="bold",
            color=title_color, zorder=zorder + 1,
        )
    if lines:
        ax.text(
            x + 0.16, y + h - 0.40, "\n".join(lines),
            ha="left", va="top", fontsize=body_fs,
            color=body_color, linespacing=1.34, zorder=zorder + 1,
        )


def _arrow(ax, x1, y1, x2, y2, color="#1E293B", lw=1.6, ls="-", label=None, lx=None, ly=None):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", color=color, lw=lw, linestyle=ls),
        zorder=6,
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 + 0.12 if ly is None else ly
        ax.text(
            tx, ty, label, ha="center", va="center", fontsize=7.6, fontweight="bold",
            color=color, bbox=dict(boxstyle="round,pad=0.15", fc="#FFFFFF", ec="none", alpha=0.88), zorder=7,
        )


def _draw_mlp_motif(ax, x0, y0, w, h):
    """Draw a crisp Actor-Critic MLP topology motif inside a sub-panel."""
    layers = [4, 5, 5, 3]
    xs = np.linspace(x0 + 0.25, x0 + w - 0.25, len(layers))
    coords = []
    for li, n in enumerate(layers):
        ys = np.linspace(y0 + 0.18, y0 + h - 0.18, n)
        coords.append([(xs[li], yy) for yy in ys])

    # Edges
    for li in range(len(layers) - 1):
        for (x1, y1) in coords[li]:
            for (x2, y2) in coords[li + 1]:
                ax.plot([x1, x2], [y1, y2], color="#94A3B8", lw=0.55, alpha=0.65, zorder=4)

    # Nodes
    colors = ["#0284C7", "#334155", "#334155", "#059669"]
    for li, pts in enumerate(coords):
        for (px, py) in pts:
            c = Circle((px, py), radius=0.065, facecolor=colors[li], edgecolor="#FFFFFF", lw=0.6, zorder=5)
            ax.add_patch(c)


def _draw_markov_motif(ax, x0, y0, w, h):
    """Draw a 3-state Markov regime-switching graph motif."""
    pts = [
        (x0 + 0.35 * w, y0 + 0.72 * h, "Bull", "#16A34A"),
        (x0 + 0.78 * w, y0 + 0.72 * h, "Side", "#D97706"),
        (x0 + 0.56 * w, y0 + 0.25 * h, "Crisis", "#DC2626"),
    ]
    for i in range(3):
        for j in range(3):
            if i != j:
                x1, y1 = pts[i][0], pts[i][1]
                x2, y2 = pts[j][0], pts[j][1]
                ax.annotate(
                    "", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.10,head_length=0.16", color="#64748B", lw=0.9, shrinkA=9, shrinkB=9),
                    zorder=4,
                )
    for px, py, lbl, col in pts:
        c = Circle((px, py), radius=0.16, facecolor="#FFFFFF", edgecolor=col, lw=1.4, zorder=5)
        ax.add_patch(c)
        ax.text(px, py, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold", color=col, zorder=6)


def _draw_timeseries_motif(ax, x0, y0, w, h):
    """Draw a mini regime-shaded causal time-series motif."""
    t = np.linspace(0, 1, 45)
    y = y0 + 0.25 * h + 0.50 * h * (0.5 + 0.32 * np.sin(8 * t) + 0.22 * t)
    x = x0 + 0.08 * w + 0.84 * w * t
    ax.axvspan(x0 + 0.55 * w, x0 + 0.76 * w, ymin=(y0 + 0.08) / 12.0, ymax=(y0 + h - 0.08) / 12.0, color="#FEE2E2", alpha=0.55, zorder=3)
    ax.plot(x, y, color="#1D4ED8", lw=1.3, zorder=4)
    ax.plot([x0 + 0.76 * w, x0 + 0.76 * w], [y0 + 0.08, y0 + h - 0.08], color="#0F172A", ls="--", lw=1.0, zorder=4)
    ax.text(x0 + 0.77 * w, y0 + h - 0.14, "t (causal)", fontsize=6.2, color="#0F172A", zorder=5)


def _draw_conformal_motif(ax, x0, y0, w, h):
    """Draw a distribution-free conformal tail-bound curve motif."""
    xs = np.linspace(-3.0, 3.0, 80)
    ys = np.exp(-0.5 * xs**2)
    px = x0 + 0.08 * w + 0.84 * w * (xs + 3.0) / 6.0
    py = y0 + 0.14 * h + 0.72 * h * ys
    ax.plot(px, py, color="#1E3A8A", lw=1.3, zorder=4)
    # Shade tail > q_t
    mask = xs >= 1.65
    ax.fill_between(px[mask], y0 + 0.14 * h, py[mask], color="#93C5FD", alpha=0.75, zorder=3)
    qx = x0 + 0.08 * w + 0.84 * w * (1.65 + 3.0) / 6.0
    ax.plot([qx, qx], [y0 + 0.12 * h, y0 + 0.82 * h], color="#DC2626", ls="--", lw=1.2, zorder=5)
    ax.text(qx - 0.05, y0 + 0.84 * h, "q_t (95%)", ha="right", va="top", fontsize=6.5, fontweight="bold", color="#DC2626", zorder=6)


def generate_ieee_journal_png(out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(20.0, 12.0), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 20.0)
    ax.set_ylim(0, 12.0)
    ax.axis("off")

    # Top Title Banner
    _rbox(ax, 0.35, 11.02, 19.30, 0.78, fc="#0F172A", ec="#0F172A", radius=0.10, zorder=1)
    ax.text(
        0.60, 11.58,
        "MARS-FUSION RL: CONSTRAINED REGIME-AWARE META-RL FRAMEWORK FOR MARGIN PORTFOLIO CONTROL",
        ha="left", va="center", fontsize=14.2, fontweight="bold", color="#FFFFFF", zorder=3,
    )
    ax.text(
        0.60, 11.22,
        "End-to-End Multi-Universe Architecture: Causal Tensor Pipeline  |  Regime-Switching Digital Twin  |  CMDP PPO Ensemble  |  Conformal Risk Guardrail  |  Closed-Loop Margin Simulator",
        ha="left", va="center", fontsize=9.2, color="#CBD5E1", zorder=3,
    )

    # =========================================================================
    # STAGE I (LEFT COLUMN): DATA & DIGITAL TWIN (x=0.35..4.55)
    # =========================================================================
    _rbox(
        ax, 0.35, 1.35, 4.20, 9.42,
        "STAGE I: CAUSAL DATA & DIGITAL TWIN",
        fc="#F8FAFC", ec="#475569", lw=1.5, title_color="#0F172A", title_fs=10.2, zorder=1,
    )

    # 1A Panel
    _rbox(
        ax, 0.55, 6.75, 3.80, 3.50,
        "1A. Point-in-Time Market Panel",
        [
            "• Multi-Universe Panels: D1, D2, & Live D3",
            "• Strict zero-lookahead causal slicing",
            "• Precomputes EWMA cov & conf. quantiles",
            "• Chronological Train / Val / Live splits",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _draw_timeseries_motif(ax, 0.70, 6.90, 3.50, 1.35)

    # 1B Digital Twin
    _rbox(
        ax, 0.55, 2.75, 3.80, 3.70,
        "1B. Regime-Switching Digital Twin",
        [
            "• Latent Bull / Sideways / Crisis regimes",
            "• Markov block-bootstrap augmentation",
            "• Prevents overfitting to historical paths",
            "• Adversarial crash scenarios (stress audit)",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _draw_markov_motif(ax, 0.85, 2.88, 3.20, 1.55)

    # 1C Causal Guarantee Badge
    _rbox(
        ax, 0.55, 1.55, 3.80, 0.95,
        "1C. Strict Causality & Leakage Shield",
        [
            "• Verified via permutation scramble tests",
            "• Execution strictly at next-open price",
        ],
        fc="#EFF6FF", ec="#3B82F6", title_color="#1E3A8A", body_color="#1E40AF", zorder=2,
    )

    # =========================================================================
    # STAGE II (CENTER-LEFT): REPRESENTATION & STATE ENCODING (x=5.00..9.25)
    # =========================================================================
    _rbox(
        ax, 5.00, 1.35, 4.25, 9.42,
        "STAGE II: PORTFOLIO & STATE ENCODER",
        fc="#F0F9FF", ec="#0284C7", lw=1.6, title_color="#0369A1", title_fs=10.2, zorder=1,
    )

    _rbox(
        ax, 5.20, 7.65, 3.85, 2.60,
        "2A. Core Bedrock Anchor",
        [
            "• Risk-balanced defensive allocation",
            "• Equal-Weight + Inverse-Volatility blend",
            "• Periodic low-churn rebalance schedule",
            "• Stabilizes equity in turbulent regimes",
        ],
        fc="#FFFFFF", ec="#38BDF8", zorder=2,
    )

    _rbox(
        ax, 5.20, 4.75, 3.85, 2.60,
        "2B. Multi-Horizon Alpha Satellite",
        [
            "• Dual-horizon trend & downside signals",
            "• Cross-sectional rank-tilt over leaders",
            "• Captures asymmetric bull-market alpha",
            "• Outputs active spread & beta baseline",
        ],
        fc="#FFFFFF", ec="#38BDF8", zorder=2,
    )

    _rbox(
        ax, 5.20, 1.55, 3.85, 2.90,
        "2C. Shape-Decoupling State Encoder",
        [
            "• Compresses variable N-asset universe",
            "  into fixed 15-dim state vector s_t",
            "• Encodes regime, vol-ratio, dispersion,",
            "  conformal quantile, gross lev & dd",
            "• Enables zero-shot cross-universe transfer",
        ],
        fc="#E0F2FE", ec="#0284C7", title_color="#0C4A6E", body_color="#075985", zorder=2,
    )

    # Arrows Stage I -> Stage II
    _arrow(ax, 4.55, 8.80, 5.20, 8.80, color="#0284C7", label="Panel [T,N]")
    _arrow(ax, 4.55, 5.80, 5.20, 5.80, color="#0284C7", label="Twin Paths")
    _arrow(ax, 4.55, 3.00, 5.20, 3.00, color="#0284C7", label="State Tensors")

    # =========================================================================
    # STAGE III (CENTER-RIGHT): CMDP META-RL CONTROLLER (x=9.70..14.80)
    # =========================================================================
    _rbox(
        ax, 9.70, 1.35, 5.10, 9.42,
        "STAGE III: CMDP PPO META-RL ENSEMBLE",
        fc="#F8FAFC", ec="#1E293B", lw=1.7, title_color="#0F172A", title_fs=10.2, zorder=1,
    )

    # 3A Env
    _rbox(
        ax, 9.90, 8.35, 4.70, 1.90,
        "3A. Vectorized Meta-RL Env (MarsMetaEnv)",
        [
            "• Parallel multi-universe rollouts (D1 + D2 + Twins)",
            "• Decouples RL action space from asset cardinality N",
            "• Control-variate reward isolates regime-timing alpha",
        ],
        fc="#FFFFFF", ec="#64748B", zorder=2,
    )

    # 3B PPO Ensemble + MLP Motif
    _rbox(
        ax, 9.90, 4.95, 4.70, 3.15,
        "3B. 3-Seed PPO Actor-Critic Ensemble",
        [
            "• Clipped Surrogate PPO + GAE Advantage",
            "• 3 independent seeds selected on Validation",
            "• Deterministic ensemble mean aggregation",
        ],
        fc="#FFFFFF", ec="#64748B", zorder=2,
    )
    _draw_mlp_motif(ax, 10.15, 5.10, 4.20, 1.40)

    # 3C Dual Ascent + Action Decoder
    _rbox(
        ax, 9.90, 3.00, 4.70, 1.70,
        "3C. Lagrangian Dual & Action Decoder",
        [
            "• Dual Ascent adapts margin & drawdown penalties",
            "• Maps action a_t -> (alpha_mix, target_lev, guard_budget)",
        ],
        fc="#FEFCE8", ec="#CA8A04", title_color="#854D0E", body_color="#713F12", zorder=2,
    )

    # 3D Asymmetric EMA
    _rbox(
        ax, 9.90, 1.55, 4.70, 1.25,
        "3D. Asymmetric EMA & Weight Synthesis",
        [
            "• 2x faster deleveraging in crashes vs recovery",
            "• Synthesizes target allocation w_target from Core+Sat",
        ],
        fc="#ECFDF5", ec="#059669", title_color="#065F46", body_color="#064E3B", zorder=2,
    )

    # Internal Stage III arrows
    _arrow(ax, 12.25, 8.35, 12.25, 8.10, color="#334155")
    _arrow(ax, 12.25, 4.95, 12.25, 4.70, color="#334155")
    _arrow(ax, 12.25, 3.00, 12.25, 2.80, color="#334155")

    # Arrows Stage II -> Stage III
    _arrow(ax, 9.05, 3.00, 9.90, 6.50, color="#1D4ED8", label="s_t (15-dim)", lx=9.45, ly=5.10)
    _arrow(ax, 9.05, 8.80, 9.90, 2.18, color="#059669", ls="--", label="w_core, w_sat", lx=9.48, ly=7.45)

    # =========================================================================
    # STAGE IV (RIGHT COLUMN): CONFORMAL GUARD, SIMULATOR & VERIFICATION (x=15.25..19.65)
    # =========================================================================
    _rbox(
        ax, 15.25, 1.35, 4.40, 9.42,
        "STAGE IV: SAFETY, EXECUTION & AUDIT",
        fc="#F8FAFC", ec="#1D4ED8", lw=1.7, title_color="#1E3A8A", title_fs=10.2, zorder=1,
    )

    # 4A Conformal Guard + Motif
    _rbox(
        ax, 15.45, 7.15, 4.00, 3.10,
        "4A. Dynamic Conformal Guard",
        [
            "• Distribution-free 1-day risk bound",
            "• Adaptive quantile q_t & EWMA cov",
            "• Hard clamp: never increases leverage",
        ],
        fc="#EFF6FF", ec="#2563EB", lw=1.8, title_color="#1E3A8A", body_color="#1E40AF", zorder=2,
    )
    _draw_conformal_motif(ax, 15.65, 7.28, 3.60, 1.35)

    # 4B Margin Simulator
    _rbox(
        ax, 15.45, 4.05, 4.00, 2.80,
        "4B. MarginTradingEnv Simulator",
        [
            "• Next-open discrete-time FSM",
            "• Institutional cost, borrow & loan rates",
            "• 40% risk band & 30% margin-call rules",
            "• Emits live exposure & dd telemetry",
        ],
        fc="#FFFFFF", ec="#475569", zorder=2,
    )

    # 4C Evaluation
    _rbox(
        ax, 15.45, 1.55, 4.00, 2.20,
        "4C. Multi-Dataset & Crash Audit",
        [
            "• D1, D2 & Unseen Live D3 benchmarks",
            "• 1x / 2x / 3x Cost-Stress Resilience",
            "• 8 Twin Crash Stress Paths -> 0 Calls",
            "• 12/12 automated pytest verification",
        ],
        fc="#F0FDF4", ec="#16A34A", title_color="#14532D", body_color="#166534", zorder=2,
    )

    # Stage III -> Stage IV & Internal Stage IV arrows
    _arrow(ax, 14.60, 2.18, 15.45, 8.70, color="#1D4ED8", label="w_target", lx=15.02, ly=6.10)
    _arrow(ax, 17.45, 7.15, 17.45, 6.85, color="#1E3A8A", label="w_safe")
    _arrow(ax, 17.45, 4.05, 17.45, 3.75, color="#15803D", label="Metrics")

    # =========================================================================
    # CLOSED-LOOP FEEDBACK BUS & LEGEND BAR (BOTTOM: y=0.18..1.10)
    # =========================================================================
    # Feedback bus from 4B back to 2C & 3A/3C
    ax.plot([15.45, 15.02, 15.02, 7.12, 7.12], [5.25, 5.25, 0.92, 0.92, 1.55], color="#0F766E", ls="--", lw=1.6, zorder=5)
    _arrow(ax, 7.12, 0.92, 7.12, 1.55, color="#0F766E", lw=1.6, ls="--")
    _arrow(ax, 12.25, 0.92, 12.25, 1.35, color="#0F766E", lw=1.6, ls="--")
    ax.text(
        11.10, 0.92,
        "Closed-Loop Daily Telemetry Bus: gross exposure, drawdown (dd), margin_call, & CV reward feedback",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#0F766E", lw=0.9), zorder=7,
    )

    # Legend Bar
    _rbox(ax, 0.35, 0.18, 19.30, 0.52, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, radius=0.08, zorder=1)
    ax.plot([0.65, 1.25], [0.44, 0.44], color="#1D4ED8", lw=2.0)
    ax.text(1.35, 0.44, "Forward Control / Portfolio Flow", va="center", fontsize=8.0, color="#1E293B")
    ax.plot([5.10, 5.70], [0.44, 0.44], color="#059669", ls="--", lw=1.8)
    ax.text(5.80, 0.44, "Causal Unit Weights (Core / Satellite)", va="center", fontsize=8.0, color="#1E293B")
    ax.plot([9.85, 10.45], [0.44, 0.44], color="#0F766E", ls="--", lw=1.8)
    ax.text(10.55, 0.44, "Closed-Loop State & Dual Telemetry", va="center", fontsize=8.0, color="#1E293B")
    ax.text(15.20, 0.44, "IEEE Transactions Journal-Style System Blueprint", va="center", fontsize=8.0, fontweight="bold", color="#475569")

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout(pad=0.25)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_png = os.path.join(root, "reports", "MARS_Fusion_IEEE_Journal_Architecture.png")
    generate_ieee_journal_png(out_png)
    print(f"Generated IEEE Journal PNG: {out_png}")
