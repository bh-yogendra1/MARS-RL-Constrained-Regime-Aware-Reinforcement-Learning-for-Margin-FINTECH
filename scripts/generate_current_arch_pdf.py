"""Generate a clean, non-overlapping current MARS-Fusion RL architecture PNG and PDF in reports/."""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from fpdf import FPDF


def draw_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    fc: str = "#FFFFFF",
    ec: str = "#B8C0CC",
    lw: float = 1.4,
    ls: str = "-",
    title_color: str = "#111827",
    body_color: str = "#4B5563",
    title_size: float = 11.0,
    body_size: float = 9.0,
):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(box)

    pad_x = 0.22
    top_y = y + h - 0.24
    ax.text(
        x + pad_x,
        top_y,
        title,
        ha="left",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    if lines:
        body_text = "\n".join(lines)
        ax.text(
            x + pad_x,
            top_y - 0.30,
            body_text,
            ha="left",
            va="top",
            fontsize=body_size,
            color=body_color,
            linespacing=1.42,
            zorder=3,
        )


def draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#9CA3AF", lw: float = 1.5):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=color, lw=lw),
        zorder=1,
    )


def generate_architecture_png(out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 10.8), dpi=300)
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(-0.15, 10.6)
    ax.axis("off")

    # Main Title & Subtitle
    ax.text(
        0.55,
        10.22,
        "MARS-Fusion RL: Core-Satellite + 3-Seed CMDP Meta-RL + Dynamic Conformal Guard",
        ha="left",
        va="top",
        fontsize=14.0,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        0.55,
        9.86,
        "Current Unified Framework (Asset-count N independent; replaces 3 separate experts, retrieval gate, DAgger & LLM signals)",
        ha="left",
        va="top",
        fontsize=9.5,
        color="#4B5563",
    )

    # Row 1: Inputs (y=8.25, h=1.20)
    r1_y, r1_h = 8.25, 1.22
    draw_card(
        ax, 0.70, r1_y, 3.35, r1_h,
        "Point-in-time market data",
        [
            "D1 (N=12), D2 (N=20), D3 (N=10)",
            "prices, vol, dispersion, market state",
            "sirf past data, zero look-ahead",
        ],
    )
    draw_card(
        ax, 4.35, r1_y, 3.35, r1_h,
        "Digital twin (train + stress)",
        [
            "regime-bootstrap paths (twin_prob=0.30)",
            "+ 8 crash stress scenarios (T=310)",
            "jointly trains robust deleveraging",
        ],
    )
    draw_card(
        ax, 8.00, r1_y, 3.40, r1_h,
        "Removed from old design",
        [
            "No code-only LLM signals",
            "No 3 separate N-asset PPO experts",
            "No retrieval gate / DAgger student",
        ],
        fc="#F3F4F6",
        ec="#CBD5E1",
        ls="--",
        title_color="#475569",
        body_color="#64748B",
    )

    # Connectors Row 1 -> Row 2
    ax.plot([2.37, 6.02], [8.05, 8.05], color="#9CA3AF", lw=1.4, zorder=1)
    ax.plot([2.37, 2.37], [8.25, 8.05], color="#9CA3AF", lw=1.4, zorder=1)
    ax.plot([6.02, 6.02], [8.25, 8.05], color="#9CA3AF", lw=1.4, zorder=1)
    draw_arrow(ax, 3.30, 8.05, 3.30, 7.72)
    draw_arrow(ax, 8.70, 8.05, 8.70, 7.72)
    ax.plot([3.30, 8.70], [8.05, 8.05], color="#9CA3AF", lw=1.4, zorder=1)

    # Row 2: Causal Core-Satellite Portfolio Engine (y=6.35, h=1.35)
    r2_y, r2_h = 6.35, 1.35
    draw_card(
        ax, 0.70, r2_y, 5.15, r2_h,
        "Core Bedrock (Causal, 12-day rebalance)",
        [
            "60% Equal-Weight + 40% Inverse-Volatility (20d tot_vol)",
            "Low-turnover diversified anchor across all N assets",
            "Works identically for any universe size N (10, 12, 20)",
        ],
    )
    draw_card(
        ax, 6.15, r2_y, 5.25, r2_h,
        "Alpha Satellite (Causal, top 35% rank-tilted)",
        [
            "50% Fast Sortino: (0.45*r60 + 0.55*r120) / downside_vol",
            "50% Slow 52w-High: (0.60*r120 + 0.40*r250)*dist_high / vol",
            "Z-scored & rank-tilted every 12 days -> low churn (~0.05)",
        ],
    )

    # Connectors Row 2 -> Row 3
    draw_arrow(ax, 3.27, r2_y, 3.27, 5.88)
    draw_arrow(ax, 8.77, r2_y, 8.77, 5.88)

    # Row 3: 3-Seed CMDP PPO Meta-Controller Ensemble (y=4.22, h=1.64)
    r3_y, r3_h = 4.22, 1.64
    draw_card(
        ax, 0.70, r3_y, 10.70, r3_h,
        "3-Seed CMDP PPO Meta-Controller Ensemble (mars_fusion_s0, s1, s2)",
        [
            "15-dim Dimension-Invariant State: market regime, vol20/vol60, conformal q_t, gross exposure, drawdown, core-sat spread, dispersion",
            "3-dim Action (averaged across 3 seeds): alpha_mix in [0.15, 0.85]  |  target_lev in [0.65, 2.00]  |  guard_budget in [2.6%, 6.8%]",
            "Asymmetric EMA Smoothing: deleverages 2x faster (eta_down = 0.50) than releveraging (eta_up = 0.25)",
            "Control-Variate CMDP Reward: raw_reward - 30.0 * ew_lr[t] (removes market beta noise; dual multipliers mu_margin, mu_dd)",
        ],
        fc="#F8FAFC",
        ec="#64748B",
        lw=1.6,
        title_color="#0F172A",
        body_color="#334155",
    )

    # Arrow Row 3 -> Row 4
    draw_arrow(ax, 6.05, r3_y, 6.05, 3.80)

    # Row 4: Dynamic Conformal Exposure Guard (y=2.55, h=1.23)
    r4_y, r4_h = 2.55, 1.23
    draw_card(
        ax, 0.70, r4_y, 10.70, r4_h,
        "Dynamic Conformal Exposure Guard (Hard Daily Safety Layer)",
        [
            "Gross exposure tab tak scale-down karo jab tak:  q_t * sqrt(w_target^T Sigma_t w_target) <= guard_budget (2.6% - 6.8%)",
            "q_t = rolling 95% conformal quantile (250 din);  Sigma_t = EWMA covariance (lambda = 0.94);  never increases exposure",
        ],
        fc="#EBF5FF",
        ec="#2563EB",
        lw=1.9,
        title_color="#1E3A8A",
        body_color="#1E40AF",
    )

    # Arrow Row 4 -> Row 5
    draw_arrow(ax, 6.05, r4_y, 6.05, 2.13)

    # Row 5: Margin Account Simulator (y=1.02, h=1.09)
    r5_y, r5_h = 1.02, 1.09
    draw_card(
        ax, 0.70, r5_y, 10.70, r5_h,
        "Margin Account Simulator (MarginTradingEnv - har strategy ke liye same)",
        [
            "Order next open par; 0.1% commission + 2 bps slippage; borrow fee 0.5%/yr; margin loan 4%/yr",
            "Equity ratio < 40%: naya risk band;  < 30%: margin call (level 50% par wapas)  ->  Verified: 0 margin calls everywhere",
        ],
    )

    # Feedback arrow from Simulator (Row 5) back to Meta-Controller (Row 3)
    fb_x = 0.34
    ax.plot([0.70, fb_x, fb_x], [1.56, 1.56, 5.04], color="#9CA3AF", lw=1.4, zorder=1)
    draw_arrow(ax, fb_x, 5.04, 0.70, 5.04, color="#9CA3AF", lw=1.4)
    ax.text(
        fb_x - 0.10,
        3.30,
        "gross, dd feedback",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8.2,
        color="#6B7280",
    )

    # Arrow Row 5 -> Row 6
    draw_arrow(ax, 6.05, r5_y, 6.05, 0.80)

    # Row 6: Evaluation (y=-0.02, h=0.80)
    draw_card(
        ax, 0.70, -0.02, 10.70, 0.80,
        "Evaluation & Stress Verification",
        [
            "D1, D2 & Unseen D3 (Paper 0.1% + Real 1x/2x/3x Cost Stress), 8 Twin Crash Paths (T=310), Sharpe, Sortino, Calmar, MDD, 0 Margin Calls, 12/12 pytest",
        ],
        body_size=8.6,
    )

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout(pad=0.35)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_pdf(png_path: str, out_pdf: str) -> None:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)

    # Page 1: Full Clean Architecture Diagram
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(17, 24, 39)
    pdf.cell(0, 8, "MARS-Fusion RL: Current Final Architecture", ln=1)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(75, 85, 99)
    pdf.multi_cell(
        0,
        5,
        "Fresh architecture diagram reflecting the current unified MARS-Fusion RL Ensemble (src/fusion_model.py), "
        "which replaces the earlier 3-expert + retrieval gate + DAgger + LLM-signal design.",
    )
    pdf.ln(3)
    # Fit image cleanly within A4 width (190mm usable width)
    pdf.image(png_path, x=10, y=32, w=190)

    # Page 2: Clear Difference Summary (Attached Old Diagram vs Current Framework)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(17, 24, 39)
    pdf.cell(0, 8, "Architecture Comparison: Attached Diagram vs. Current MARS-Fusion RL", ln=1)
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(55, 65, 81)
    pdf.multi_cell(
        0,
        5,
        "Jo image aapne attach ki thi woh earlier 'import model' (MoE + Retrieval Gate + DAgger + LLM signals) "
        "branch ka architecture tha. Ab ka final framework usse kaafi clean, fast, aur asset-count independent "
        "hai. Neeche exact differences aur retained safety modules diye gaye hain:",
    )
    pdf.ln(4)

    rows = [
        (
            "Data & Signals",
            "Point-in-time data + Digital Twin + Code-only LLM signals",
            "Point-in-time causal data (D1 N=12, D2 N=20, D3 N=10) + Digital Twin (train twin_prob=0.30 + 8 crash paths T=310). LLM dependency hata di gayi.",
        ),
        (
            "Portfolio / Alpha",
            "3 separate N-asset PPO experts (long-only, long-short, market-neutral)",
            "Causal Core-Satellite Engine (12-day rebalance): Core (60% EW + 40% Inv-Vol) + Alpha Satellite (50% Sortino 60d/120d + 50% 52w-High 120d/250d, top 35%).",
        ),
        (
            "Gating / Controller",
            "Retrieval Gate (k=30, embargo s+H<=t, shrink 0.5) OR DAgger Distilled Student",
            "3-Seed CMDP PPO Meta-Controller Ensemble (15-dim state -> alpha_mix, target_lev, guard_budget) + asymmetric EMA (eta_down=0.50, eta_up=0.25).",
        ),
        (
            "Conformal Guard",
            "Fixed 3% 1-day loss budget (q * sigma <= 3%)",
            "Dynamic Learned Conformal Budget in [2.6%, 6.8%] (q_t * sqrt(w^T Sigma_t w) <= guard_budget, 250d 95% quantile, EWMA lambda=0.94).",
        ),
        (
            "Margin Simulator",
            "Next-open, 0.1% cost + 2bps slip, 0.5%/yr borrow, 4%/yr loan, 40%/30% margin rules",
            "Bilkul same MarginTradingEnv simulator. Verified 0 margin calls across D1, D2, D3, 1x/2x/3x cost stress & 8 crash paths.",
        ),
        (
            "Cross-Dataset Fit",
            "N-asset experts asset count par locked the",
            "15-dim -> 3-dim Meta-RL space asset count N se independent hai: same ensemble D1, D2 aur unseen D3 par chalta hai.",
        ),
    ]

    col_w = [34, 68, 88]
    # Header
    pdf.set_fill_color(30, 58, 138)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.cell(col_w[0], 8, "Component", border=1, fill=True)
    pdf.cell(col_w[1], 8, "Attached Diagram (Old)", border=1, fill=True)
    pdf.cell(col_w[2], 8, "Current MARS-Fusion RL", border=1, fill=True, ln=1)

    pdf.set_font("Helvetica", "", 8.8)
    for idx, (comp, old_txt, new_txt) in enumerate(rows):
        if idx % 2 == 0:
            pdf.set_fill_color(248, 250, 252)
        else:
            pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(17, 24, 39)

        y0 = pdf.get_y()
        x0 = pdf.get_x()
        # Measure heights by computing lines
        l1 = len(pdf.multi_cell(col_w[0], 5, comp, split_only=True))
        l2 = len(pdf.multi_cell(col_w[1], 5, old_txt, split_only=True))
        l3 = len(pdf.multi_cell(col_w[2], 5, new_txt, split_only=True))
        row_h = max(l1, l2, l3) * 5 + 4

        # Draw cell boxes first
        pdf.rect(x0, y0, col_w[0], row_h, style="DF")
        pdf.rect(x0 + col_w[0], y0, col_w[1], row_h, style="DF")
        pdf.rect(x0 + col_w[0] + col_w[1], y0, col_w[2], row_h, style="DF")

        pdf.set_xy(x0 + 1.5, y0 + 2)
        pdf.set_font("Helvetica", "B", 8.8)
        pdf.multi_cell(col_w[0] - 3, 5, comp)

        pdf.set_xy(x0 + col_w[0] + 1.5, y0 + 2)
        pdf.set_font("Helvetica", "", 8.6)
        pdf.multi_cell(col_w[1] - 3, 5, old_txt)

        pdf.set_xy(x0 + col_w[0] + col_w[1] + 1.5, y0 + 2)
        pdf.multi_cell(col_w[2] - 3, 5, new_txt)

        pdf.set_y(y0 + row_h)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 6, "Audited Real-World (1x Cost) Summary:", ln=1)
    pdf.set_font("Helvetica", "", 9.2)
    pdf.set_text_color(31, 41, 55)
    pdf.multi_cell(
        0,
        5.2,
        "- Dataset 1 Test: +48.06% Acc Return, 13.61% Ann, 0.729 Sharpe, -23.83% Max DD, 0 Margin Calls\n"
        "- Dataset 2 Test: +99.23% Acc Return, 25.12% Ann, 1.029 Sharpe, -30.01% Max DD, 0 Margin Calls\n"
        "- Dataset 3 Live (Unseen): +147.82% Acc Return, 29.87% Ann, 1.350 Sharpe, -26.58% Max DD, 0 Margin Calls\n"
        "- Unit Tests: 12/12 pytest checks passed.",
    )

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    pdf.output(out_pdf)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_png = os.path.join(root, "reports", "MARS_Fusion_Current_Architecture.png")
    out_pdf = os.path.join(root, "reports", "MARS_Fusion_Current_Architecture.pdf")
    generate_architecture_png(out_png)
    generate_pdf(out_png, out_pdf)
    print(f"Generated fresh PNG: {out_png}")
    print(f"Generated fresh PDF: {out_pdf}")
